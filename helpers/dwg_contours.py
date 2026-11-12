# -*- coding: utf-8 -*-
"""
Contour lines from a DWG of any AutoCAD version, as a GeoPackage with an
``elevation`` field, for ``--contours`` (``pipelines/dem_terrain.py``).

GDAL's CAD driver reads DWG R2000 only, and LibreDWG is not packaged; this
goes through Aspose.CAD for Python, whose free evaluation tier has two quirks
it works around:

* its DXF export is the drawing scaled and shifted to fit a page, with an
  evaluation watermark; the true coordinates are recovered with the affine
  transform that maps the DXF onto the first entities of the DWG itself, and
  refused unless that fit is exact (residuals under a millimetre);
* its object model shows only the first 100 entities, which is why the DXF
  is needed at all.

Its .NET runtime crashes on a font cache it writes on the first run (it
looks for libssl 1.1), so each run gets a fresh one.

Run it outside greenshadow's venv, which it does not need::

    python -m venv ~/PyVenvs/aspose
    ~/PyVenvs/aspose/bin/pip install aspose-cad ezdxf geopandas
    ~/PyVenvs/aspose/bin/python helpers/dwg_contours.py Crete_Isolines.dwg \\
        --crs EPSG:2100 -o Crete_Isolines.gpkg
"""

from __future__ import annotations

import argparse
import os
import pathlib
import shutil
import sys
import tempfile


def _true_polylines(image):
    """[(elevation, xy array)] of the LWPOLYLINEs the object model shows."""
    import numpy as np
    import aspose.pycore as pc
    from aspose.cad.fileformats.cad import CadImage
    from aspose.cad.fileformats.cad.cadobjects import CadLwPolyline

    image = pc.as_of(image, CadImage)
    out = []
    for entity in image.entities:
        line = pc.as_of(entity, CadLwPolyline)
        if line is not None and line.coordinates:
            out.append((float(line.elevation),
                        np.array([(c.x, c.y) for c in line.coordinates])))
    return out


def _dxf_polylines(dxf):
    """[xyz array] of the DXF's POLYLINEs and LWPOLYLINEs, in file order."""
    import numpy as np
    from ezdxf.addons import iterdxf

    out = []
    with open(dxf, "rb") as stream:
        for e in iterdxf.single_pass_modelspace(stream, types=["POLYLINE", "LWPOLYLINE"]):
            if e.dxftype() == "POLYLINE":
                out.append(np.array([v.dxf.location for v in e.vertices], dtype=float))
            else:
                xy = np.array([p[:2] for p in e.get_points()], dtype=float)
                out.append(np.c_[xy, np.full(len(xy), e.dxf.elevation)])
    return [p for p in out if len(p)]


def fit_affine(truth, dxf, *, search=2000, tolerance_m=1e-3):
    """
    The 4×3 affine ``[x y z 1] @ A`` from the DXF onto the DWG: each true
    polyline matched to the DXF one of the same vertex count with the same
    shape, centred and scaled to unit size. Raises unless every residual is
    below ``tolerance_m``.
    """
    import numpy as np

    def shape(xy):
        centred = xy - xy.mean(0)
        size = np.sqrt((centred ** 2).sum(1).mean())
        return centred / size if size else centred

    candidates = dxf[:search]
    shapes = [shape(p[:, :2]) for p in candidates]
    used, src, dst = set(), [], []
    for z, xy in truth:
        target = shape(xy)
        options = [j for j, p in enumerate(candidates) if j not in used and len(p) == len(xy)]
        if not options:
            continue
        misfit = {j: np.abs(shapes[j] - target).max() for j in options}
        j = min(misfit, key=misfit.get)
        if misfit[j] > 1e-3:
            continue
        used.add(j)
        src.append(candidates[j])
        dst.append(np.c_[xy, np.full(len(xy), z)])
    if len(src) < 3:
        raise ValueError(f"only {len(src)} polylines matched between the DWG and the DXF")
    src, dst = np.vstack(src), np.vstack(dst)
    design = np.c_[src, np.ones(len(src))]
    affine, *_ = np.linalg.lstsq(design, dst, rcond=None)
    residual = np.abs(dst - design @ affine).max()
    if residual > tolerance_m:
        raise ValueError(f"the DXF is not an affine image of the DWG: residual {residual:.3f} m")
    return affine, len(used), len(src), residual


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dwg", type=pathlib.Path)
    parser.add_argument("-o", "--out", type=pathlib.Path,
                        help="the GeoPackage (default: the DWG's name, .gpkg)")
    parser.add_argument("--crs", required=True, help="the drawing's CRS, e.g. EPSG:2100")
    parser.add_argument("--keep-dxf", action="store_true", help="keep the intermediate DXF")
    args = parser.parse_args(argv)
    out = args.out or args.dwg.with_suffix(".gpkg")

    work = pathlib.Path(tempfile.mkdtemp(prefix="dwg_contours_"))
    os.environ["XDG_DATA_HOME"] = str(work)          # a fresh .NET font cache
    os.environ.setdefault("DOTNET_SYSTEM_GLOBALIZATION_INVARIANT", "1")
    import numpy as np
    import aspose.cad as cad
    import geopandas as gpd
    import shapely

    dxf = (out.with_suffix(".dxf") if args.keep_dxf else work / "export.dxf")
    print(f"DWG -> DXF: {dxf}", flush=True)
    image = cad.Image.load(str(args.dwg))
    image.save(str(dxf), cad.imageoptions.DxfOptions())
    truth = _true_polylines(image)
    lines = _dxf_polylines(dxf)
    affine, matched, _, residual = fit_affine(truth, lines)
    print(f"{matched} of {len(truth)} polylines matched; residual {residual * 1e3:.3f} mm; "
          f"scale {affine[0, 0]:.7f}", flush=True)

    geoms, heights = [], []
    for p in lines:
        xyz = np.c_[p, np.ones(len(p))] @ affine
        if len(xyz) < 2:
            continue
        geoms.append(shapely.LineString(xyz[:, :2]))
        heights.append(round(float(np.median(xyz[:, 2])), 3) + 0.0)
    frame = gpd.GeoDataFrame({"elevation": heights}, geometry=geoms, crs=args.crs)
    frame.to_file(out)
    shutil.rmtree(work, ignore_errors=True)
    print(f"{len(frame)} contours, {np.min(heights):g}-{np.max(heights):g} m: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
