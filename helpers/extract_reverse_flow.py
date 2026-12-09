# -*- coding: utf-8 -*-
"""
The HV/MV sections of e-distribuzione's primary substations with reverse
power flow, from its yearly list (``Inversioni_di_flusso_<year>``: sections
where the energy flowed back to the HV grid for at least 1 % and 5 % of the
year's hours), to the CSV ``greenshadow/data/grid/it_reverse_flow_<year>.csv``
that ``grid_data.italian_reverse_flow`` reads.

    python helpers/extract_reverse_flow.py /mnt/data2/greenshadow/fvg_folder/Inversioni_di_flusso_2025_FVG.pdf \\
        --year 2025

Needs ``pdftotext`` (poppler). The list covers all of Italy, despite the
file's name.
"""

import argparse
import pathlib
import re
import subprocess
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]

ROW = re.compile(r"^\s*([A-Z][A-Za-z' -]+?)\s{2,}([A-Z]{2})\s{2,}(.+?)\s{2,}(\w+)\s+x(\s+x)?\s*$")


def parse(text):
    """The rows of the list: region, province, substation, section, the two flags."""
    rows, rejected = [], []
    for line in text.splitlines():
        match = ROW.match(line)
        if match:
            region, province, substation, section, five = match.groups()
            rows.append({"region": region.strip(), "province": province,
                         "substation": substation.strip(), "section": section,
                         "reverse_flow_1pct": True, "reverse_flow_5pct": five is not None})
        elif re.search(r"\s{2,}[A-Z]{2}\s{2,}", line):
            rejected.append(line)
    return pd.DataFrame(rows), rejected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("pdf")
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--out", help="default: greenshadow/data/grid/it_reverse_flow_<year>.csv")
    args = parser.parse_args(argv)
    text = subprocess.run(["pdftotext", "-layout", args.pdf, "-"], check=True,
                          capture_output=True, text=True).stdout
    rows, rejected = parse(text)
    for line in rejected:
        print("not read:", line.strip(), file=sys.stderr)
    rows.insert(0, "operator", "e-distribuzione")
    rows["year"] = args.year
    out = pathlib.Path(args.out or ROOT / "greenshadow" / "data" / "grid"
                       / f"it_reverse_flow_{args.year}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out, index=False)
    print(f"{len(rows)} sections, {rows['reverse_flow_5pct'].sum()} at 5 %, "
          f"{rows.groupby(['region', 'province', 'substation']).ngroups} substations -> {out}")


if __name__ == "__main__":
    main()
