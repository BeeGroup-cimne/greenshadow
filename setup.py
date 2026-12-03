# -*- coding: utf-8 -*-
import pathlib
from setuptools import find_packages, setup

HERE = pathlib.Path(__file__).parent

VERSION = '1.2.1'
PACKAGE_NAME = 'greenshadow'
AUTHOR = 'Jose Manuel Broto, Gerard Mor, Maite Sellart'
AUTHOR_EMAIL = 'jmbroto@cimne.upc.edu'
URL = 'https://github.com/BeeGroup-cimne/greenshadow'

LICENSE = 'EUPL-1.2'
DESCRIPTION = 'Python library for environmental shading analysis using LiDAR data and hillshade algorithms with maximum detail for rural and urban areas.'
LONG_DESCRIPTION = (HERE / "README.md").read_text(
    encoding='utf-8')
LONG_DESC_TYPE = "text/markdown"

INSTALL_REQUIRES = [
    "affine>=2.3.0",
    "beautifulsoup4>=4.12",  # rural_parcels: FEGA SIGPAC download index
    "contextily>=1.3.0",
    "duckdb>=1.0",  # fiboa GeoParquet parcels and Overture buildings read by bbox
    "geopandas>=0.13.0",
    "imageio>=2.20",
    "laspy[lazrs]>=2.4.0",
    "matplotlib>=3.5.0",
    "numba>=0.57",
    "numpy>=1.21.0",
    "opencv-python>=4.5",
    "pandas>=1.5.0",
    "pillow>=9.0.0",
    "psutil>=5.9",
    "pvlib>=0.10",  # parcel_pv, crop_light, site_factors
    "pyarrow>=14.0",
    "pyogrio>=0.7",
    "pyproj>=3.3.0",
    "pytz>=2022.1",
    "rasterio>=1.3.0",
    "requests>=2.28.0",
    "scikit-image>=0.20",
    "scipy>=1.9.0",
    "shapely>=1.8.0",
    "threadpoolctl>=3.0",
    "tqdm>=4.64.0",
    "GDAL>=3.4.0",
    "PyYAML>=5.4",  # greenshadow/data/*.yaml catalogues
]

# Not installable from here: PyQGIS (qgis_builder.py runs under the system
# QGIS Python), SAM3 (sam3_worker.py runs in its own venv with torch and
# transformers) and helpers/dwg_contours.py (own venv with aspose-cad, ezdxf).
OPTIONAL_REQUIRES = {
    'solar': ['pysolar>=0.10', 'sunpy>=4.0.0', 'astropy>=5.0', 'pvlib>=0.10'],
    'pdal': ['pdal>=3.0.0'],
    # zarr/fsspec/aiohttp: hypercadaster's ERA5-Land ARCO Zarr path (else CDS-queue fallback)
    'weather': ['hypercadaster_ES>=1.2.3', 'polars>=1.0', 'cdsapi>=0.7',
                'zarr>=2.18', 'fsspec>=2023.1.0', 'aiohttp>=3.8'],
    # grid topology from Geofabrik OSM extracts, read with pyrosm as hypercadaster_ES does
    'grid': ['hypercadaster_ES>=1.2.3', 'pyrosm>=0.6'],
    # kept for old install commands; duckdb is now a core requirement
    'parcels': ['duckdb>=1.0'],
    'satellite': ['pystac-client>=0.7', 'planetary-computer>=1.0', 'odc-stac>=0.3',
                  'rioxarray>=0.13'],
    'cuda': ['numba-cuda[cu13]'],  # pip CUDA toolkit (libNVVM) for numba
    'dev': ['pytest>=7.0.0', 'black>=22.0.0', 'flake8>=4.0.0'],
    'viz3d': ['plotly>=5.0.0', 'pyvista>=0.40'],
}
# every optional feature (CUDA and PDAL left out: hardware/system specific)
OPTIONAL_REQUIRES['all'] = sorted({
    req for extra in ('solar', 'weather', 'grid', 'satellite', 'viz3d')
    for req in OPTIONAL_REQUIRES[extra]
})

setup(
    name=PACKAGE_NAME,
    version=VERSION,
    description=DESCRIPTION,
    long_description=LONG_DESCRIPTION,
    long_description_content_type=LONG_DESC_TYPE,
    author=AUTHOR,
    author_email=AUTHOR_EMAIL,
    url=URL,
    install_requires=INSTALL_REQUIRES,
    extras_require=OPTIONAL_REQUIRES,
    license=LICENSE,
    packages=find_packages(exclude=['tests', 'tests.*']),
    package_data={'greenshadow': ['data/*.yaml', 'data/crop_mappings/*.csv']},
    include_package_data=True,
    python_requires='>=3.8',
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Science/Research',
        'License :: OSI Approved :: European Union Public Licence 1.2 (EUPL 1.2)',
        'Operating System :: OS Independent',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
        'Programming Language :: Python :: 3.12',
        'Topic :: Scientific/Engineering :: GIS',
        'Topic :: Scientific/Engineering :: Atmospheric Science',
    ],
    keywords='lidar gis solar shading hillshade remote-sensing urban-planning',
    project_urls={
        'Bug Reports': 'https://github.com/BeeGroup-cimne/greenshadow/issues',
        'Source': 'https://github.com/BeeGroup-cimne/greenshadow',
        'Documentation': 'https://github.com/BeeGroup-cimne/greenshadow/blob/main/README.md',
    }
)
