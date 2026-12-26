from .modis import EarthAccessDownloader
from ..utils import generate_bboxes_fixed, init_logging, load_event_locations, tile_has_min_land_fraction, plot_boxes_on_map
# from osgeo import gdal
from ..definitions import DATA_PATH
from pathlib import Path
from dotenv import load_dotenv
import argparse
import os
import shutil
import traceback
import sys
from tqdm import tqdm
import numpy as np
from dask.diagnostics import ProgressBar
t = ProgressBar().register()

logger = init_logging(log_file="modis_downloader.log", verbose=False)

# Load environment variables
load_dotenv()

os.environ["PYDEVD_THREAD_DUMP_ON_WARN_EVALUATION_TIMEOUT"] = "true"
os.environ["PYDEVD_INTERRUPT_THREAD_TIMEOUT "] = "600"  # milliseconds
# # GDAL tuning
# gdal.SetConfigOption('GDAL_CACHEMAX', '512')    # MB, tune to memory
# gdal.SetConfigOption('GDAL_DISABLE_READDIR_ON_OPEN', 'EMPTY_DIR')
sys.dont_write_bytecode = True

# Argument parsing
parser = argparse.ArgumentParser(description="MODIS Downloader")
parser.add_argument('--product', type=str, default=os.getenv('product', 'reflectance_250m'), help='MODIS product to download')
parser.add_argument('--reproj_lib', choices=['rioxarray', 'xesmf'], default=os.getenv('REPROJ_LIB', 'rioxarray'), help='Reprojection library to use')
parser.add_argument('--reproj_method', choices=['nearest', 'bilinear'], default=os.getenv('REPROJ_METHOD', 'nearest'), help='Reprojection method to use')
parser.add_argument('-d', '--delete_temp', action='store_true', default=False, help='Delete temporary files after processing')
parser.add_argument('--lon_min', type=float, default=os.getenv('lon_min', -70))
parser.add_argument('--lat_min', type=float, default=os.getenv('lat_min', -70))
parser.add_argument('--lon_max', type=float, default=os.getenv('lon_max', 70))
parser.add_argument('--lat_max', type=float, default=os.getenv('lat_max', 70))
parser.add_argument('--n_lon', type=int, default=os.getenv('n_lon', 7))
parser.add_argument('--n_lat', type=int, default=os.getenv('n_lat', 7))
parser.add_argument('--start_date', type=str, default=os.getenv('start_date', "2025-07-01"))
parser.add_argument('--end_date', type=str, default=os.getenv('end_date', "2025-07-05"))
parser.add_argument('--batch_days', type=int, default=os.getenv("batch_days", 30), help='Number of days per download batch')
parser.add_argument("--store_cloud", action="store_true", help="Store data in cloud storage")
parser.add_argument("--majortom_grid", action="store_true", help="Reproject to MajorTom grid (only supported for Zarr output format)")
parser.add_argument("--output_format", type=str, choices=["tiff", "zarr"], default=os.getenv("output_format", "zarr"), help="Output format for downloaded data")
parser.add_argument("--add_variables", action="store_true", default=False, help="Add new variables to an existing zarr store without re-appending existing time steps")
parser.add_argument("--variables_override", type=str, default=None, help="Comma-separated list of variables to download instead of the product defaults (e.g. 'sur_refl_b03')")
parser.add_argument("--locations", type=str, default=None, help="JSON list of events (name, centroid 'POINT (lon lat)', activationTime, lastUpdate). Replaces the bbox tiling and --start_date/--end_date with one bbox and date range per event")
parser.add_argument("--event_buffer_deg", type=float, default=1.0, help="Half-width in degrees of the bbox built around each event centroid (--locations only)")
parser.add_argument("--event_days_before", type=int, default=0, help="Extra days to download before each event's activationTime, e.g. for a pre-fire baseline (--locations only)")
args = parser.parse_args()

if args.majortom_grid and args.output_format != "zarr":
    raise ValueError("MajorTom grid is only supported with Zarr output format.")

products = {
        "LST": {
            "short_name": "MOD11A1",
            "variables": ["MODIS_Grid_Daily_1km_LST:LST_Day_1km"]
        },

        "modis_cloud_mask": {
            "short_name": "MOD35_L2",
            "variables": ["Cloud_Mask"],
            "raw_data_type" : "hdf",
            "resolution": 250,
            "patch_size": 256
        },

        "reflectance_250m": {
            "short_name": "MOD09GQ",
            "variables": ["sur_refl_b01",
                           "sur_refl_b02",
                           "QC_250m"
            ],
            "raw_data_type" : "hdf",
            "crs": "EPSG:6933",
            "resolution": 250,
            "patch_size": 256
        },
        "reflectance_500m": {
            "short_name": "MOD09GA",
            "variables": ["sur_refl_b01",
                          "sur_refl_b02",
                          "sur_refl_b03",
                          "state_1km"
            ],
            "raw_data_type" : "hdf",
            "crs": "EPSG:6933",
            "resolution": 500,
            "patch_size": 128
        },
        "NDVI_1km_monthly": {
            "short_name": "MOD13A3",
            "variables": ["NDVI",
                          "EVI",
                          "SummaryQA"
            ],
            "raw_data_type" : "hdf",
            "crs": "EPSG:6933",
            "resolution": 1000
        },
        "VIIRS_500m_night_monthly": {
            "short_name": "VNP46A3",
            "variables": ["NearNadir_Composite_Snow_Free",
                          "NearNadir_Composite_Snow_Free_Std",
                          "NearNadir_Composite_Snow_Free_Quality"
            ],
            "raw_data_type" : "h5"
        },

        "VIIRS_500m_night_daily": {
            "short_name": "VNP46A2",
            "variables": ["Gap_Filled_DNB_BRDF_Corrected_NTL",
                          "DNB_BRDF_Corrected_NTL",
                          "QF_Cloud_Mask"
            ],
            "raw_data_type" : "h5"
        },

        # VIIRS/NPP Active Fires 6-Min L2 Swath 375 m. Geolocation comes from the
        # matching VNP03IMG granule, fetched per swath. For the last ~week only, use
        # short_name "VNP14IMG_NRT" (LANCE keeps a rolling window, no archive).
        "viirs_active_fires": {
            "short_name": "VNP14IMG",
            "variables": ["fire_mask",
                          "frp"
            ],
            "raw_data_type": "nc",
            "collection": "002",
            "resolution": 375,
            "patch_size": 128
        },

        # Operational (NRT) VIIRS 375 m fire detections as points, rasterised per
        # overpass on the viirs_active_fires grid. Source picked by date: S-NPP NRT
        # archive on GEE (<= 2021) or FIRMS API VIIRS_NOAA21_NRT (>= 2024-01-17,
        # needs MAP_KEY). Variables: frp, confidence, bright_ti4, bright_ti5.
        "firms_nrt": {
            "short_name": "VIIRS_NRT_FIRMS",
            "variables": ["frp",
                          "confidence"
            ],
            "raw_data_type": "csv",
            "collection": "nrt",
            "resolution": 375,
            "patch_size": 128
        },

        # MODIS C6.1 Terra + Aqua fire locations (MCD14ML, version 6.03) via FIRMS
        # MODIS_SP (needs MAP_KEY), rasterised per overpass on the MODIS 1 km grid.
        # patch_size 52 → 104 px ≈ 96.4 km patches, ~ the viirs_active_fires footprint.
        # Variables: frp, confidence (0-100 %), brightness, bright_t31, type.
        "modis_fire_locations": {
            "short_name": "MCD14ML",
            "variables": ["frp",
                          "confidence"
            ],
            "raw_data_type": "csv",
            "collection": "061",
            "resolution": 1000,
            "patch_size": 52
        },

        "land_cover": {
            "short_name": "MCD12Q1",
            "variables": ["LC_Type1",
                          "LC_Type2",
                          "QC"
            ],
            "raw_data_type": "hdf",
            "crs": "EPSG:6933",
            "resolution": 500,
            "patch_size": 128
        },

        # LAI/FPAR 4-day composite. Registered here for reference; the June eu_africa
        # download matching MOD09GA_dataset.zarr's bboxes is done via
        # scripts/download_MCD15A3H.py.
        "LAI": {
            "short_name": "MCD15A3H",
            "variables": ["Lai_500m",
                          "Fpar_500m",
                          "FparLai_QC"
            ],
            "raw_data_type": "hdf",
            "crs": "EPSG:6933",
            "resolution": 500,
            "patch_size": 128
        },

        # GPWv4 is not MODIS — use scripts/download_GPWv4_latin_america.py directly.
        # Registered here for reference; pipeline_data.py does not process it.
        "gpw_population": {
            "short_name": "CIESIN_SEDAC_GPWv4_POPCOUNT_R11",
            "variables": ["population_count"],
            "raw_data_type": "tif",
            "crs": "EPSG:4326",
            "resolution": 30,        # arc-seconds (~1 km)
            "temporal": "quinquennial",
            "years": [2000, 2005, 2010, 2015, 2020]
        }
    }

def mask_env(value, visible=4):
    if not value:
        return "<not set>"
    if len(value) <= visible:
        return "*" * len(value)
    return value[:visible] + "****"

if args.store_cloud:
    print("AWS_ACCESS_KEY_ID:", mask_env(os.getenv("AWS_ACCESS_KEY_ID")))
    print("AWS_SECRET_ACCESS_KEY:", mask_env(os.getenv("AWS_SECRET_ACCESS_KEY")))
    print("AWS_S3_ENDPOINT:", os.getenv("AWS_S3_ENDPOINT") or "<not set>")

if args.majortom_grid and args.output_format != "zarr":
    logger.error("MajorTom grid is only supported with Zarr output format.")
    raise ValueError("MajorTom grid is only supported with Zarr output format.")

if args.majortom_grid:
    logger.info("******* Using MajorTom grid for download. *******")

variables = [v.strip() for v in args.variables_override.split(",")] if args.variables_override else products[args.product]["variables"]
short_name = products[args.product]["short_name"]
raw_data_type = products[args.product]["raw_data_type"]
resolution = products[args.product].get("resolution", None)
patch_size = products[args.product].get("patch_size", 256)
collection = products[args.product].get("collection", "061")

logger.info(f"Starting download for product: {args.product} ({short_name}) with variables: {variables}, patch_size: {patch_size}")

batch_days = args.batch_days

if args.locations:
    # Event mode: one bbox + date range per event, no tiling or land filter
    events = load_event_locations(args.locations, buffer_deg=args.event_buffer_deg, days_before=args.event_days_before)
    jobs = [(e["bbox"], e["date_range"]) for e in events]
    for e in events:
        logger.info(f"Event '{e['name']}': bbox={e['bbox']}, dates={e['date_range']}")
else:
    bboxes = generate_bboxes_fixed(
            lon_min=args.lon_min,
            lon_max=args.lon_max,
             lat_min=args.lat_min,
            lat_max=args.lat_max,
            n_lon=args.n_lon,
            n_lat=args.n_lat,
    )

    logger.info(f"Generated {len(bboxes)} total tiles for the area of interest.")

    if (Path(DATA_PATH) / "water_min.npy").exists():
        logger.info("Loading precomputed filtered bounding boxes from water_min.npy")
        water_min = np.load(Path(DATA_PATH) / "water_min.npy", allow_pickle=True).tolist()

    else:
        water_min = [
            tile
            for tile in tqdm(bboxes, desc="Filtering tiles")
            if tile_has_min_land_fraction(tile, scale=250, min_percentage=30)
        ]
        np.save(Path(DATA_PATH) / "water_min.npy", np.array(water_min))

    logger.info(f"Selected {len(water_min)} tiles out of {len(bboxes)} total tiles")
    # plot_boxes_on_map(water_min)

    jobs = [(bbox, (args.start_date, args.end_date)) for bbox in water_min]

# Loop over each bounding box and download
for i, (bbox, (start, end)) in tqdm(enumerate(jobs), desc="Processing tiles for download", total=len(jobs)):
    downloader = None
    try:

        downloader = EarthAccessDownloader(
            args=args,
            data_dir="/vsis3/mtg-fci-data/modis" if args.store_cloud else Path(DATA_PATH) / "modis",
            short_name=short_name,
            resolution = resolution,
            bbox= bbox,
            variables=variables,
            date_range=(start, end),
            collection_name=f"{short_name}_{collection}",
            output_format=args.output_format,
            raw_data_type=raw_data_type,
            add_new_variables=args.add_variables,
    )
        if args.delete_temp and downloader.temp_dir.exists():
            logger.warning("Deleting temporary directory as per user request.")
            shutil.rmtree( downloader.temp_dir)

        downloader.run(batch_days=batch_days, majortom_grid = args.majortom_grid, patch_size=patch_size, pixel_size=resolution)

    except Exception as e:
        if downloader is not None:
            downloader.cleanup()
        logger.error(e)
        logger.error(traceback.format_exc())
        continue
