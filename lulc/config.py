"""Study area, years, classes, Landsat settings and classifier parameters."""

BOUNDS = (33.88, -1.42, 35.38, 0.35)   # west, south, east, north: Nyanza's six counties
RES_DEG = 0.0005                       # output grid (~55 m); classification itself is 30 m Landsat
TILES = 12                             # the grid is fetched as TILES x TILES requests
WORKERS = 3                            # parallel Earth Engine requests

YEARS = [2000, 2010, 2024]
WINDOW = 1          # composite = all clear Landsat pixels from year-1 .. year+1
FALLBACK = 3        # pixels still empty are filled from year-3 .. year+3

# Reference period for training labels: ESA WorldCover 2021 and a 2020-2022 composite.
REFERENCE_YEAR = 2021
WORLDCOVER = 'ESA/WorldCover/v200'
DYNAMIC_WORLD = 'GOOGLE/DYNAMICWORLD/V1'
SURFACE_WATER = 'JRC/GSW1_4/GlobalSurfaceWater'
DEM = 'USGS/SRTMGL1_003'
PERMANENT_WATER_OCC = 90   # % occurrence: Lake Victoria's open water is left out of every statistic

LANDSAT = {
    'LT05': 'LANDSAT/LT05/C02/T1_L2',
    'LE07': 'LANDSAT/LE07/C02/T1_L2',
    'LC08': 'LANDSAT/LC08/C02/T1_L2',
    'LC09': 'LANDSAT/LC09/C02/T1_L2',
}
MAX_SCENE_CLOUD = 70

# --- Classes -------------------------------------------------------------------
# code: (name, colour, WorldCover codes, Dynamic World codes)
CLASSES = {
    1: ('Tree cover', '#2d6a4f', [10], [1]),
    2: ('Grassland & shrub', '#b5c99a', [20, 30, 60, 70, 100], [2, 5, 7, 8]),
    3: ('Cropland', '#e9c46a', [40], [4]),
    4: ('Built-up', '#e63946', [50], [6]),
    5: ('Water', '#3a86ff', [80], [0]),
    6: ('Wetland', '#7b2cbf', [90, 95], [3]),
}

# --- Training sample migration ----------------------------------------------------
SAMPLES_PER_CLASS = 1000   # stratified random points drawn from WorldCover 2021
KEEP_STABLE = 0.6          # per class, keep the 60% of points with the least spectral change
TEST_SHARE = 0.3           # held out for the accuracy assessment
# Training samples per class are scaled by (class area share / largest share) ** PRIOR_EXPONENT,
# so rare classes are not over-predicted. 0 = equal samples per class (built-up then came out
# ~10x too large); 0.5 = square-root allocation, which matched WorldCover's class shares.
PRIOR_EXPONENT = 0.5
MIN_TRAIN_PER_CLASS = 40
SEED = 7

TREES = 200

