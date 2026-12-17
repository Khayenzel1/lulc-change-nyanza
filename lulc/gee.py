"""Earth Engine side: harmonised Landsat composites, label sampling, Random Forest
classification. Sample filtering, splitting and accuracy happen locally (lulc/accuracy.py)."""

import json
from pathlib import Path

import ee

from . import config

DATA = Path(__file__).resolve().parent.parent / 'data'
BANDS = ['blue', 'green', 'red', 'nir', 'swir1', 'swir2']
FEATURES = BANDS + ['ndvi', 'ndvi_p10', 'ndvi_p90', 'mndwi', 'ndbi', 'elevation', 'slope']

# Landsat 5/7 TM/ETM+ -> Landsat 8 OLI surface reflectance (Roy et al., 2016, OLS)
ETM_TO_OLI = {
    'slope': [0.8474, 0.8483, 0.9047, 0.8462, 0.8937, 0.9071],
    'intercept': [0.0003, 0.0088, 0.0061, 0.0412, 0.0254, 0.0172],
}


class EarthEngineSetupError(RuntimeError):
    pass


def initialize(project, service_account=None, key_file=None):
    if not project:
        raise EarthEngineSetupError('No Google Cloud project given. Set EE_PROJECT in .env or pass --project.')
    try:
        if service_account and key_file:
            ee.Initialize(ee.ServiceAccountCredentials(service_account, key_file), project=project)
        else:
            ee.Initialize(project=project)
    except Exception as exc:
        raise EarthEngineSetupError(
            f'Could not connect to Earth Engine with project "{project}": {exc}\n'
            'Run `earthengine authenticate`, or set EE_SERVICE_ACCOUNT and EE_KEY_FILE in .env.'
        ) from exc


def roi():
    w, s, e, n = config.BOUNDS
    return ee.Geometry.Rectangle([w, s, e, n], proj='EPSG:4326', geodesic=False)


def counties():
    with open(DATA / 'nyanza_counties.geojson', encoding='utf-8') as f:
        return ee.FeatureCollection(json.load(f))


def study_mask():
    """1 inside the six counties, excluding Lake Victoria's permanent open water."""
    inside = ee.Image(0).byte().paint(counties(), 1)
    occ = ee.Image(config.SURFACE_WATER).select('occurrence').unmask(0)
    return inside.And(occ.lt(config.PERMANENT_WATER_OCC)).rename('mask')


# --- Landsat -----------------------------------------------------------------------

def _prep(img, sensor):
    qa = img.select('QA_PIXEL')
    clear = (qa.bitwiseAnd(0b111111).eq(0)            # fill, dilated cloud, cirrus, cloud, shadow, snow
             .And(img.select('QA_RADSAT').eq(0)))
    if sensor in ('LC08', 'LC09'):
        src = ['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B6', 'SR_B7']
    else:
        src = ['SR_B1', 'SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B7']
    sr = img.select(src, BANDS).multiply(0.0000275).add(-0.2)
    if sensor in ('LT05', 'LE07'):
        sr = sr.multiply(ETM_TO_OLI['slope']).add(ETM_TO_OLI['intercept'])
    sr = sr.updateMask(clear).updateMask(sr.reduce(ee.Reducer.min()).gt(0))
    ndvi = sr.normalizedDifference(['nir', 'red']).rename('ndvi')
    return sr.addBands(ndvi).toFloat().copyProperties(img, ['system:time_start'])


def _collection(start, end):
    y0, y1 = int(start[:4]), int(end[:4])
    sensors = []
    if y0 <= 2011:
        sensors.append('LT05')
    if y1 >= 1999:
        sensors.append('LE07')
    if y1 >= 2013:
        sensors += ['LC08', 'LC09']
    out = None
    for s in sensors:
        col = (ee.ImageCollection(config.LANDSAT[s]).filterBounds(roi()).filterDate(start, end)
               .filter(ee.Filter.lt('CLOUD_COVER', config.MAX_SCENE_CLOUD))
               .map(lambda img, s=s: _prep(img, s)))
        out = col if out is None else out.merge(col)
    return out


def _composite(col):
    ndvi = col.select('ndvi')
    return ee.Image.cat([
        col.select(BANDS).median(),
        ndvi.median().rename('ndvi'),
        ndvi.reduce(ee.Reducer.percentile([10])).rename('ndvi_p10'),
        ndvi.reduce(ee.Reducer.percentile([90])).rename('ndvi_p90'),
    ])


def composite(year, window=config.WINDOW, fallback=config.FALLBACK):
    """Median composite of clear, harmonised Landsat pixels, plus indices and terrain."""
    def span(w):
        return f'{year - w}-01-01', f'{year + w + 1}-01-01'
    img = _composite(_collection(*span(window)))
    if fallback:
        img = img.unmask(_composite(_collection(*span(fallback))))
    mndwi = img.normalizedDifference(['green', 'swir1']).rename('mndwi')
    ndbi = img.normalizedDifference(['swir1', 'nir']).rename('ndbi')
    dem = ee.Image(config.DEM).select('elevation')
    slope = ee.Terrain.slope(dem).rename('slope')
    return ee.Image.cat([img, mndwi, ndbi, dem.toFloat(), slope]).select(FEATURES).clip(roi())


def scene_count(year, window=config.WINDOW):
    return _collection(f'{year - window}-01-01', f'{year + window + 1}-01-01').size()


# --- Labels ------------------------------------------------------------------------

def _remap(img, which):
    src, dst = [], []
    for code, (_name, _col, wc, dw) in config.CLASSES.items():
        for v in (wc if which == 'wc' else dw):
            src.append(v)
            dst.append(code)
    return img.remap(src, dst, 0).rename('class')


def worldcover():
    return _remap(ee.ImageCollection(config.WORLDCOVER).first().select('Map'), 'wc')


def dynamic_world(year):
    dw = (ee.ImageCollection(config.DYNAMIC_WORLD).filterBounds(roi())
          .filterDate(f'{year}-01-01', f'{year + 1}-01-01').select('label').mode())
    return _remap(dw, 'dw')


def candidate_points():
    """Stratified random points from WorldCover 2021 in the study area: [(lon, lat, class)]."""
    labels = worldcover().updateMask(study_mask()).selfMask()
    out = []
    for code in config.CLASSES:  # one request per class: getInfo is capped at 5,000 features
        fc = labels.updateMask(labels.eq(code)).stratifiedSample(
            numPoints=config.SAMPLES_PER_CLASS, classBand='class', region=roi(), scale=30,
            seed=config.SEED + code, geometries=True, tileScale=4,
        )
        out += [(f['geometry']['coordinates'][0], f['geometry']['coordinates'][1], f['properties']['class'])
                for f in fc.getInfo()['features']]
    return out


def class_shares():
    """Share of the study area in each class according to WorldCover 2021."""
    h = worldcover().updateMask(study_mask()).reduceRegion(
        ee.Reducer.frequencyHistogram(), roi(), scale=100, maxPixels=1e10, tileScale=4).getInfo()['class']
    total = sum(h.values())
    return {int(k): v / total for k, v in h.items() if int(k) in config.CLASSES}


def _points_fc(points):
    return ee.FeatureCollection([ee.Feature(ee.Geometry.Point([p[0], p[1]]), {'i': i})
                                 for i, p in enumerate(points)])


def sample_image(image, points, props):
    """Values of `image` bands `props` at (lon, lat, ...) points; None where masked."""
    got = image.sampleRegions(collection=_points_fc(points), properties=['i'], scale=30,
                              tileScale=8).getInfo()
    out = [None] * len(points)
    for f in got['features']:
        p = f['properties']
        out[p['i']] = {k: p.get(k) for k in props}
    return out


def sample_composite(year, points):
    return sample_image(composite(year), points, FEATURES)


# --- Classification ------------------------------------------------------------------

def _rows_fc(rows, with_class=True):
    feats = []
    for i, r in enumerate(rows):
        props = {k: round(float(r[k]), 5) for k in FEATURES}
        props['i'] = i
        if with_class:
            props['class'] = int(r['class'])
        feats.append(ee.Feature(None, props))
    return ee.FeatureCollection(feats)


def classifier(train_rows):
    return ee.Classifier.smileRandomForest(numberOfTrees=config.TREES, seed=config.SEED).train(
        features=_rows_fc(train_rows), classProperty='class', inputProperties=FEATURES)


def predict_rows(rf, rows):
    """Classify client-side rows in Earth Engine; returns predicted codes in input order."""
    got = _rows_fc(rows, with_class=False).classify(rf).getInfo()['features']
    pred = [0] * len(rows)
    for f in got:
        pred[f['properties']['i']] = f['properties']['classification']
    return pred


def importance(rf):
    return ee.Dictionary(rf.explain()).get('importance').getInfo()


def classified_image(year, rf):
    return composite(year).classify(rf).rename('class').toByte().updateMask(study_mask())


def dynamic_world_image(year):
    return dynamic_world(year).toByte().updateMask(study_mask())


def mask_image():
    return study_mask().toByte()
