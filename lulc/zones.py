"""Rasterise county and constituency polygons onto the analysis grid."""

import json
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MplPath

from . import config

DATA = Path(__file__).resolve().parent.parent / 'data'


def cell_centres(bounds=config.BOUNDS, res=config.RES_DEG):
    w, s, e, n = bounds
    rows, cols = round((n - s) / res), round((e - w) / res)
    lon = w + (np.arange(cols) + 0.5) * res
    lat = n - (np.arange(rows) + 0.5) * res
    return np.meshgrid(lon, lat)


def _polys(geom):
    return [geom['coordinates']] if geom['type'] == 'Polygon' else geom['coordinates']


def load(name):
    with open(DATA / f'{name}.geojson', encoding='utf-8') as f:
        return json.load(f)['features']


def rasterise(features, key, bounds=config.BOUNDS, res=config.RES_DEG):
    """Label grid: index into `names` for each cell, -1 outside every polygon."""
    lon, lat = cell_centres(bounds, res)
    pts = np.column_stack([lon.ravel(), lat.ravel()])
    labels = np.full(pts.shape[0], -1, dtype=int)
    names = []
    for idx, feat in enumerate(features):
        names.append(feat['properties'][key])
        inside = np.zeros(pts.shape[0], dtype=bool)
        for poly in _polys(feat['geometry']):
            ring = MplPath(poly[0])
            hit = ring.contains_points(pts)
            for hole in poly[1:]:
                hit &= ~MplPath(hole).contains_points(pts)
            inside |= hit
        labels[inside & (labels < 0)] = idx
    return labels.reshape(lon.shape), names
