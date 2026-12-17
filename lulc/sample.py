"""Pull Earth Engine images down as NumPy grids, tile by tile, with an on-disk cache."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import time

import numpy as np

NODATA = 255


def grid_shape(bounds, res):
    w, s, e, n = bounds
    return round((n - s) / res), round((e - w) / res)


def _fetch_tile(image, x0, y0, width, height, res, retries=3):
    import ee
    request = {
        'expression': image.unmask(NODATA).toByte(),
        'fileFormat': 'NUMPY_NDARRAY',
        'grid': {
            'dimensions': {'width': width, 'height': height},
            'affineTransform': {'scaleX': res, 'shearX': 0, 'translateX': x0,
                                'shearY': 0, 'scaleY': -res, 'translateY': y0},
            'crsCode': 'EPSG:4326',
        },
    }
    for attempt in range(retries):
        try:
            raw = ee.data.computePixels(request)
            return np.asarray(raw[raw.dtype.names[0]], dtype='uint8')
        except Exception as exc:
            msg = str(exc)
            # Too much data under one tile (many overlapping scenes): split it in four.
            if 'memory limit' in msg and min(width, height) >= 60:
                hw, hh = width // 2, height // 2
                out = np.empty((height, width), dtype='uint8')
                for (dx, dy, w_, h_) in [(0, 0, hw, hh), (hw, 0, width - hw, hh),
                                         (0, hh, hw, height - hh), (hw, hh, width - hw, height - hh)]:
                    out[dy:dy + h_, dx:dx + w_] = _fetch_tile(image, x0 + dx * res, y0 - dy * res,
                                                              w_, h_, res, retries)
                return out
            if attempt == retries - 1:
                raise
            # Concurrency limit or transient error: back off and retry.
            time.sleep(15 * (attempt + 1) if 'Too Many Requests' in msg else 5 * (attempt + 1))


def fetch_classes(image, bounds, res, tiles, workers, progress=None, tile_dir=None):
    """Single-band byte image -> 2-D uint8 array (0 = no data). Row 0 is north.

    With `tile_dir`, each finished tile is saved there and reused on the next
    call, so a failed tile costs only itself.
    """
    w, _, _, n = bounds
    rows, cols = grid_shape(bounds, res)
    r_edges = [int(v) for v in np.linspace(0, rows, tiles + 1)]
    c_edges = [int(v) for v in np.linspace(0, cols, tiles + 1)]
    out = np.zeros((rows, cols), dtype='uint8')
    jobs = [(i, j) for i in range(tiles) for j in range(tiles)]
    if tile_dir:
        tile_dir = Path(tile_dir)
        tile_dir.mkdir(parents=True, exist_ok=True)

    def run(ij):
        i, j = ij
        r0, r1, c0, c1 = r_edges[i], r_edges[i + 1], c_edges[j], c_edges[j + 1]
        f = tile_dir / f'{i:02d}_{j:02d}.npy' if tile_dir else None
        if f is not None and f.exists():
            arr = np.load(f)
        else:
            arr = _fetch_tile(image, w + c0 * res, n - r0 * res, c1 - c0, r1 - r0, res, retries=4)
            if f is not None:
                np.save(f, arr)
        return r0, r1, c0, c1, arr

    failed = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run, ij): ij for ij in jobs}
        for k, fut in enumerate(as_completed(futures), 1):
            try:
                r0, r1, c0, c1, arr = fut.result()
                out[r0:r1, c0:c1] = arr
            except Exception as exc:  # report every failed tile, then stop
                failed.append((futures[fut], str(exc)[:120]))
            if progress:
                progress(k, len(jobs))
    if failed:
        raise RuntimeError(f'{len(failed)} tiles failed (finished tiles are cached); first: {failed[0]}')
    out[out == NODATA] = 0
    return out


def cached(cache_file, compute, refresh=False):
    """Load an array or JSON-able dict from cache, else compute and store it."""
    cache_file = Path(cache_file)
    if cache_file.exists() and not refresh:
        if cache_file.suffix == '.npy':
            return np.load(cache_file)
        import json
        return json.loads(cache_file.read_text(encoding='utf-8'))
    value = compute()
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    if cache_file.suffix == '.npy':
        np.save(cache_file, value)
    else:
        import json
        cache_file.write_text(json.dumps(value, indent=1), encoding='utf-8')
    return value
