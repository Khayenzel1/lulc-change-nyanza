"""Local maths: sample migration, train/test split, error matrices, areas and change."""

import numpy as np

from . import config

BANDS = ['blue', 'green', 'red', 'nir', 'swir1', 'swir2']


def spectral_change(a, b):
    """Euclidean distance between two surface-reflectance vectors (dicts of bands)."""
    return float(np.sqrt(sum((a[k] - b[k]) ** 2 for k in BANDS)))


def migrate(points, year_rows, ref_rows, keep=config.KEEP_STABLE):
    """Keep, per class, the `keep` share of points whose spectra changed least
    between the reference period and the target year. Returns training rows."""
    by_class = {}
    for (lon, lat, cls), row, ref in zip(points, year_rows, ref_rows):
        if row is None or ref is None or any(row.get(k) is None for k in row):
            continue
        by_class.setdefault(cls, []).append((spectral_change(row, ref), {**row, 'class': cls,
                                                                          'lon': lon, 'lat': lat}))
    kept = []
    for cls, items in sorted(by_class.items()):
        items.sort(key=lambda t: t[0])
        n = max(1, int(round(len(items) * keep)))
        kept += [r for _, r in items[:n]]
    return kept


def split(rows, test_share=config.TEST_SHARE, seed=config.SEED):
    """Stratified random split -> (train, test)."""
    rng = np.random.default_rng(seed)
    train, test = [], []
    classes = sorted({r['class'] for r in rows})
    for c in classes:
        sub = [r for r in rows if r['class'] == c]
        idx = rng.permutation(len(sub))
        n_test = int(round(len(sub) * test_share))
        test += [sub[i] for i in idx[:n_test]]
        train += [sub[i] for i in idx[n_test:]]
    return train, test


def allocate(train, shares, exponent, minimum, seed=0):
    """Subsample training rows so class counts scale with (share / max share) ** exponent."""
    rng = np.random.default_rng(seed)
    smax = max(shares.values())
    out = []
    for c in sorted({r['class'] for r in train}):
        rows = [r for r in train if r['class'] == c]
        n = int(round(len(rows) * (shares.get(c, 0) / smax) ** exponent))
        n = min(len(rows), max(minimum, n))
        out += [rows[i] for i in rng.permutation(len(rows))[:n]]
    return out


def weighted_overall(producers, shares, codes):
    """Area-weighted overall accuracy for a test set stratified by reference class:
    sum over classes of (reference area share x producer's accuracy)."""
    w = np.array([shares[c] for c in codes], dtype=float)
    w = w / w.sum()
    return float(np.nansum(w * np.asarray(producers)))


def error_matrix(truth, pred, codes):
    """Rows = reference class, columns = predicted class."""
    pos = {c: i for i, c in enumerate(codes)}
    m = np.zeros((len(codes), len(codes)), dtype=int)
    for t, p in zip(truth, pred):
        if t in pos and p in pos:
            m[pos[t], pos[p]] += 1
    return m


def accuracy_stats(m):
    m = np.asarray(m, dtype=float)
    n = m.sum()
    oa = np.trace(m) / n if n else float('nan')
    pe = (m.sum(0) * m.sum(1)).sum() / n ** 2 if n else float('nan')
    kappa = (oa - pe) / (1 - pe) if pe < 1 else float('nan')
    with np.errstate(invalid='ignore', divide='ignore'):
        producers = np.diag(m) / m.sum(1)   # recall: share of reference pixels found
        users = np.diag(m) / m.sum(0)       # precision: share of mapped pixels correct
        f1 = 2 * producers * users / (producers + users)
    return {'overall': oa, 'kappa': kappa, 'producers': producers, 'users': users, 'f1': f1}


def merge_classes(m, i, j):
    """Error matrix with classes at indices i and j merged into one (kept at i)."""
    m = np.asarray(m, dtype=float).copy()
    m[i] += m[j]
    m[:, i] += m[:, j]
    keep = [k for k in range(m.shape[0]) if k != j]
    return m[np.ix_(keep, keep)]


def cell_area_km2(shape, bounds=config.BOUNDS, res=config.RES_DEG):
    """Per-row cell area (km^2) for a lat/lon grid, broadcast to `shape`."""
    rows, cols = shape
    n = bounds[3]
    lat = np.radians(n - (np.arange(rows) + 0.5) * res)
    a = (res * 110.574) * (res * 111.320 * np.cos(lat))
    return np.repeat(a[:, None], cols, axis=1)


def class_areas(classes, area, labels=None, n_zones=0, codes=tuple(config.CLASSES)):
    """km^2 per class, overall (labels None) or per zone -> array [zone, class]."""
    if labels is None:
        return np.array([area[classes == c].sum() for c in codes])
    out = np.zeros((n_zones, len(codes)))
    for z in range(n_zones):
        m = labels == z
        for j, c in enumerate(codes):
            out[z, j] = area[m & (classes == c)].sum()
    return out


def transition_matrix(a, b, area, codes=tuple(config.CLASSES)):
    """km^2 that were class i in map `a` and class j in map `b`."""
    valid = (a > 0) & (b > 0)
    pos = np.zeros(256, dtype=int) - 1
    for i, c in enumerate(codes):
        pos[c] = i
    k = len(codes)
    ia, ib = pos[a[valid]], pos[b[valid]]
    ok = (ia >= 0) & (ib >= 0)
    flat = ia[ok] * k + ib[ok]
    return np.bincount(flat, weights=area[valid][ok], minlength=k * k).reshape(k, k)


def majority_filter(classes, size=3):
    """Remove single-pixel speckle: each cell takes its 3x3 neighbourhood's most common class."""
    from scipy import ndimage
    codes = list(config.CLASSES)
    counts = np.stack([ndimage.uniform_filter((classes == c).astype(float), size=size) for c in codes])
    best = np.array(codes, dtype='uint8')[np.argmax(counts, axis=0)]
    return np.where(classes > 0, best, 0).astype('uint8')
