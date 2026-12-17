"""Maps and charts (matplotlib), styled for a dark page."""

from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402

from . import config, zones  # noqa: E402

BG = '#0b0f12'
INK = '#e8eef0'
MUTED = '#8a9aa3'
LAKE = '#123642'
CODES = list(config.CLASSES)
NAMES = [config.CLASSES[c][0] for c in CODES]
COLOURS = [config.CLASSES[c][1] for c in CODES]
CMAP = ListedColormap(COLOURS)
NORM = BoundaryNorm(np.arange(0.5, len(CODES) + 1.5), CMAP.N)
EXTENT = (config.BOUNDS[0], config.BOUNDS[2], config.BOUNDS[1], config.BOUNDS[3])

CHANGE_CATS = [
    ('No change', '#2a3338'),
    ('Became built-up', '#e63946'),
    ('Tree cover to cropland', '#f4a261'),
    ('Grass/shrub to cropland', '#e9c46a'),
    ('Other tree cover loss', '#9d4edd'),
    ('Wetland loss', '#4cc9f0'),
    ('Tree cover gain', '#52b788'),
    ('Other change', '#6c757d'),
]


def _style():
    plt.rcParams.update({
        'figure.facecolor': BG, 'axes.facecolor': BG, 'savefig.facecolor': BG,
        'text.color': INK, 'axes.labelcolor': MUTED, 'axes.edgecolor': '#24323a',
        'xtick.color': MUTED, 'ytick.color': MUTED, 'font.size': 9, 'font.family': 'DejaVu Sans',
    })


def _rings(features):
    for f in features:
        g = f['geometry']
        for poly in ([g['coordinates']] if g['type'] == 'Polygon' else g['coordinates']):
            yield np.asarray(poly[0])


def _frame(ax, labels=False):
    feats = zones.load('nyanza_counties')
    for r in _rings(feats):
        ax.plot(r[:, 0], r[:, 1], color=INK, lw=0.6, alpha=0.75, zorder=4)
    if labels:
        for f in feats:
            r = max(_rings([f]), key=len)
            ax.text(r[:, 0].mean(), r[:, 1].mean(), f['properties']['county'], fontsize=7.5, color=INK,
                    ha='center', va='center', weight='bold', zorder=5,
                    bbox=dict(boxstyle='round,pad=0.2', fc=BG, ec='none', alpha=0.6))
    ax.set_xlim(EXTENT[0], EXTENT[1])
    ax.set_ylim(EXTENT[2], EXTENT[3])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect('equal')
    for s in ax.spines.values():
        s.set_visible(False)


def _show(ax, classes):
    ax.imshow(np.full((2, 2), 1.0), extent=EXTENT, cmap=ListedColormap([LAKE]), zorder=0)
    ax.imshow(np.where(classes > 0, classes, np.nan), extent=EXTENT, cmap=CMAP, norm=NORM,
              interpolation='nearest', zorder=1)


def _legend(fig, x, y, step=0.035, size=8.5, items=None):
    for i, (name, colour) in enumerate(items or zip(NAMES, COLOURS)):
        yy = y - i * step
        fig.patches.append(plt.Rectangle((x, yy), 0.014, step * 0.65, color=colour, transform=fig.transFigure))
        fig.text(x + 0.02, yy + step * 0.12, name, fontsize=size)


def _credit():
    return ('Landsat 5/7/8/9 Collection 2 surface reflectance (USGS), ESA WorldCover 2021 training labels, '
            'Dynamic World, JRC Global Surface Water, SRTM, geoBoundaries. Random Forest in Google Earth Engine.')


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def change_categories(a, b):
    """Category index (CHANGE_CATS order) for each cell of a from->to pair; -1 off map."""
    tree, grass, crop, built, water, wet = CODES
    cat = np.full(a.shape, 7, dtype=int)
    cat[a == b] = 0
    cat[(a != built) & (b == built)] = 1
    cat[(a == tree) & (b == crop)] = 2
    cat[(a == grass) & (b == crop)] = 3
    cat[(a == tree) & ~np.isin(b, [tree, crop, built])] = 4
    cat[(a == wet) & ~np.isin(b, [wet, built, crop])] = 5
    cat[(a == wet) & (b == crop)] = 5
    cat[(a != tree) & (b == tree)] = 6
    cat[(a == 0) | (b == 0)] = -1
    return cat


def year_maps(maps, path):
    _style()
    years = list(maps)
    fig, axes = plt.subplots(1, len(years), figsize=(5 * len(years), 6.4), dpi=180)
    for ax, y in zip(axes, years):
        _show(ax, maps[y])
        _frame(ax)
        ax.set_title(str(y), fontsize=15, weight='bold', loc='left', color=INK)
    fig.suptitle('Nyanza land use / land cover', fontsize=16, weight='bold', x=0.01, ha='left', y=0.985)
    for i, (name, colour) in enumerate(zip(NAMES, COLOURS)):
        x = 0.06 + i * 0.15
        fig.patches.append(plt.Rectangle((x, 0.045), 0.012, 0.025, color=colour, transform=fig.transFigure))
        fig.text(x + 0.017, 0.05, name, fontsize=9)
    fig.text(0.01, 0.008, _credit(), fontsize=6, color=MUTED)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.1, wspace=0.03)
    _save(fig, path)


def single_map(classes, year, path):
    _style()
    fig = plt.figure(figsize=(8, 8.4), dpi=220)
    ax = fig.add_axes([0.02, 0.05, 0.78, 0.86])
    _show(ax, classes)
    _frame(ax, labels=True)
    _legend(fig, 0.81, 0.72)
    fig.text(0.02, 0.945, f'Land use / land cover, {year}', fontsize=14, weight='bold')
    fig.text(0.02, 0.012, _credit(), fontsize=4.6, color=MUTED)
    _save(fig, path)


def change_map(a, b, ya, yb, path):
    _style()
    cat = change_categories(a, b)
    cmap = ListedColormap([c for _, c in CHANGE_CATS])
    fig = plt.figure(figsize=(8, 8.4), dpi=220)
    ax = fig.add_axes([0.02, 0.05, 0.74, 0.86])
    ax.imshow(np.full((2, 2), 1.0), extent=EXTENT, cmap=ListedColormap([LAKE]), zorder=0)
    ax.imshow(np.where(cat >= 0, cat, np.nan), extent=EXTENT, cmap=cmap,
              norm=BoundaryNorm(np.arange(-0.5, len(CHANGE_CATS) + 0.5), cmap.N),
              interpolation='nearest', zorder=1)
    _frame(ax, labels=True)
    _legend(fig, 0.77, 0.74, items=CHANGE_CATS, size=8)
    fig.text(0.02, 0.945, f'Land cover change, {ya} to {yb}', fontsize=14, weight='bold')
    fig.text(0.02, 0.012, _credit(), fontsize=4.6, color=MUTED)
    _save(fig, path)


def area_chart(totals, path):
    _style()
    years = list(totals)
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=170)
    x = np.arange(len(NAMES))
    w = 0.8 / len(years)
    shades = [0.45, 0.7, 1.0]
    for i, y in enumerate(years):
        ax.bar(x + (i - (len(years) - 1) / 2) * w, totals[y], w * 0.95, label=str(y),
               color=COLOURS, alpha=shades[i % 3], edgecolor=BG)
    ax.set_xticks(x, NAMES)
    ax.set_ylabel('km²')
    ax.set_title('Area by class (bars left to right: ' + ', '.join(map(str, years)) + ')', loc='left', color=INK)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    _save(fig, path)


def transition_heatmap(m, ya, yb, path):
    _style()
    fig, ax = plt.subplots(figsize=(7.4, 6), dpi=170)
    share = m / m.sum(1, keepdims=True) * 100
    ax.imshow(share, cmap='magma', vmin=0, vmax=100)
    for i in range(len(NAMES)):
        for j in range(len(NAMES)):
            ax.text(j, i, f'{m[i, j]:,.0f}\n{share[i, j]:.0f}%', ha='center', va='center', fontsize=7,
                    color='#000' if share[i, j] > 60 else INK)
    ax.set_xticks(range(len(NAMES)), NAMES, rotation=30, ha='right')
    ax.set_yticks(range(len(NAMES)), NAMES)
    ax.set_xlabel(f'Class in {yb}')
    ax.set_ylabel(f'Class in {ya}')
    ax.set_title(f'Where each {ya} class went by {yb} (km² and % of row)', loc='left', color=INK)
    fig.tight_layout()
    _save(fig, path)


def overview(maps, totals, trans, stats, path):
    """16:9 portfolio panel: first and last map, change by class, accuracy."""
    _style()
    years = list(maps)
    first, last = years[0], years[-1]
    fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
    fig.text(0.02, 0.945, f'How Nyanza\'s land changed, {first}–{last}', fontsize=18, weight='bold')
    fig.text(0.02, 0.905, 'Random Forest classification of harmonised Landsat composites, 30 m, with '
             'training labels migrated from ESA WorldCover 2021', fontsize=9, color=MUTED)
    for k, y in enumerate([first, last]):
        ax = fig.add_axes([0.0 + k * 0.265, 0.12, 0.27, 0.77])
        _show(ax, maps[y])
        _frame(ax)
        ax.text(0.04, 0.96, str(y), transform=ax.transAxes, fontsize=15, weight='bold', va='top')
    for x, name, colour in zip([0.02, 0.10, 0.205, 0.285, 0.36, 0.425], NAMES, COLOURS):
        fig.patches.append(plt.Rectangle((x, 0.075), 0.011, 0.022, color=colour, transform=fig.transFigure))
        fig.text(x + 0.015, 0.079, name, fontsize=8)

    bx = fig.add_axes([0.68, 0.50, 0.29, 0.34])
    change = totals[last] - totals[first]
    order = np.argsort(change)
    bx.barh([NAMES[i] for i in order], change[order], color=[COLOURS[i] for i in order], height=0.65)
    bx.axvline(0, color=MUTED, lw=0.8)
    for y_, i in enumerate(order):
        pct = 100 * change[i] / totals[first][i] if totals[first][i] else 0
        bx.text(change[i], y_, f'  {change[i]:+,.0f} km² ({pct:+.0f}%)  ', va='center', fontsize=7.5,
                ha='left' if change[i] >= 0 else 'right', color=INK)
    lo, hi = change.min(), change.max()
    pad = (hi - lo) * 0.55
    bx.set_xlim(lo - pad, hi + pad)
    bx.set_title(f'Net change by class, {first}–{last}', fontsize=10, loc='left', color=INK)
    bx.tick_params(labelsize=7.5)
    for s in ('top', 'right'):
        bx.spines[s].set_visible(False)

    tree, grass, crop, built, water, wet = range(6)
    lines = [
        f'Built-up: {totals[first][built]:,.0f} → {totals[last][built]:,.0f} km²',
        f'Tree cover to cropland: {trans[tree, crop]:,.0f} km²',
        f'Grass/shrub to cropland: {trans[grass, crop]:,.0f} km²',
        f'Wetland lost: {trans[wet].sum() - trans[wet, wet]:,.0f} km² of {totals[first][wet]:,.0f}',
        '',
        'Accuracy on held-out samples:',
        '        6 classes    grass + crop merged',
    ] + [f'  {y}:   {stats[y]["overall"] * 100:.0f}%              {stats[y]["merged"] * 100:.0f}%' for y in years]
    fig.text(0.575, 0.40, '\n'.join(lines), fontsize=9, va='top', linespacing=1.55)
    fig.text(0.02, 0.015, _credit(), fontsize=5.6, color=MUTED)
    _save(fig, path)
