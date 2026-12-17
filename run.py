"""Nyanza land use / land cover classification and change, 2000-2010-2024.

    python run.py              # run everything; each Earth Engine stage is cached in outputs/cache
    python run.py --refresh    # recompute every Earth Engine stage
    python run.py --offline    # tables and figures from the cache only
"""

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from lulc import accuracy as acc
from lulc import config, sample, zones

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs'
CACHE = OUT / 'cache'
CODES = list(config.CLASSES)
NAMES = [config.CLASSES[c][0] for c in CODES]


def log(msg):
    print(time.strftime('%H:%M:%S'), msg, flush=True)


def earth_engine_stages(refresh):
    from lulc import gee

    points = sample.cached(CACHE / 'points.json', gee.candidate_points, refresh)
    log(f'{len(points)} candidate points from WorldCover {config.REFERENCE_YEAR}')

    def sample_year(year):
        def compute():
            chunks = [points[i:i + 250] for i in range(0, len(points), 250)]
            with ThreadPoolExecutor(max_workers=config.WORKERS) as pool:
                parts = list(pool.map(lambda c: gee.sample_composite(year, c), chunks))
            return [r for part in parts for r in part]
        return sample.cached(CACHE / f'samples_{year}.json', compute, refresh)

    shares = {int(k): v for k, v in sample.cached(CACHE / 'class_shares.json', gee.class_shares, refresh).items()}
    ref_rows = sample_year(config.REFERENCE_YEAR)
    log(f'sampled reference composite {config.REFERENCE_YEAR}')

    results = {}
    for year in config.YEARS:
        rows = sample_year(year)
        kept = acc.migrate(points, rows, ref_rows)
        train, test = acc.split(kept)
        train = acc.allocate(train, shares, config.PRIOR_EXPONENT, config.MIN_TRAIN_PER_CLASS, config.SEED)
        log(f'{year}: {len(kept)} stable samples kept of {sum(r is not None for r in rows)} '
            f'({len(train)} train after area allocation / {len(test)} test)')
        rf = gee.classifier(train)

        def assess():
            pred = gee.predict_rows(rf, test)
            m = acc.error_matrix([r['class'] for r in test], pred, CODES)
            return {'matrix': m.tolist(), 'n_train': len(train), 'n_test': len(test),
                    'importance': gee.importance(rf),
                    'scenes': gee.scene_count(year).getInfo()}
        results[year] = sample.cached(CACHE / f'accuracy_{year}.json', assess, refresh)

        def classify():
            log(f'{year}: classifying {config.TILES * config.TILES} tiles...')
            return sample.fetch_classes(gee.classified_image(year, rf), config.BOUNDS, config.RES_DEG,
                                        config.TILES, config.WORKERS, tile_dir=CACHE / f'tiles_{year}',
                                        progress=lambda k, n: k % (config.TILES * 2) == 0 and log(f'  {k}/{n}'))
        sample.cached(CACHE / f'map_{year}.npy', classify, refresh)
        log(f'{year}: map done')

    last = config.YEARS[-1]
    sample.cached(CACHE / f'dynamic_world_{last}.npy', lambda: sample.fetch_classes(
        gee.dynamic_world_image(last), config.BOUNDS, config.RES_DEG, config.TILES, config.WORKERS), refresh)
    sample.cached(CACHE / 'mask.npy', lambda: sample.fetch_classes(
        gee.mask_image(), config.BOUNDS, config.RES_DEG, config.TILES, config.WORKERS), refresh)
    log('Dynamic World and study mask done')


def load_cached():
    maps = {y: np.load(CACHE / f'map_{y}.npy') for y in config.YEARS}
    accs = {y: json.loads((CACHE / f'accuracy_{y}.json').read_text()) for y in config.YEARS}
    shares = {int(k): v for k, v in json.loads((CACHE / 'class_shares.json').read_text()).items()}
    dw = np.load(CACHE / f'dynamic_world_{config.YEARS[-1]}.npy')
    mask = np.load(CACHE / 'mask.npy') > 0
    return maps, accs, dw, mask, shares


def main():
    load_dotenv(ROOT / '.env')
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--project')
    p.add_argument('--refresh', action='store_true')
    p.add_argument('--offline', action='store_true')
    args = p.parse_args()

    if not args.offline:
        from lulc import gee
        try:
            gee.initialize(args.project or os.getenv('EE_PROJECT'), os.getenv('EE_SERVICE_ACCOUNT'),
                           os.getenv('EE_KEY_FILE'))
        except gee.EarthEngineSetupError as exc:
            sys.exit(str(exc))
        earth_engine_stages(args.refresh)
    elif not (CACHE / f'map_{config.YEARS[-1]}.npy').exists():
        sys.exit('No cached maps yet; run once without --offline.')

    maps, accs, dw, mask, shares = load_cached()
    analyse(maps, accs, dw, mask, shares)


def analyse(maps, accs, dw, mask, shares):
    from lulc import plots

    raw = {y: np.where(mask, m, 0) for y, m in maps.items()}
    clean = {y: acc.majority_filter(m) for y, m in raw.items()}
    area = acc.cell_area_km2(mask.shape)
    county_lbl, county_names = zones.rasterise(zones.load('nyanza_counties'), 'county')
    county_lbl = np.where(mask, county_lbl, -1)

    years = config.YEARS
    first, last = years[0], years[-1]
    totals = {y: acc.class_areas(clean[y], area) for y in years}
    by_county = {y: acc.class_areas(clean[y], area, county_lbl, len(county_names)) for y in years}
    trans = {f'{a}-{b}': acc.transition_matrix(clean[a], clean[b], area)
             for a, b in [(years[0], years[1]), (years[1], years[2]), (first, last)]}

    stats = {y: acc.accuracy_stats(accs[y]['matrix']) for y in years}
    for y in years:
        stats[y]['weighted'] = acc.weighted_overall(stats[y]['producers'], shares, CODES)
        stats[y]['merged'] = acc.accuracy_stats(acc.merge_classes(accs[y]['matrix'], 1, 2))['overall']
    dw_matrix = acc.error_matrix(dw[mask & (dw > 0) & (raw[last] > 0)].tolist(),
                                 raw[last][mask & (dw > 0) & (raw[last] > 0)].tolist(), CODES)
    dw_stats = acc.accuracy_stats(dw_matrix)

    write_tables(totals, by_county, county_names, trans, stats, accs, dw_matrix, dw_stats)

    plots.year_maps(clean, OUT / 'maps' / 'lulc_maps.png')
    for y in years:
        plots.single_map(clean[y], y, OUT / 'maps' / f'lulc_{y}.png')
    plots.change_map(clean[first], clean[last], first, last, OUT / 'maps' / f'change_{first}_{last}.png')
    plots.area_chart(totals, OUT / 'area_by_year.png')
    plots.transition_heatmap(trans[f'{first}-{last}'], first, last, OUT / f'transitions_{first}_{last}.png')
    plots.overview(clean, totals, trans[f'{first}-{last}'], stats, OUT / 'overview.png')
    from lulc import webmap
    webmap.build(clean, OUT / 'lulc_map.html')

    log(f'Outputs in {OUT}')
    print(f'\n{"Class":<20}' + ''.join(f'{y:>10}' for y in years) + f'{"change":>10}')
    for j, name in enumerate(NAMES):
        print(f'{name:<20}' + ''.join(f'{totals[y][j]:>10,.0f}' for y in years)
              + f'{totals[last][j] - totals[first][j]:>+10,.0f}')
    for y in years:
        s = stats[y]
        print(f'{y}: overall accuracy {s["overall"]:.3f} (balanced test), {s["weighted"]:.3f} area-weighted, '
              f'kappa {s["kappa"]:.3f}; {s["merged"]:.3f} with grassland and cropland merged')
    print(f'{last} agreement with Dynamic World: {dw_stats["overall"]:.3f}')


def write_tables(totals, by_county, county_names, trans, stats, accs, dw_matrix, dw_stats):
    OUT.mkdir(parents=True, exist_ok=True)
    years = config.YEARS
    with open(OUT / 'class_area_km2.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['class'] + [str(y) for y in years] + [f'change_{years[0]}_{years[-1]}_km2',
                                                          f'change_{years[0]}_{years[-1]}_pct'])
        for j, name in enumerate(NAMES):
            a0, a1 = totals[years[0]][j], totals[years[-1]][j]
            w.writerow([name] + [round(totals[y][j], 1) for y in years]
                       + [round(a1 - a0, 1), round(100 * (a1 - a0) / a0, 1) if a0 else ''])
    with open(OUT / 'county_class_area_km2.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['county', 'year'] + NAMES)
        for z, county in enumerate(county_names):
            for y in years:
                w.writerow([county, y] + [round(v, 1) for v in by_county[y][z]])
    for key, m in trans.items():
        with open(OUT / f'transition_{key.replace("-", "_")}_km2.csv', 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow([f'from \\ to'] + NAMES)
            for i, name in enumerate(NAMES):
                w.writerow([name] + [round(v, 1) for v in m[i]])

    def pack(s, m):
        return {'overall': round(s['overall'], 4), 'kappa': round(s['kappa'], 4),
                'producers': dict(zip(NAMES, np.round(s['producers'], 4).tolist())),
                'users': dict(zip(NAMES, np.round(s['users'], 4).tolist())),
                'f1': dict(zip(NAMES, np.round(s['f1'], 4).tolist())),
                'matrix_rows_reference_cols_mapped': np.asarray(m).tolist()}
    report = {str(y): {**pack(stats[y], accs[y]['matrix']), 'overall_area_weighted': round(stats[y]['weighted'], 4),
                       'overall_grass_crop_merged': round(stats[y]['merged'], 4),
                       'n_train': accs[y]['n_train'],
                       'n_test': accs[y]['n_test'], 'landsat_scenes': accs[y]['scenes'],
                       'importance': accs[y]['importance']} for y in years}
    report[f'dynamic_world_{years[-1]}'] = pack(dw_stats, dw_matrix)
    (OUT / 'accuracy.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
