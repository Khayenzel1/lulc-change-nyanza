# Land use / land cover change in Nyanza, Kenya (2000 – 2010 – 2024)

A Google Earth Engine pipeline that classifies 30 m Landsat imagery of Kenya's six Nyanza
counties (Kisumu, Siaya, Homa Bay, Migori, Kisii, Nyamira) into six land cover classes for
2000, 2010 and 2024. It then measures what changed, where, and how much to trust it.

![Overview](outputs/overview.png)

## Method

**1. Composites.**
- **Imagery.** All Landsat Collection 2 surface reflectance scenes under 70% cloud, from a three-year window around each year:
  - 2000: 71 scenes (Landsat 7)
  - 2010: 196 scenes (Landsat 5 and 7)
  - 2024: 523 scenes (Landsat 8 and 9)
- **Cleaning and harmonisation.** Clouds, shadows and saturated pixels are masked with QA bits. Landsat 5/7 reflectance is harmonised to Landsat 8 OLI with the Roy et al. (2016) coefficients.
- **Compositing.** Pixels are combined with a median; gaps are filled from a seven-year window.
- **Features.** Six bands, median NDVI, 10th and 90th percentile NDVI (seasonality), MNDWI, NDBI, SRTM elevation and slope.

**2. Training labels without field data: sample migration.**
- There are no ground-truth samples for 2000 or 2010, so labels come from ESA WorldCover 2021, remapped to six classes.
- 1,000 stratified random points are drawn per class. For each target year, every point's spectra are compared with a 2020–2022 reference composite.
- In each class, the 60% of points with the smallest spectral change are kept, on the logic that unchanged spectra mean unchanged land cover. This is the "automatic sample migration" approach used in long-term land cover mapping.

**3. Random Forest per year (200 trees).**
- **Split.** Points are split 70/30 into training and testing, stratified by class.
- **Area-based allocation.** Training samples per class are scaled by the square root of the class's area share. With equal samples per class, built-up came out about ten times too large (11% of the land, against 1.1% in WorldCover), because the classifier assumed every class was equally common. The square-root allocation reproduces WorldCover's class shares.

**4. Accuracy.**
- Error matrices on the held-out 30%: overall accuracy, kappa, producer's and user's accuracy.
- Also reported: area-weighted overall accuracy, accuracy with grassland and cropland merged, and agreement with Google Dynamic World 2024.

**5. Change.**
- A 3×3 majority filter removes single-pixel speckle.
- Outputs: class areas per year and county, from-to transition matrices for 2000→2010, 2010→2024 and 2000→2024, and a change map.
- Lake Victoria's permanent open water (≥ 90% occurrence in JRC Global Surface Water) is excluded from every statistic, so water hyacinth on the lake does not appear as land cover change.

## Results

Area by class (km², land within the six counties):

| Class | 2000 | 2010 | 2024 | Change 2000–2024 |
|---|---|---|---|---|
| Tree cover | 2,863 | 2,652 | 3,202 | +339 (+12%) |
| Grassland & shrub | 8,159 | 7,723 | 7,491 | −669 (−8%) |
| Cropland | 1,225 | 1,827 | 1,407 | +182 (+15%) |
| Built-up | 45 | 160 | 177 | +132 |
| Water | 222 | 207 | 251 | +29 |
| Wetland | 251 | 195 | 239 | −12 |

- **Towns grew.** Built-up land grew most around **Kisumu** (8 → 51 km²) and **Homa Bay** (4 → 51 km²), with Kisii, Migori and the Siaya towns behind. Kisumu's growth runs north-east towards Mamboleo and the airport.
  - The 2000 map finds only 15% of the built-up test points (its user's accuracy is 87%, so what it maps is right, but it misses a lot).
  - The 2000 built-up figure is therefore an underestimate, and the real increase is smaller than the 45 → 177 km² ratio suggests.
- **Trees moved.** Tree cover rose in the lowland counties (Homa Bay +202, Kisumu +159, Siaya +158 km²), consistent with woodlots, hedgerow trees and bush thickening.
  - It fell in the Kisii and Nyamira highlands (−67 and −75 km²) and in Migori.
- **Cropland expanded in Migori** (733 → 920 km²), mostly onto grassland and shrub.
- **Wetlands churned.** Wetlands turned over at the edges (107 km² of the 2000 wetland changed class), but net area barely moved. The Yala swamp and Kano plains wetlands persist.

Full tables are in `outputs/`:
- `class_area_km2.csv`
- `county_class_area_km2.csv`
- `transition_*_km2.csv`
- `accuracy.json`

The interactive map, with a layer per year and a change layer, is `outputs/lulc_map.html`.

| 2000 | 2010 | 2024 |
|---|---|---|
| ![](outputs/maps/lulc_2000.png) | ![](outputs/maps/lulc_2010.png) | ![](outputs/maps/lulc_2024.png) |

![Change 2000–2024](outputs/maps/change_2000_2024.png)

## Accuracy

Held-out test points (30% of the migrated samples, ~180 per class):

| Year | Overall (6 classes) | Kappa | Area-weighted | Grassland + cropland merged |
|---|---|---|---|---|
| 2000 | 61% | 0.53 | 65% | 71% |
| 2010 | 68% | 0.61 | 66% | 78% |
| 2024 | 73% | 0.67 | 70% | 82% |

- **Water and wetland are near-certain** in every year (producer's and user's accuracy 80–99%). Mapped built-up is reliable: user's accuracy is 87–93%.
- **Grassland and cropland are the weak pair.** Their spectra overlap in Nyanza's smallholder mosaic of small plots, fallow and grazing. Cropland producer's accuracy is 31–50%. Treat the grass/crop split, and change between them, as indicative only.
- **Older years are less accurate**, because they have fewer and noisier scenes (Landsat 7 only in 2000).
- **Dynamic World disagrees.** It agrees with the 2024 map on only 36% of pixels. That reflects different class definitions more than map error:
  - Dynamic World labels much of the dense Kisii–Nyamira homestead landscape as built-up (29% of the area) and much of the WorldCover "grassland" as crops or trees.
  - The training labels follow WorldCover, so this map inherits WorldCover's definitions.

## Limitations

- **Labels inherit WorldCover's view of the landscape.** WorldCover under-maps smallholder cropland in East Africa (much of it is labelled grassland), so cropland here is conservative.
- **Migration assumes unchanged spectra mean unchanged class.** Seasonal or management differences can still carry wrong labels into older years.
- **The test points come from the same migrated labels** as the training points, not from independent field or high-resolution reference data. A proper area estimate would use a probability sample of map-stratified reference points interpreted on high-resolution imagery (Olofsson et al., 2014).
- **2000 uses Landsat 7 only**, which is the noisiest year. The 2010 cropland peak is likely partly classification noise.
- **The output grid is ~55 m** (sampled from the 30 m classification) to keep Earth Engine requests within the free-tier limits.

## Run it

```bash
python -m venv venv
venv\Scripts\activate          # Windows; source venv/bin/activate elsewhere
pip install -r requirements.txt
earthengine authenticate       # once
copy .env.example .env         # set EE_PROJECT to your Google Cloud project
python run.py                  # Earth Engine stages are cached in outputs/cache
python run.py --offline        # rebuild tables and figures from the cache
python -m unittest -v          # offline tests
```

A full run takes about an hour on the free non-commercial tier. Every stage, and every map
tile, is cached, so an interrupted run resumes where it stopped. Tiles that exceed Earth
Engine's memory limit are split automatically.

Settings are in [`lulc/config.py`](lulc/config.py): years, compositing windows, classes and
their WorldCover and Dynamic World mappings, sample counts, the stability threshold, training
allocation and Random Forest size.

## Project layout

```
lulc/config.py     study area, years, classes, sampling and classifier settings
lulc/gee.py        Earth Engine: Landsat harmonisation, composites, labels, Random Forest
lulc/accuracy.py   sample migration, allocation, error matrices, areas, transitions
lulc/sample.py     tiled computePixels download with per-tile cache
lulc/zones.py      county rasterisation
lulc/plots.py      maps and charts;  lulc/webmap.py  interactive map
run.py             end-to-end CLI
```

## Data credits

- Landsat Collection 2 Level-2 (USGS)
- ESA WorldCover 2021 v200 (Zanaga et al., 2022)
- Dynamic World (Brown et al., 2022)
- JRC Global Surface Water (Pekel et al., 2016)
- SRTM (NASA)
- geoBoundaries (Runfola et al., 2020)
- Harmonisation coefficients: Roy et al. (2016), *Remote Sensing of Environment* 185
