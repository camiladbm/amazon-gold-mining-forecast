# Forecasting New Gold Mining Across the Amazon

Can free public data predict **where new gold mining will appear next year** anywhere in the Amazon?

This repository divides the area mapped by [Amazon Mining Watch](https://amazonminingwatch.org) into a 5 km grid:
9 countries, 329,480 cells, 2019–2024, 1,976,880 cell-years. It tests simple rules and machine-learning models
on years the models have not seen, and publishes a forecast of where new mining is likely in 2027.

**Forecast page:** [`results/predictions_2027.html`](results/predictions_2027.html). It is a self-contained page
with a map, so download it and open it in a browser.

## Main findings

1. **New mining appears close to existing mining.** 76% of new mining in never-mined cells (1,387 of 1,824)
   lies within 10 km of existing mining. The median distance is 4.5 km. Bolivia is the exception: only 36% is
   within 10 km, and the median distance is 26 km.
2. **The 10 km ring narrows the search well in most countries, but not all.** Basin-wide, the ring covers
   3.9% of never-mined land. In French Guiana it covers 25% and in Guyana 18%, so there it is a weak filter.
3. **Inside the ring, a model beats simple rules in every country with enough data.** Basin-wide PR-AUC is
   0.771 for XGBoost, against 0.722 for last year's expansion and 0.634 for distance. The gain over last
   year's expansion is +0.048 (95% CI +0.045 to +0.052). In each country it is between +0.02 and +0.08.
4. **In never-mined cells, models beat distance, but skill is low.** Basin-wide PR-AUC is 0.102 for a
   logistic model on past mining, against 0.072 for distance. The model is ahead in every bootstrap draw. The
   gain is clear in Brazil and Venezuela but not significant in the smaller countries. A PR-AUC around 0.1
   means that most of the cells ranked highest still get no new mining.
5. **The 2027 forecast expects about 3,400 cells with new mining, about 400 of them never mined before.** In a
   back-test on 2025, the top 1% of cells ranked by the forecast model held 69% of new mining, against 59% for
   ranking by distance to existing mining.

## Results

All results come from a rolling evaluation on future years: feature years 2020–2024, so new mining in
2021–2025. Intervals come from a bootstrap over cells with 100 draws. "France" in the result files is
French Guiana. Colombia (15 positives) is left out of the country tables as too small.

### 10 km ring statistics (never-mined cells)

| | Basin | Brazil | Venezuela | Guyana | Peru | Ecuador | Suriname | Bolivia | Fr. Guiana |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Never-mined positives | 1,824 | 1,096 | 169 | 180 | 121 | 84 | 73 | 50 | 44 |
| Share within 10 km | **76%** | 74% | 69% | 87% | 90% | 76% | 93% | 36% | 93% |
| Median distance (km) | 4.5 | 4.5 | 5.2 | 3.9 | 4.4 | 5.6 | 3.9 | 25.8 | 3.7 |
| Ring share of never-mined land | 3.9% | 3.8% | 8.9% | 18% | 1.5% | 3.7% | 7.5% | 1.4% | 25% |

### All cells (PR-AUC, models trained on the whole basin)

| | Distance | Logistic, past mining | Logistic, all features | XGBoost, all features (95% CI) | Positives |
| --- | --- | --- | --- | --- | --- |
| Basin | 0.619 | 0.736 | 0.739 | **0.747** (0.740–0.756) | 16,380 |
| Brazil | 0.573 | 0.693 | 0.696 | **0.701** (0.686–0.714) | 8,141 |
| Guyana | 0.667 | 0.753 | 0.762 | **0.767** (0.744–0.784) | 2,902 |
| Suriname | 0.785 | 0.861 | 0.861 | **0.872** (0.854–0.891) | 1,693 |
| Venezuela | 0.567 | 0.687 | 0.684 | **0.702** (0.674–0.742) | 1,330 |
| Peru | 0.817 | 0.890 | 0.891 | **0.898** (0.876–0.917) | 1,208 |
| French Guiana | 0.436 | 0.592 | 0.607 | **0.613** (0.560–0.662) | 580 |
| Ecuador | 0.640 | **0.676** | 0.674 | 0.668 (0.589–0.746) | 265 |
| Bolivia | 0.486 | 0.613 | 0.611 | **0.619** (0.555–0.706) | 245 |

XGBoost beats distance in every bootstrap draw basin-wide, and in each country except Ecuador (94% of draws).
Most of the skill comes from the five past-mining features: XGBoost with all features adds 0.01–0.02 over a
logistic model on past mining alone.

### Inside the 10 km ring (PR-AUC)

| | Distance | Last year's expansion + distance | XGBoost, ring-trained | Gain vs last year's expansion (95% CI) |
| --- | --- | --- | --- | --- |
| Basin | 0.634 | 0.722 | **0.771** | +0.048 (+0.045 to +0.052) |
| Brazil | 0.591 | 0.687 | **0.731** | +0.044 (+0.038 to +0.050) |
| Guyana | 0.671 | 0.730 | **0.777** | +0.047 (+0.037 to +0.055) |
| Venezuela | 0.587 | 0.651 | **0.734** | +0.083 (+0.070 to +0.093) |
| Suriname | 0.786 | 0.852 | **0.875** | +0.023 (+0.017 to +0.031) |
| Peru | 0.824 | 0.879 | **0.907** | +0.028 (+0.021 to +0.035) |
| French Guiana | 0.438 | 0.583 | **0.622** | +0.038 (+0.018 to +0.062) |
| Ecuador | 0.685 | 0.652 | **0.732** | +0.080 (+0.057 to +0.115) |
| Bolivia | 0.555 | 0.650 | **0.721** | +0.071 (+0.043 to +0.104) |

### Never-mined cells (PR-AUC, model trained on the whole basin)

| | Distance | Logistic, past mining | P(beats distance) | Positives |
| --- | --- | --- | --- | --- |
| Basin | 0.072 | **0.102** | 1.00 | 1,824 |
| Brazil | 0.079 | **0.103** | 0.99 | 1,096 |
| Venezuela | 0.060 | **0.111** | 0.98 | 169 |
| Guyana | 0.095 | 0.121 | 0.91 | 180 |
| Peru | 0.168 | 0.170 | 0.55 | 121 |
| Ecuador | 0.196 | 0.233 | 0.90 | 84 |
| Suriname | 0.117 | 0.159 | 0.94 | 73 |
| Bolivia | 0.016 | 0.023 | 0.87 | 50 |
| French Guiana | 0.069 | 0.117 | 0.96 | 44 |

XGBoost with all features reaches 0.106 on never-mined cells basin-wide.

Full tables: [`results/ring_stats.csv`](results/ring_stats.csv), [`results/rolling_results.csv`](results/rolling_results.csv)
(including models trained on one country only), [`results/ring_results.csv`](results/ring_results.csv).

## Methodology

### Data

- **Mining detections:** [Amazon Mining Watch](https://amazonminingwatch.org) (Earth Genome, Pulitzer Center,
  CC BY 4.0). A satellite model flags tiles of about 480 m × 480 m (0.23 km²) as mining, each with an onset
  year or quarter. Onset 2018 means "already mined by 2018", the starting stock. Confirmed detections are used
  for all years, and provisional detections for 2025, because confirmation lags.
- **Study area:** the area Amazon Mining Watch maps (its coverage boundary), in 9 countries.
- **Countries:** each cell takes the country of its center, from Natural Earth borders.
- **Rivers:** HydroRIVERS v1.0, South America.

### Grid, unit and label

- **Grid:** 5 km × 5 km cells in an equal-area projection (ESRI:102033). Its origin is aligned with the grid
  of a companion Peru-only study, so Peruvian cells are identical in both.
- **Placement:** each detection is reduced to one point inside its tile and counted in the nearest cell center
  (within 3.75 km).
- **One row is one cell in feature year t** (2019–2024). Features use only detections with onset up to t, so
  no information from the future leaks into the features.
- **The label is 1 if at least one detection has onset in year t + 1**, and 0 otherwise. New mining in an
  already-mined cell counts. About 1% of cell-years are positive.
- **"Never-mined" cells** have no detection up to t.

### Features (27)

Only features available across the whole basin are used. Distances and counts are log-transformed,
sign(x) · log(1 + |x|), for the logistic models.

| Group | Features |
| --- | --- |
| Past mining (5) | Any mining in the cell up to t; detections in the cell with onset in t; detections within 10 km with onset in t; detections within 10 km up to t (past-mining-only model); distance to the nearest detection |
| Mining dynamics (6) | Distance to the nearest detection with onset in t; detections up to t within 0–5, 5–10 and 10–20 km; detections within 10 km with onset in t − 1; change in detections within 20 km from t − 2 to t |
| River network (5) | Distance along rivers to the nearest reach with mining, and to one with mining that started in t; along-flow distance downstream and upstream of mining; distance from the cell to its river reach. The network uses HydroRIVERS reaches with mean flow ≥ 1 m³/s, and only detections within 5 km of a river |
| River distances (3) | Straight-line distance to any river, to a river with mean flow ≥ 10 m³/s, and to one with ≥ 100 m³/s |
| Interaction (1) | exp(−distance to mining / 10) × exp(−distance to a 10 m³/s river / 5) |

The full feature sets leave out "detections within 10 km up to t", because it equals the 0–5 km plus 5–10 km
counts. The past-mining-only model keeps it, since it has no ring features.

### Models and baselines

- **Distance:** cells ranked by distance to the nearest existing mining.
- **Last year's expansion + distance ("persistence"):** cells ranked by new detections in the cell in year t,
  then new detections within 10 km, then distance. Used inside the ring.
- **Logistic regression:** median imputation, standardized features, L2 penalty (C = 0.5), balanced class
  weights. One version uses the five past-mining features only; one uses all features.
- **XGBoost:** 300 trees, depth 3, learning rate 0.05, row and column subsampling 0.8, minimum child weight 10,
  L2 penalty 5, positives re-weighted to balance the classes. **Monotone constraints:** risk can only fall with
  distance to mining and only rise with nearby mining.
- **Pooled and country-only:** "pooled" models are trained on all countries, "country-only" models on one
  country. Both are in `results/rolling_results.csv`; the tables above show pooled models.
- Hyperparameters were set by hand, not tuned.

### Evaluation

- **Rolling origin:** for each feature year t = 2020–2024, models are trained on all years before t and
  tested on t. This mimics making a forecast each year with only the data available then.
- **Metric:** PR-AUC (average precision), computed per test year and averaged. Positives are rare, so PR-AUC
  shows how well the top of the ranking is filled with real new mining. ROC-AUC is reported for reference.
- **Subsets:** all cells, never-mined cells, and cells inside the 10 km ring around existing mining. Inside the
  ring, models are trained only on ring cells.
- **Uncertainty:** a bootstrap over cells, with all years of a cell kept together, 100 draws. Gains between two
  rankings are paired: both are scored on the same resampled cells. "P(beats distance)" is the share of draws
  in which a model's PR-AUC is above that of distance.

## The 2027 forecast

The forecast gives, for every 5 km cell, the probability that new mining is first detected there in 2027.
It is made by `src/predict_2027.py` and shown on `results/predictions_2027.html`.

### Data

The same detections and grid as above, with two differences. Detections run through Q3 2026, and the
provisional detections of both 2025 and 2026 are used.

### Features (8)

All distances and radii are in kilometres. All counts are counts of detection tiles.

| Group | Feature | Definition |
| --- | --- | --- |
| Past mining | `new_mining_t` | Detections in the cell with onset in t |
| | `new_mining_within_10km_t` | Detections within 10 km with onset in t |
| | `dist_nearest_mining_km` | Distance to the nearest detection up to t |
| | `dist_recent_mining_km` | Distance to the nearest detection with onset in t |
| | `mined_0_5km`, `mined_5_10km` | Detections up to t within 0–5 and 5–10 km |
| Rivers | `dist_river_10cms_km` | Distance to a river with mean flow ≥ 10 m³/s (HydroRIVERS) |
| Interaction | `near_mining_x_river` | exp(−distance to mining / 10) × exp(−distance to a 10 m³/s river / 5) |

The features are recomputed from the detections for every year, including t = 2026. The river-network
features were left out, because they would need the network to be rebuilt for 2026. Six more candidates
(any mining in the cell, mining within 10–20 km, the t − 1 and 20 km growth counts, and the other two river
distances) were left out because they repeat what these eight carry. Removing them left PR-AUC unchanged in
the rolling evaluation. That feature test is not part of this repository.

### Model

- **XGBoost:** the same settings as above, but **without class re-weighting**, so the output can be read as a
  probability. Summing the probabilities gives the expected number of cells with new mining.
- **No monotone constraints:** each feature may act in either direction. In the rolling evaluation this was
  slightly better than the constrained model (PR-AUC 0.750 against 0.747 on all cells, 0.113 against 0.106 on
  never-mined cells). That comparison is not part of this repository.
- **Training:** feature years 2019–2024 (new mining in 2020–2025), 1,976,880 cell-years, all countries pooled.
- **Forecast:** features at t = 2026, from all detections up to Q3 2026, scored with the trained model.

### Back-test

The same recipe was trained on feature years 2019–2023 and tested on 2024 (new mining in 2025), with no 2025
data used in training ([`results/predictions_2027_check.csv`](results/predictions_2027_check.csv)):

| | Model | Distance to nearest mining |
| --- | --- | --- |
| PR-AUC, all cells | **0.678** | 0.496 |
| PR-AUC, never-mined cells | **0.079** | 0.043 |
| New mining caught in the top 1% of cells (3,294 cells) | **69%** | 59% |

The model expected 3,120 cells with new mining, against 2,866 observed, so totals ran about 9% high. Most of
the excess (184 of 254 cells) is in Brazil, where detections fell sharply in 2024–2025.

### Forecast outputs

| File | Contents |
| --- | --- |
| `results/predictions_2027.parquet` | Every cell: id, country, coordinates, probability, rank, and key features |
| `results/predictions_2027_top.csv` | The 5,000 highest-ranked cells |
| `results/predictions_2027_by_country.csv` | Expected cells with new mining in 2027 by country, with 2025 observed counts for scale |
| `results/predictions_2027_check.csv` | The back-test above |
| `results/predictions_2027.html` | The forecast page |

### Forecast caveats

- **2025 and 2026 detections are provisional.** Some will be removed when the annual data confirms or rejects
  them.
- **The 2026 features cover only Q1–Q3.** These quarters already hold 14,425 detections, more than all of 2025
  (13,176), so recent mining is not undercounted. A Q4 2026 surge would be missed.
- **Never-mined cells are hard to forecast.** A PR-AUC of 0.08 means most of the never-mined cells ranked
  highest will still get no new mining.

## How to reproduce

Requires Python 3.11+ (results verified with Python 3.13) and about 1 GB of disk space. `requirements.txt`
pins exact package versions; XGBoost results can shift in the third decimal with other versions. Run every
command from the repository root.

```bash
pip install -r requirements.txt

python src/download_data.py          # 1. public data into data/raw/ (~0.5 GB)
python src/build_grid_dataset.py     # 2. grid, labels, past-mining features (~1 min)
python src/add_river_features.py     # 3. river distances
python src/add_dynamic_features.py   # 4. river-network and mining-dynamics features (~1 min)
python src/evaluate.py --n-boot 100  # 5. ring statistics, rolling and ring evaluation (~10 min)
python src/predict_2027.py           # 6. 2027 forecast and back-test (~1 min)
python src/make_predictions_page.py  # 7. results/predictions_2027.html
```

**Data version.** Amazon Mining Watch publishes new detections every quarter at the same address, so a new
download will include later quarters and some re-classified detections, and results will differ slightly.
The results here use the release downloaded on 1 December 2026, with detections through Q3 2026.

## Repository structure

```
src/
  common.py                  paths, feature lists, model definitions
  download_data.py           step 1: data downloads
  build_grid_dataset.py      step 2: grid, labels, past-mining features
  add_river_features.py      step 3: river distances
  add_dynamic_features.py    step 4: river-network and mining-dynamics features
  evaluate.py                step 5: ring statistics, rolling and ring evaluation
  predict_2027.py            step 6: 2027 forecast and back-test
  make_predictions_page.py   step 7: forecast page
  predictions_page_template.html
results/                     result tables, forecast and forecast page
data/                        created by the scripts; not tracked in git
```

## Data sources

| Source | Use | License / terms |
| --- | --- | --- |
| [Amazon Mining Watch](https://source.coop/earthgenome/amazon-mining-watch) (Earth Genome, Pulitzer Center) | Mining detections (labels and features) | CC BY 4.0 |
| [mining-detector boundaries](https://github.com/earthrise-media/mining-detector) | Study-area coverage | See repository |
| [Natural Earth](https://www.naturalearthdata.com) 1:10m countries v5.1.2 | Country of each cell | Public domain |
| [HydroRIVERS](https://www.hydrosheds.org/products/hydrorivers) v1.0 | Rivers and river network | Free for scientific, educational and commercial use, with attribution |
| [Peru district boundaries](https://github.com/juaneladio/peru-geojson) (INEI) | Only to align the grid origin with the Peru study | See repository |

## Limitations

- **The labels come from a satellite model,** so they include legal mining and some false positives. A cell
  with new mining is a cell where the detector flagged a new tile, not proof of illegal mining.
- **Colombia** has only 53 detections in all years, which suggests a gap in detector coverage. It is too small
  to evaluate.
- **Brazil's detections drop sharply in 2024** (4,595, against 8,000–11,000 in earlier years). This may be
  real, for example after enforcement on Yanomami lands from 2023, or may come from a change in the detector.
- **There is no basin-wide gold geology, protected-area or socio-economic layer** in the model. Only past
  mining and rivers are used.
- **The bootstrap uses 100 draws.**
- **2025 labels are provisional** (quarterly detections not yet confirmed).

## License

The code is released under the [MIT License](LICENSE). The Amazon Mining Watch data, and the results derived
from it, remain under its own CC BY 4.0 terms; credit Earth Genome and the Pulitzer Center when you reuse them.
