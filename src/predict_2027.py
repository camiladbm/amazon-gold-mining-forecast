"""
Step 6. Forecast new mining in 2027 for every 5 km cell of the basin grid.

Model: XGBoost without monotone constraints and without class re-weighting (so the output reads as a
probability), trained on feature years t = 2019..2024 (labels = new mining first detected in
t+1 = 2020..2025). Features (8): new mining in the cell and within 10 km, distance to the nearest
and to the most recent mining, mining within 0-5 and 5-10 km, distance to a river with flow
>= 10 m3/s, and a mining x river interaction. Features are recomputed here from the detections so
that they can be built for t = 2026, which is not in the panel.

Forecast: features at t = 2026, built from all detections up to the latest released quarter
(Q3 2026 at the time of writing; 2025-2026 detections are provisional).

Back-test: the same recipe trained on t <= 2023 and tested on t = 2024 (new mining in 2025), against
the distance rule, plus predicted vs observed number of cells with new mining.

Run from the repository root (after steps 2-4):  python src/predict_2027.py   (~1 min)
Outputs: results/predictions_2027.parquet (all cells), results/predictions_2027_top.csv (top 5,000),
results/predictions_2027_check.csv (back-test), results/predictions_2027_by_country.csv
"""
import geopandas as gpd
import numpy as np
import pandas as pd
import xgboost as xgb
from pyproj import Transformer
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score

import common as C
from common import CELL_M, CRS_M, DETECTIONS, RIVERS, parse_year

FEATS = ["new_mining_t", "new_mining_within_10km_t", "dist_nearest_mining_km", "dist_recent_mining_km",
         "mined_0_5km", "mined_5_10km", "dist_river_10cms_km", "near_mining_x_river"]
TRAIN_T = range(2019, 2025)
FORECAST_T = 2026


def detections():
    det = gpd.read_parquet(DETECTIONS)
    det["year"] = det["onset"].map(parse_year)
    det = det[(det.status == "confirmed") | (det.year >= 2025)].to_crs(CRS_M)
    p = det.geometry.representative_point()
    latest = sorted(det.onset.astype(str).unique(), key=lambda s: (parse_year(s), s))[-1]
    return np.column_stack([p.x, p.y]), det.year.values.astype(int), latest


def features(cells, cxy, dxy, dyr, years):
    tree_c = cKDTree(cxy)
    dd, idx = tree_c.query(dxy, k=1, distance_upper_bound=CELL_M * 0.75)
    ok = np.isfinite(dd)
    n = len(cells)
    rows = []
    for t in years:
        upto, now, lag, prev2 = dyr <= t, dyr == t, dyr == t - 1, dyr <= t - 2
        ta, tn = cKDTree(dxy[upto]), cKDTree(dxy[now])
        f = cells.copy()
        f["year"] = t
        cum = np.bincount(idx[ok & upto], minlength=n)
        f["mining_present"] = (cum > 0).astype(int)
        f["frontier"] = 1 - f.mining_present
        f["new_mining_t"] = np.bincount(idx[ok & now], minlength=n)
        f["new_mining_within_10km_t"] = tn.query_ball_point(cxy, 10_000, return_length=True)
        f["dist_nearest_mining_km"] = ta.query(cxy)[0] / 1000
        f["dist_recent_mining_km"] = tn.query(cxy)[0] / 1000
        r5, r10, r20 = (ta.query_ball_point(cxy, r, return_length=True) for r in (5000, 10_000, 20_000))
        f["mined_0_5km"], f["mined_5_10km"], f["mined_10_20km"] = r5, r10 - r5, r20 - r10
        f["mined_within_10km"] = r10
        f["new_within_10km_lag1"] = cKDTree(dxy[lag]).query_ball_point(cxy, 10_000, return_length=True)
        f["growth_20km_2yr"] = r20 - cKDTree(dxy[prev2]).query_ball_point(cxy, 20_000, return_length=True)
        f["near_mining_x_river"] = (np.exp(-f.dist_nearest_mining_km / 10)
                                    * np.exp(-f.dist_river_10cms_km / 5))
        nxt = dyr == t + 1
        f["new_mining_next_year"] = np.bincount(idx[ok & nxt], minlength=n)
        f["label"] = (f.new_mining_next_year > 0).astype(int)
        rows.append(f)
    return pd.concat(rows, ignore_index=True)


def model():
    return xgb.XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, min_child_weight=10, reg_lambda=5,
                             random_state=0, n_jobs=8)


def main():
    p = pd.read_parquet(C.PANEL, columns=["cell_id", "country", "lon", "lat", "year"] + RIVERS)
    cells = p[p.year == 2024].drop(columns="year").sort_values("cell_id").reset_index(drop=True)
    tf = Transformer.from_crs("EPSG:4326", CRS_M, always_xy=True)
    cxy = np.column_stack(tf.transform(cells.lon.values, cells.lat.values))
    dxy, dyr, latest = detections()
    print(f"cells {len(cells):,}; detections {len(dxy):,}; latest period {latest}", flush=True)

    P = features(cells, cxy, dxy, dyr, list(TRAIN_T) + [FORECAST_T])
    X = lambda d: C.prep(d, FEATS)

    # Check: train t <= 2023, test t = 2024 (new mining in 2025)
    tr, te = P[P.year.between(2019, 2023)], P[P.year == 2024]
    m = model().fit(X(tr), tr.label)
    s = m.predict_proba(X(te))[:, 1]
    fr = te.frontier.values == 1
    k = int(0.01 * len(te))
    top = np.argsort(-s)[:k]
    dist_top = np.argsort(te.dist_nearest_mining_km.values, kind="stable")[:k]
    check = pd.DataFrame([{
        "test year": "t=2024 (new mining in 2025)",
        "PR-AUC model": average_precision_score(te.label, s),
        "PR-AUC distance": average_precision_score(te.label, -te.dist_nearest_mining_km),
        "PR-AUC model, never-mined": average_precision_score(te.label[fr], s[fr]),
        "PR-AUC distance, never-mined": average_precision_score(te.label[fr], -te.dist_nearest_mining_km[fr]),
        "recall top 1% model": te.label.values[top].sum() / te.label.sum(),
        "recall top 1% distance": te.label.values[dist_top].sum() / te.label.sum(),
        "predicted cells with new mining": s.sum(),
        "observed cells with new mining": int(te.label.sum()),
    }])
    print(check.round(3).T.to_string(header=False), flush=True)

    # Forecast: train on all labelled years, score t = 2026
    tr = P[P.year.isin(TRAIN_T)]
    m = model().fit(X(tr), tr.label)
    fc = P[P.year == FORECAST_T].copy()
    fc["p_new_mining_2027"] = m.predict_proba(X(fc))[:, 1]
    fc["rank"] = fc.p_new_mining_2027.rank(ascending=False, method="first").astype(int)
    fc["data_through"] = latest
    keep = ["cell_id", "country", "lon", "lat", "p_new_mining_2027", "rank", "mining_present",
            "dist_nearest_mining_km", "mined_0_5km", "new_mining_t", "data_through"]
    fc[keep].to_parquet("results/predictions_2027.parquet", index=False)
    fc.sort_values("rank")[keep].head(5000).round(4).to_csv("results/predictions_2027_top.csv", index=False)
    check.to_csv("results/predictions_2027_check.csv", index=False)
    by = fc.groupby("country").agg(cells=("cell_id", "size"), expected=("p_new_mining_2027", "sum"),
                                   expected_never_mined=("p_new_mining_2027",
                                                         lambda s: s[fc.loc[s.index, "frontier"] == 1].sum()))
    t24 = P[P.year == 2024]
    by["observed_2025"] = t24.groupby("country").label.sum()
    by["observed_2025_never_mined"] = t24[t24.frontier == 1].groupby("country").label.sum()
    by = by.fillna(0).sort_values("expected", ascending=False)
    by.round(1).to_csv("results/predictions_2027_by_country.csv")
    print(by.round(1).to_string())
    print(f"expected cells with new mining in 2027: {fc.p_new_mining_2027.sum():.0f}")


if __name__ == "__main__":
    main()
