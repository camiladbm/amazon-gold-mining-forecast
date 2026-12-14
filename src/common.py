"""
Shared settings: file paths, projection, feature lists and model definitions.
"""
import numpy as np
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CRS_M = "ESRI:102033"   # South America Albers equal-area, metres
CELL_M = 5000           # cell size

RAW = "data/raw"
EXT = f"{RAW}/ext"
DETECTIONS = f"{RAW}/amw.parquet"
HYDRORIVERS = f"{EXT}/HydroRIVERS_v10_sa_shp/HydroRIVERS_v10_sa.shp"
# Panel after each build step: grid + past mining -> + river distances -> + dynamics and river network
PANEL_V1 = "data/basin_panel_v1.parquet"
PANEL_V2 = "data/basin_panel_v2.parquet"
PANEL = "data/basin_panel.parquet"

# Feature groups
HISTORY = ["mining_present", "new_mining_t", "new_mining_within_10km_t", "mined_within_10km",
           "dist_nearest_mining_km"]
# Full feature sets drop mined_within_10km: it equals mined_0_5km + mined_5_10km (DYNAMICS).
# The past-mining-only model keeps it, since it has no ring features.
HISTORY_FULL = [c for c in HISTORY if c != "mined_within_10km"]
DYNAMICS = ["dist_recent_mining_km", "mined_0_5km", "mined_5_10km", "mined_10_20km",
            "new_within_10km_lag1", "growth_20km_2yr"]
RIVER_NET = ["river_net_dist_mining_km", "dist_downstream_of_mining_km", "dist_upstream_of_mining_km",
             "river_net_dist_recent_km", "cell_to_reach_km"]
RIVERS = ["dist_river_km", "dist_river_10cms_km", "dist_river_100cms_km"]

# Monotone constraints: risk can only fall with these distances and rise with nearby mining
NEG = {"dist_nearest_mining_km", "dist_recent_mining_km", "river_net_dist_mining_km",
       "dist_downstream_of_mining_km", "dist_upstream_of_mining_km", "river_net_dist_recent_km",
       "dist_river_10cms_km"}
POS = {"mining_present", "new_mining_t", "new_mining_within_10km_t", "mined_within_10km", "mined_0_5km",
       "mined_5_10km", "mined_10_20km", "new_within_10km_lag1", "near_mining_x_river"}


def parse_year(v):
    """Amazon Mining Watch onset ('2019', 'Q326', ...) -> calendar year."""
    s = str(v).strip().upper()
    if s.startswith("Q") and len(s) == 4:
        return 2000 + int(s[2:])
    return int(s[:4])


def add_interactions(p):
    """Closeness to mining x closeness to a river with flow >= 10 m3/s."""
    p["near_mining_x_river"] = (np.exp(-p.dist_nearest_mining_km / 10)
                                * np.exp(-p.dist_river_10cms_km / 5))
    return p


def prep(df, cols):
    """Log-transform distances and counts: sign(x) * log(1 + |x|)."""
    X = df[cols].astype(float).copy()
    for c in cols:
        if c.endswith("_km") or c.startswith(("mined", "new_", "growth")):
            X[c] = np.sign(X[c]) * np.log1p(np.abs(X[c]))
    return X


def logit():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=4000, C=0.5, class_weight="balanced"))


def mono_xgb(cols, y, depth=3):
    cons = tuple(-1 if c in NEG else (1 if c in POS else 0) for c in cols)
    return xgb.XGBClassifier(n_estimators=300, max_depth=depth, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, min_child_weight=10, reg_lambda=5,
                             scale_pos_weight=(y == 0).sum() / max(y.sum(), 1),
                             monotone_constraints=cons, random_state=0, n_jobs=4)
