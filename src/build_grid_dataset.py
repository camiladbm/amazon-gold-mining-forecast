"""
Step 2. Build the 5 km grid-cell x year panel for the whole Amazon Mining Watch area.

One row = one 5 km x 5 km cell in feature year t (2019-2024). Features use detections with onset
<= t; the label says whether new mining was first detected in the cell in year t+1. Each cell
carries the country of its center (Natural Earth borders).

The grid origin is aligned with the companion Peru study's grid (shifted by whole cells), so
cells in Peru have the same centers in both studies.

Run from the repository root:  python src/build_grid_dataset.py
Output: data/basin_panel_v1.parquet
"""
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy.spatial import cKDTree

from common import CELL_M, CRS_M, DETECTIONS, PANEL_V1, RAW, parse_year

FIRST_T, LAST_T = 2019, 2024
PROVISIONAL_YEAR = 2025   # 2025 detections are still provisional; used as labels for t = 2024
BLOCK_KM = 50


def main():
    # Detections (all countries, so distances near borders see mining across them)
    det = gpd.read_parquet(DETECTIONS)
    det["year"] = det["onset"].map(parse_year)
    det = det[(det.status == "confirmed") | (det.year == PROVISIONAL_YEAR)].to_crs(CRS_M)
    pts = det.geometry.representative_point()
    dxy, dyr = np.column_stack([pts.x, pts.y]), det.year.values.astype(int)

    # Study area: the whole Amazon Mining Watch coverage
    area = gpd.read_file(f"{RAW}/Amazon_ACA.geojson").to_crs(CRS_M).union_all()

    # Grid of cell centers, origin aligned with the Peru study grid
    x0, y0, x1, y1 = area.bounds
    peru = gpd.read_file(f"{RAW}/peru_districts.geojson").to_crs(CRS_M)
    px0, py0 = peru.union_all().intersection(area).bounds[:2]
    x0 = px0 - np.ceil((px0 - x0) / CELL_M) * CELL_M
    y0 = py0 - np.ceil((py0 - y0) / CELL_M) * CELL_M
    xs = np.arange(x0, x1, CELL_M) + CELL_M / 2
    ys = np.arange(y0, y1, CELL_M) + CELL_M / 2
    X, Y = np.meshgrid(xs, ys)
    shapely.prepare(area)
    keep = shapely.contains_xy(area, X.ravel(), Y.ravel())
    cen = gpd.GeoDataFrame(geometry=gpd.points_from_xy(X.ravel()[keep], Y.ravel()[keep]), crs=CRS_M)
    ctry = gpd.read_file(f"{RAW}/ne_10m_admin_0_countries.geojson")[["NAME", "geometry"]]
    ctry = ctry.rename(columns={"NAME": "country"})
    cen = gpd.sjoin(cen, ctry.to_crs(CRS_M), predicate="within", how="left").drop(columns="index_right")
    cen["country"] = cen.country.fillna("none")  # a few coastal/border cells fall between polygons
    cen = cen.drop_duplicates(subset="geometry").reset_index(drop=True)
    cen["cell_id"] = np.arange(len(cen))
    cxy = np.column_stack([cen.geometry.x, cen.geometry.y])
    ll = cen.to_crs("EPSG:4326")
    cen["lon"], cen["lat"] = ll.geometry.x.round(4), ll.geometry.y.round(4)
    b = BLOCK_KM * 1000
    cen["block_id"] = ((cxy[:, 0] // b).astype(int).astype(str) + "_"
                       + (cxy[:, 1] // b).astype(int).astype(str))
    print(f"cells: {len(cen):,}")

    # Count detections per cell and onset year (each detection goes to the nearest center)
    tree_c = cKDTree(cxy)
    dd, idx = tree_c.query(dxy, k=1, distance_upper_bound=CELL_M * 0.75)
    inside = np.isfinite(dd)
    cnt = (pd.DataFrame({"cell_id": idx[inside], "year": dyr[inside]})
           .groupby(["cell_id", "year"]).size().unstack(fill_value=0)
           .reindex(index=cen.cell_id, columns=range(2018, PROVISIONAL_YEAR + 1), fill_value=0))
    cum = cnt.cumsum(axis=1)

    base = cen[["cell_id", "country", "lon", "lat", "block_id"]]
    rows = []
    for t in range(FIRST_T, LAST_T + 1):
        upto, new = dyr <= t, dyr == t
        tree_all, tree_new = cKDTree(dxy[upto]), cKDTree(dxy[new])
        df = base.copy()
        df["year"] = t
        df["mining_present"] = (cum[t].values > 0).astype(int)
        df["new_mining_t"] = cnt[t].values
        df["new_mining_within_10km_t"] = tree_new.query_ball_point(cxy, r=10_000, return_length=True)
        df["mined_within_10km"] = tree_all.query_ball_point(cxy, r=10_000, return_length=True)
        df["dist_nearest_mining_km"] = (tree_all.query(cxy, k=1)[0] / 1000).round(2)
        df["new_mining_next_year"] = cnt[t + 1].values
        df["label"] = (df.new_mining_next_year > 0).astype(int)
        df["frontier"] = (cum[t].values == 0).astype(int)  # cell never mined up to t
        df["label_is_provisional"] = int(t + 1 == PROVISIONAL_YEAR)
        rows.append(df)

    panel = pd.concat(rows, ignore_index=True)
    panel.to_parquet(PANEL_V1, index=False)
    print(f"saved {PANEL_V1}: {len(panel):,} rows")
    print(panel.groupby("year").agg(positives=("label", "sum"), share=("label", "mean"),
                                    never_mined_positives=("label", lambda s: s[panel.loc[s.index, "frontier"] == 1].sum())))


if __name__ == "__main__":
    main()
