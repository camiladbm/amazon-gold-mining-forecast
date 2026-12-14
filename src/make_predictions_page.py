"""
Step 7. Build results/predictions_2027.html: a single self-contained page with the 2027 forecast.

Run from the repository root, after predict_2027.py:  python src/make_predictions_page.py
"""
import json

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

MIN_P = 0.01   # cells drawn on the map
OUT = "results/predictions_2027.html"


def rings(geom, tol=0.04):
    g = shapely.simplify(geom, tol, preserve_topology=True)
    polys = getattr(g, "geoms", [g])
    out = []
    for p in polys:
        if p.is_empty or p.geom_type != "Polygon":
            continue
        c = np.asarray(p.exterior.coords)
        if len(c) >= 4:
            out.append(np.round(c, 2).ravel().tolist())
    return out


def main():
    f = pd.read_parquet("results/predictions_2027.parquet")
    check = pd.read_csv("results/predictions_2027_check.csv").iloc[0]
    by = pd.read_csv("results/predictions_2027_by_country.csv", index_col="country")

    cov = gpd.read_file("data/raw/Amazon_ACA.geojson").to_crs("EPSG:4326").union_all()
    x0, y0, x1, y1 = cov.bounds
    box = shapely.box(x0 - 1, y0 - 1, x1 + 1, y1 + 1)
    ctry = gpd.read_file("data/raw/ne_10m_admin_0_countries.geojson")[["NAME", "geometry"]]
    ctry = ctry[ctry.intersects(box)]
    borders = []
    for _, r in ctry.iterrows():
        borders += rings(r.geometry.intersection(box))

    m = f[f.p_new_mining_2027 >= MIN_P].sort_values("p_new_mining_2027")
    cells = np.column_stack([
        np.round(m.lon * 100).astype(int), np.round(m.lat * 100).astype(int),
        np.round(m.p_new_mining_2027 * 1000).astype(int), m.mining_present.astype(int),
        np.round(m.dist_nearest_mining_km * 10).astype(int)]).ravel().tolist()

    names = {"France": "French Guiana", "none": "Unassigned"}
    fr = f.mining_present == 0
    obs_total = int(by.observed_2025.sum())
    by = by[by.index != "none"]
    countries = [{"name": names.get(c, c), "expected": round(r.expected), "observed": int(r.observed_2025),
                  "expected_nm": round(r.expected_never_mined), "observed_nm": int(r.observed_2025_never_mined)}
                 for c, r in by.iterrows()]

    top = (f[fr].nlargest(25, "p_new_mining_2027")
           .assign(country=lambda d: d.country.map(lambda c: names.get(c, c))))
    top_rows = [{"country": r.country, "lat": round(r.lat, 3), "lon": round(r.lon, 3),
                 "p": round(r.p_new_mining_2027, 3), "dist": round(r.dist_nearest_mining_km, 1)}
                for r in top.itertuples()]

    data = {
        "bounds": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
        "area": rings(cov, 0.03), "borders": borders, "cells": cells,
        "countries": countries, "top": top_rows,
        "stats": {
            "expected": round(f.p_new_mining_2027.sum()),
            "expected_nm": round(f.p_new_mining_2027[fr].sum()),
            "observed_2025": obs_total,
            "check_pred": round(check["predicted cells with new mining"]),
            "check_obs": int(check["observed cells with new mining"]),
            "recall_model": round(100 * check["recall top 1% model"]),
            "recall_dist": round(100 * check["recall top 1% distance"]),
            "cells_total": len(f), "cells_drawn": len(m), "through": f.data_through.iloc[0],
        },
    }
    html = open("src/predictions_page_template.html").read().replace(
        "/*DATA*/null", json.dumps(data, separators=(",", ":")))
    open(OUT, "w").write(html)
    print(f"wrote {OUT}: {len(html)/1e3:.0f} KB, {len(m):,} cells")


if __name__ == "__main__":
    main()
