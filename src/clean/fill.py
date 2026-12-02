"""S05 rule, applied in S06: missing values in a node are filled with the median of its slope unit, and a
missing-value flag goes with each filled feature. Nodes whose whole slope unit is missing take the district median
(also flagged).

  fill_by_unit(df, features, unit="unit", district="district") -> df with <feature> filled and <feature>_missing

  python -m src.clean.fill --smoke
"""
import argparse

import numpy as np
import pandas as pd


def fill_by_unit(df, features, unit="unit", district="district"):
    out = df.copy()
    for f in features:
        miss = out[f].isna()
        out[f"{f}_missing"] = miss.astype("int8")
        if not miss.any():
            continue
        out[f] = out[f].fillna(out.groupby(unit)[f].transform("median"))
        if district in out:
            out[f] = out[f].fillna(out.groupby(district)[f].transform("median"))
    return out


def smoke():
    df = pd.DataFrame({"unit": [1, 1, 1, 2, 2, 3], "district": ["a"] * 6,
                       "x": [1.0, np.nan, 3.0, 10.0, 12.0, np.nan], "y": np.arange(6.0)})
    o = fill_by_unit(df, ["x", "y"])
    assert o.x.tolist() == [1.0, 2.0, 3.0, 10.0, 12.0, 3.0], o.x.tolist()  # unit 3 all missing -> district median
    assert o.x_missing.tolist() == [0, 1, 0, 0, 0, 1] and o.y_missing.sum() == 0
    print("fill smoke ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.parse_args()
    smoke()
