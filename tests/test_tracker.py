import pandas as pd


def path_with_outlier():
    xs = [0.10, 0.11, 0.12, 0.90, 0.14, 0.15, 0.16]
    return pd.DataFrame({
        "t": range(len(xs)),
        "team": "blue",
        "role": "jungle",
        "x": xs,
        "y": 0.5,
    })


