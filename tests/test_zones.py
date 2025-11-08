import pandas as pd

from lckvision.zones import add_zones, occupancy, zone


def test_bases():
    assert zone(0.05, 0.95) == "blue base"
    assert zone(0.95, 0.05) == "red base"


def test_lanes():
    assert zone(0.05, 0.4) == "top"
    assert zone(0.6, 0.05) == "top"
    assert zone(0.95, 0.6) == "bot"
    assert zone(0.5, 0.5) == "mid"


def test_river_and_jungle():
    assert zone(0.3, 0.3) == "river"
    assert zone(0.25, 0.55) == "blue jungle"
    assert zone(0.75, 0.45) == "red jungle"


def test_occupancy_sums_to_one():
    df = pd.DataFrame({
        "team": ["blue"] * 4,
        "role": ["mid"] * 4,
        "x": [0.5, 0.5, 0.05, 0.3],
        "y": [0.5, 0.5, 0.95, 0.3],
    })
    table = occupancy(df)
    assert table.loc[("blue", "mid"), "mid"] == 0.5
    assert abs(table.sum(axis=1).iloc[0] - 1) < 1e-9
    assert "zone" in add_zones(df)
