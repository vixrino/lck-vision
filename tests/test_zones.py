from lckvision.zones import zone


def test_bases():
    assert zone(0.05, 0.95) == "blue base"
    assert zone(0.95, 0.05) == "red base"


def test_lanes():
    assert zone(0.05, 0.4) == "top"
    assert zone(0.6, 0.05) == "top"
    assert zone(0.95, 0.6) == "bot"
    assert zone(0.5, 0.5) == "mid"


