from lckvision.zones import zone


def test_bases():
    assert zone(0.05, 0.95) == "blue base"
    assert zone(0.95, 0.05) == "red base"


