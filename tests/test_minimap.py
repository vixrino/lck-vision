import cv2
import numpy as np
import pytest

from lckvision.layout import LCK_2025, Rect
from lckvision.minimap import Detection, icon_templates, is_ingame, locate, remove_camera


def fake_portrait(seed):
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (6, 6, 3), dtype=np.uint8)
    return cv2.resize(small, (34, 34), interpolation=cv2.INTER_NEAREST)


def paste_icon(minimap, portrait, cx, cy, size=13):
    icon = cv2.resize(portrait[3:-3, 3:-3], (size, size), interpolation=cv2.INTER_AREA)
    x, y = cx - size // 2, cy - size // 2
    minimap[y:y + size, x:x + size] = icon


def test_locate_finds_pasted_icons():
    minimap = np.full((178, 176, 3), 40, np.uint8)
    portraits = [fake_portrait(i) for i in range(3)]
    spots = [(30, 40), (120, 60), (90, 150)]
    for p, (x, y) in zip(portraits, spots):
        paste_icon(minimap, p, x, y)

    found = locate(minimap, [icon_templates(p) for p in portraits])

    assert [d.player for d in found] == [0, 1, 2]
    for d, (x, y) in zip(found, spots):
        assert abs(d.x * 176 - x) <= 1
        assert abs(d.y * 178 - y) <= 1


def test_icon_on_the_edge():
    minimap = np.full((178, 176, 3), 40, np.uint8)
    portrait = fake_portrait(7)
    paste_icon(minimap, portrait, 6, 170)
    found = locate(minimap, [icon_templates(portrait)])
    assert len(found) == 1


def test_black_screen_is_not_ingame():
    assert not is_ingame(np.zeros((178, 176, 3), np.uint8))


def test_layout_scaling():
    assert LCK_2025.scaled(1920, 1080).minimap == Rect(1650, 798, 264, 267)
    assert LCK_2025.scaled(1280, 720) == LCK_2025


def test_layout_rejects_other_ratios():
    with pytest.raises(ValueError):
        LCK_2025.scaled(1024, 768)


def test_previous_position_breaks_ties():
    minimap = np.full((178, 176, 3), 40, np.uint8)
    portrait = fake_portrait(5)
    paste_icon(minimap, portrait, 40, 40)
    paste_icon(minimap, portrait, 130, 130)
    previous = [Detection(0, 128 / 176, 131 / 178, 1.0)]

    found = locate(minimap, [icon_templates(portrait)], previous=previous)

    assert abs(found[0].x * 176 - 130) <= 1


def test_background_filters_static_lookalikes():
    portrait = fake_portrait(3)
    background = np.full((178, 176, 3), 40, np.uint8)
    paste_icon(background, portrait, 50, 50)
    minimap = background.copy()
    paste_icon(minimap, portrait, 130, 120)

    found = locate(minimap, [icon_templates(portrait)], background)

    assert len(found) == 1
    assert abs(found[0].x * 176 - 130) <= 1


def test_weak_match_is_kept_only_near_the_last_position():
    minimap = np.full((178, 176, 3), 40, np.uint8)
    portrait = fake_portrait(9)
    paste_icon(minimap, portrait, 60, 90)
    templates = [icon_templates(portrait)]
    previous = [Detection(0, 62 / 176, 90 / 178, 0.9)]

    assert locate(minimap, templates, min_score=1.1, keep_score=0.5) == []
    assert len(locate(minimap, templates, previous=previous, min_score=1.1, keep_score=0.5)) == 1


def test_camera_rectangle_is_removed():
    minimap = np.full((178, 176, 3), 40, np.uint8)
    portrait = fake_portrait(4)
    paste_icon(minimap, portrait, 80, 80)
    clean = minimap.copy()
    cv2.rectangle(minimap, (20, 20), (150, 120), (255, 255, 255), 1)

    out = remove_camera(minimap)

    assert np.abs(out.astype(int) - clean).max() < 30
    assert np.array_equal(out[74:87, 74:87], clean[74:87, 74:87])
