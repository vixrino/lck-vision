import numpy as np

from lckvision import icons


def test_patch_on_the_edge_has_the_icon_size():
    mm = np.zeros((178, 176, 3), np.uint8)
    assert icons.patch(mm, 0, 177).shape == (icons.SIZE, icons.SIZE, 3)


def test_median_icon_ignores_one_bad_patch():
    good = np.full((icons.SIZE, icons.SIZE, 3), 100, np.uint8)
    bad = np.full_like(good, 250)
    assert (icons.median_icon([good, good, bad]) == 100).all()


