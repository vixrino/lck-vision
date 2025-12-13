import numpy as np

from lckvision import icons


def test_patch_on_the_edge_has_the_icon_size():
    mm = np.zeros((178, 176, 3), np.uint8)
    assert icons.patch(mm, 0, 177).shape == (icons.SIZE, icons.SIZE, 3)


def test_median_icon_ignores_one_bad_patch():
    good = np.full((icons.SIZE, icons.SIZE, 3), 100, np.uint8)
    bad = np.full_like(good, 250)
    assert (icons.median_icon([good, good, bad]) == 100).all()


def test_save_and_load(tmp_path):
    learned = [np.full((icons.SIZE, icons.SIZE, 3), 20 * i, np.uint8) for i in range(10)]
    icons.save(learned, tmp_path / "icons.png")
    loaded = icons.load(tmp_path / "icons.png")
    assert len(loaded) == 10
    assert all(np.array_equal(a, b) for a, b in zip(learned, loaded))
    assert len(icons.templates(loaded)[3]) == 1
