import numpy as np

from lckvision import icons


def test_patch_on_the_edge_has_the_icon_size():
    mm = np.zeros((178, 176, 3), np.uint8)
    assert icons.patch(mm, 0, 177).shape == (icons.SIZE, icons.SIZE, 3)


