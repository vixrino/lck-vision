import numpy as np

from . import minimap
from .layout import LCK_2025
from .video import iter_frames


def clean_minimap(path, every=15, layout=LCK_2025):
    crops = []
    for _, frame in iter_frames(path, every):
        mm = layout.minimap.crop(frame)
        if minimap.is_ingame(mm):
            crops.append(mm)
    if not crops:
        raise ValueError("no in-game frame found, check the layout / video resolution")
    return np.median(np.stack(crops), axis=0).astype(np.uint8)
