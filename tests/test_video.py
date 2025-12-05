import cv2
import numpy as np
import pytest


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "count.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 36))
    for i in range(50):
        writer.write(np.full((36, 64, 3), i * 5, np.uint8))
    writer.release()
    return path


