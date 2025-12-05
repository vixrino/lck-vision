import cv2
import numpy as np
import pytest

from lckvision.video import iter_frames, read_frame


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "count.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 36))
    for i in range(50):
        writer.write(np.full((36, 64, 3), i * 5, np.uint8))
    writer.release()
    return path


def test_timestamps_match_frames(video):
    frames = list(iter_frames(video, every=1.0, start=2.0))
    assert [t for t, _ in frames] == [2.0, 3.0, 4.0]
    assert [round(f.mean() / 5) for _, f in frames] == [20, 30, 40]


def test_missing_video():
    with pytest.raises(FileNotFoundError):
        read_frame("missing.mp4", 0)
