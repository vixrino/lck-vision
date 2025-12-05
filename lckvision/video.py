import cv2


def iter_frames(path, every=1.0, start=0.0, end=None):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(path)

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        raise ValueError(f"cannot read fps of {path}")
    step = max(1, round(fps * every))
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    index = round(cap.get(cv2.CAP_PROP_POS_FRAMES))

    while True:
        if not cap.grab():
            break
        t = index / fps
        if end is not None and t > end:
            break
        if index % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                yield t, frame
        index += 1

    cap.release()


def read_frame(path, t):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(path)
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"no frame at {t}s")
    return frame
