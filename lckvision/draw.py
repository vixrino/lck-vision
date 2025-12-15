import cv2

BLUE = (230, 140, 40)
RED = (60, 60, 230)


def team_color(team):
    return BLUE if team == "blue" else RED


def annotate(minimap, rows, scale=4):
    img = cv2.resize(minimap, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    h, w = img.shape[:2]
    for r in rows:
        center = (int(r["x"] * w), int(r["y"] * h))
        color = team_color(r["team"])
        cv2.circle(img, center, 8 * scale, color, 2)
        cv2.putText(img, r["role"], (center[0] - 18, center[1] - 9 * scale), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
        cv2.putText(img, r["role"], (center[0] - 18, center[1] - 9 * scale), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return img


def layout_overlay(frame, layout):
    img = frame.copy()
    for rect, color in [(layout.minimap, (0, 220, 255))] + [(r, BLUE) for r in layout.blue_portraits] + [(r, RED) for r in layout.red_portraits]:
        cv2.rectangle(img, (rect.x, rect.y), (rect.x + rect.w, rect.y + rect.h), color, 2)
    return img
