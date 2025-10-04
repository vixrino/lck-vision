from dataclasses import dataclass

@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    w: int
    h: int

    def crop(self, frame):
        return frame[self.y:self.y + self.h, self.x:self.x + self.w]


@dataclass(frozen=True)
class Layout:
    minimap: Rect
    blue_portraits: list
    red_portraits: list


def portrait_column(x):
    return [Rect(x, 96 + 71 * i, 34, 34) for i in range(5)]


