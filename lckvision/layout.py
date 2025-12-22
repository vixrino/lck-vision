from dataclasses import dataclass

BASE_WIDTH = 1280


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    w: int
    h: int

    def crop(self, frame):
        return frame[self.y:self.y + self.h, self.x:self.x + self.w]

    def scaled(self, k):
        return Rect(round(self.x * k), round(self.y * k), round(self.w * k), round(self.h * k))


@dataclass(frozen=True)
class Layout:
    minimap: Rect
    blue_portraits: list
    red_portraits: list

    def scaled(self, width, height):
        if abs(width / height - 16 / 9) > 0.01:
            raise ValueError(f"expected a 16:9 broadcast, got {width}x{height}")
        k = width / BASE_WIDTH
        return Layout(
            self.minimap.scaled(k),
            [r.scaled(k) for r in self.blue_portraits],
            [r.scaled(k) for r in self.red_portraits],
        )


def portrait_column(x):
    return [Rect(x, 96 + 71 * i, 34, 34) for i in range(5)]


LCK_2025 = Layout(
    minimap=Rect(1100, 532, 176, 178),
    blue_portraits=portrait_column(46),
    red_portraits=portrait_column(1200),
)
