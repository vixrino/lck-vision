from dataclasses import dataclass

@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    w: int
    h: int

    def crop(self, frame):
        return frame[self.y:self.y + self.h, self.x:self.x + self.w]


