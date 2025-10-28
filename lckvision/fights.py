from dataclasses import dataclass


@dataclass
class Fight:
    start: float
    end: float
    x: float
    y: float
    size: int

    @property
    def duration(self):
        return self.end - self.start


