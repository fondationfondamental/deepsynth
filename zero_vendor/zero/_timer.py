import datetime
import time
from typing import Optional


class Timer:
    """Measures time. Adapted from libzero 0.0.8 (Yura52/zero)."""

    _start_time: Optional[float]
    _pause_time: Optional[float]
    _shift: float

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._start_time = None
        self._pause_time = None
        self._shift = 0.0

    def run(self) -> None:
        if self._start_time is None:
            self._start_time = time.perf_counter()
        elif self._pause_time is not None:
            self.sub(time.perf_counter() - self._pause_time)
            self._pause_time = None

    def pause(self) -> None:
        assert self._start_time is not None
        if self._pause_time is None:
            self._pause_time = time.perf_counter()

    def add(self, delta: float) -> None:
        assert delta >= 0
        self._shift += delta

    def sub(self, delta: float) -> None:
        assert delta >= 0
        self._shift -= delta

    def __call__(self) -> float:
        if self._start_time is None:
            return self._shift
        now = self._pause_time or time.perf_counter()
        return now - self._start_time + self._shift

    def __str__(self) -> str:
        return str(datetime.timedelta(seconds=round(self())))

    def format(self, format_str: str) -> str:
        return time.strftime(format_str, time.gmtime(self()))

    def __enter__(self) -> "Timer":
        self.run()
        return self

    def __exit__(self, *args) -> None:
        self.pause()

    def __getstate__(self):
        return self.__dict__

    def __setstate__(self, state):
        self.__dict__.update(state)
