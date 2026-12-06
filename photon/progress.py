"""Progress + ETA lines for long-running scripts (see AGENTS.md)."""

from __future__ import annotations

import time
from datetime import datetime, timedelta


def fmt_dur(sec: float) -> str:
    sec = int(max(0, sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else (f"{m}m{s:02d}s" if m else f"{s}s")


class Progress:
    """Call ``update(done)`` with the number of finished units; ``line()`` gives the status."""

    def __init__(self, total: int, label: str = "", start_done: int = 0):
        self.total = total
        self.label = label
        self.t0 = time.time()
        self.start_done = start_done
        self.done = start_done

    def update(self, done: int) -> None:
        self.done = done

    def rate(self) -> float:
        n = self.done - self.start_done
        return (time.time() - self.t0) / n if n > 0 else float("nan")

    def eta_sec(self) -> float:
        r = self.rate()
        return (self.total - self.done) * r if r == r else float("nan")

    def eta_clock(self) -> str:
        e = self.eta_sec()
        return (datetime.now() + timedelta(seconds=e)).strftime("%H:%M") if e == e else "?"

    def line(self) -> str:
        pct = 100.0 * self.done / max(1, self.total)
        bar_n = int(pct / 5)
        bar = "#" * bar_n + "-" * (20 - bar_n)
        resumed = ""
        if self.start_done:
            resumed = f" (this session {self.done - self.start_done}/{self.total - self.start_done})"
        return (f"[{self.label}{' ' if self.label else ''}{bar} {self.done}/{self.total} {pct:.1f}%{resumed} | "
                f"{self.rate():.2f} s/it | elapsed {fmt_dur(time.time() - self.t0)} | "
                f"eta {fmt_dur(self.eta_sec())} | done ~{self.eta_clock()}]")

    def fields(self) -> dict:
        return {"progress": round(self.done / max(1, self.total), 4), "eta_sec": round(self.eta_sec(), 0),
                "eta_clock": self.eta_clock()}
