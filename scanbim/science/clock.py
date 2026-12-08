"""Active run clock: wall-clock time without provider waits.

A batch run that hits a provider quota stays open while the batch waits (``batch_waiting`` ... ``batch_resuming`` in
the scene journal, hours at times); a failed attempt (``batch_attempt``) is followed by such a wait as well. These
gaps are no work of the agent, so every time axis and runtime in the monitor uses this clock: seconds since the run
started, minus the waits before that moment. Long tool calls stay in (they are work).
"""
from __future__ import annotations

from bisect import bisect_right

WAIT_AFTER = ("batch_waiting", "batch_attempt")   # the gap after this event is a wait
WAIT_BEFORE = ("batch_resuming",)                 # the gap before this event is a wait


def wait_intervals(journal):
    """[(start, end)] absolute times of the provider waits inside one run's journal segment."""
    out = []
    for a, b in zip(journal, journal[1:]):
        ta, tb = a.get("time"), b.get("time")
        if ta is None or tb is None or tb <= ta:
            continue
        if a.get("tool") in WAIT_AFTER or b.get("tool") in WAIT_BEFORE:
            out.append((ta, tb))
    return out


class ActiveClock:
    def __init__(self, journal):
        self.t0 = (journal[0].get("time") if journal else None) or 0.0
        self.t_last = (journal[-1].get("time") if journal else None) or self.t0
        self.waits = wait_intervals(journal)
        self.starts = [a for a, _ in self.waits]
        self.cum = []                       # waited seconds up to the end of wait i
        total = 0.0
        for a, b in self.waits:
            total += b - a
            self.cum.append(total)

    def waited(self, t):
        i = bisect_right(self.starts, t)    # waits that started at or before t
        if i == 0:
            return 0.0
        a, b = self.waits[i - 1]
        before = self.cum[i - 2] if i >= 2 else 0.0
        return before + (min(t, b) - a)

    def __call__(self, t):
        """Active seconds from the run start to absolute time t."""
        t = self.t0 if t is None else t
        return max(0.0, (t - self.t0) - self.waited(t))

    @property
    def duration(self):
        return self(self.t_last)

    @property
    def waited_total(self):
        return self.cum[-1] if self.cum else 0.0
