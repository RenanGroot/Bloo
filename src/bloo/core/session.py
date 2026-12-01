"""A counting session: counts, undo history, statistics and serialisation."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from bloo.core.template import CellType, Template

SOURCE_MANUAL = "manual"
SOURCE_AI = "ai"


@dataclass
class CountEvent:
    element: str
    delta: int
    source: str = SOURCE_MANUAL
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


@dataclass
class ElementStats:
    name: str
    count: int
    percent: float
    absolute: float
    ci_low: float
    ci_high: float
    flag: str  # "", "L" (low) or "H" (high)
    counts_in_total: bool


class CountingSession:
    """Mutable state of one differential count.

    ``concentration`` is the total cell concentration used to convert
    percentages into absolute values (e.g. total WBC = 7.5 ×10³/µL).
    """

    def __init__(self, template: Template, sample_id: str = "", concentration: float | None = None):
        self.template = template
        self.sample_id = sample_id
        self.concentration = template.concentration if concentration is None else concentration
        self.counts: dict[str, int] = {e.name: max(0, e.count) for e in template.elements}
        self.history: list[CountEvent] = []
        self.notes: str = ""
        self.created_at = datetime.now().isoformat(timespec="seconds")
        self.finished_at: str | None = None

    # -------------------------------------------------------------- counting
    @property
    def total(self) -> int:
        """Cells that count towards the differential (``counts_in_total``)."""
        return sum(self.counts[e.name] for e in self.template.elements if e.counts_in_total)

    @property
    def is_complete(self) -> bool:
        return self.template.max_count > 0 and self.total >= self.template.max_count

    @property
    def remaining(self) -> int:
        return max(0, self.template.max_count - self.total) if self.template.max_count else 0

    def increment(self, name: str, n: int = 1, source: str = SOURCE_MANUAL) -> bool:
        """Add ``n`` cells. Returns ``False`` if the count is already complete."""
        el = self.template.element(name)
        if n <= 0:
            return False
        if el.counts_in_total and self.template.max_count:
            n = min(n, self.remaining)
            if n == 0:
                return False
        self.counts[name] += n
        self.history.append(CountEvent(name, n, source))
        return True

    def decrement(self, name: str, n: int = 1, source: str = SOURCE_MANUAL) -> bool:
        self.template.element(name)
        n = min(n, self.counts[name])
        if n <= 0:
            return False
        self.counts[name] -= n
        self.history.append(CountEvent(name, -n, source))
        return True

    def undo(self) -> CountEvent | None:
        if not self.history:
            return None
        ev = self.history.pop()
        self.counts[ev.element] = max(0, self.counts[ev.element] - ev.delta)
        return ev

    def reset(self) -> None:
        for k in self.counts:
            self.counts[k] = 0
        self.history.clear()
        self.finished_at = None

    def key_pressed(self, key: str, shift: bool = False) -> CellType | None:
        """Handle a keyboard shortcut. Returns the element that changed."""
        el = self.template.by_shortcut(key)
        if el is None:
            return None
        changed = self.decrement(el.name) if shift else self.increment(el.name)
        return el if changed else None

    # ------------------------------------------------------------ statistics
    def stats(self) -> list[ElementStats]:
        total = self.total
        out = []
        for el in self.template.elements:
            c = self.counts[el.name]
            denom = total if el.counts_in_total else max(total, 1)
            pct = 100.0 * c / denom if denom else 0.0
            lo, hi = wilson_interval(c, denom) if denom else (0.0, 0.0)
            absolute = pct / 100.0 * self.concentration
            flag = ""
            if total and el.ref_min is not None and pct < el.ref_min:
                flag = "L"
            elif total and el.ref_max is not None and pct > el.ref_max:
                flag = "H"
            out.append(ElementStats(el.name, c, pct, absolute, 100 * lo, 100 * hi, flag, el.counts_in_total))
        return out

    def source_breakdown(self) -> dict[str, dict[str, int]]:
        """How many cells of each element came from manual vs AI counting."""
        res: dict[str, dict[str, int]] = {e.name: {SOURCE_MANUAL: 0, SOURCE_AI: 0} for e in self.template.elements}
        for ev in self.history:
            res[ev.element][ev.source] = res[ev.element].get(ev.source, 0) + ev.delta
        return res

    # --------------------------------------------------------- serialisation
    def to_dict(self) -> dict[str, Any]:
        return {
            "bloo_session": 1,
            "sample_id": self.sample_id,
            "created_at": self.created_at,
            "finished_at": self.finished_at,
            "concentration": self.concentration,
            "notes": self.notes,
            "template": self.template.to_dict(),
            "counts": self.counts,
            "history": [ev.__dict__ for ev in self.history],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CountingSession:
        tpl = Template.from_dict(data["template"])
        s = cls(tpl, data.get("sample_id", ""), data.get("concentration"))
        s.counts.update({k: int(v) for k, v in data.get("counts", {}).items() if k in s.counts})
        s.history = [CountEvent(**ev) for ev in data.get("history", [])]
        s.notes = data.get("notes", "")
        s.created_at = data.get("created_at", s.created_at)
        s.finished_at = data.get("finished_at")
        return s

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> CountingSession:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % Wilson score interval for a proportion k/n.

    Useful to show how (im)precise a 100-cell differential is: 2 basophils out
    of 100 cells is compatible with anything from ~0.6 % to ~7 %.
    """
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)
