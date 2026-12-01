"""Counting templates.

Bloo templates are JSON files that stay compatible with the format used by the
original `cellcounter <https://github.com/dridk/cellcounter>`_ application::

    {
      "title": "Formule sanguine",
      "author": "...",
      "max_count": 100,
      "concentration": 1,
      "elements": [
        {"name": "Lymphocyte", "count": 0, "color": "#905BF1", "shortcut": "v"}
      ]
    }

Bloo adds a few optional fields per element:

``ml_label``
    Name of the class predicted by the neural network that maps to this element
    (e.g. ``"Neutrophil"``). When missing, Bloo tries to infer it from ``name``.
``ref_min`` / ``ref_max``
    Reference interval in percent, used to flag abnormal results.
``counts_in_total``
    ``false`` for elements that are counted *alongside* the differential but
    must not be part of the 100 % (e.g. nucleated red blood cells).
``description``
    Free text shown as a tooltip.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from bloo.ml.classes import match_class

DEFAULT_COLORS = [
    "#ff6b33", "#ffca63", "#c84fcb", "#905bf1", "#01c7a6",
    "#3fa7ff", "#e0475b", "#7cc242", "#8d6e63", "#607d8b",
]


@dataclass
class CellType:
    name: str
    shortcut: str
    color: str = "#888888"
    count: int = 0
    ml_label: str | None = None
    ref_min: float | None = None
    ref_max: float | None = None
    counts_in_total: bool = True
    description: str = ""

    def __post_init__(self) -> None:
        self.shortcut = (self.shortcut or "").strip().lower()[:1]
        if self.ml_label is None:
            self.ml_label = match_class(self.name)

    @classmethod
    def from_dict(cls, data: dict[str, Any], index: int = 0) -> CellType:
        return cls(
            name=str(data["name"]),
            shortcut=str(data.get("shortcut", "")),
            color=str(data.get("color") or DEFAULT_COLORS[index % len(DEFAULT_COLORS)]),
            count=int(data.get("count", 0)),
            ml_label=data.get("ml_label"),
            ref_min=_opt_float(data.get("ref_min")),
            ref_max=_opt_float(data.get("ref_max")),
            counts_in_total=bool(data.get("counts_in_total", True)),
            description=str(data.get("description", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass
class Template:
    title: str
    elements: list[CellType]
    author: str = ""
    max_count: int = 100
    concentration: float = 1.0
    unit: str = ""
    source_path: Path | None = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        self.validate()

    # ------------------------------------------------------------------ io
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Template:
        elements = [CellType.from_dict(e, i) for i, e in enumerate(data.get("elements", []))]
        return cls(
            title=str(data.get("title", "Sem título")),
            author=str(data.get("author", "")),
            max_count=int(data.get("max_count", 100)),
            concentration=float(data.get("concentration", 1) or 1),
            unit=str(data.get("unit", "")),
            elements=elements,
        )

    @classmethod
    def load(cls, path: str | Path) -> Template:
        path = Path(path)
        with path.open(encoding="utf-8") as fh:
            tpl = cls.from_dict(json.load(fh))
        tpl.source_path = path
        return tpl

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "author": self.author,
            "max_count": self.max_count,
            "concentration": self.concentration,
            "unit": self.unit,
            "elements": [e.to_dict() for e in self.elements],
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    # --------------------------------------------------------------- query
    def validate(self) -> None:
        if not self.elements:
            raise ValueError("O template precisa de pelo menos um elemento.")
        if self.max_count < 0:
            raise ValueError("max_count não pode ser negativo.")
        seen_names: set[str] = set()
        seen_keys: dict[str, str] = {}
        for el in self.elements:
            if el.name in seen_names:
                raise ValueError(f"Elemento duplicado: {el.name!r}")
            seen_names.add(el.name)
            if el.shortcut:
                if el.shortcut in seen_keys:
                    raise ValueError(
                        f"Atalho {el.shortcut!r} usado por {seen_keys[el.shortcut]!r} e {el.name!r}"
                    )
                seen_keys[el.shortcut] = el.name

    def element(self, name: str) -> CellType:
        for el in self.elements:
            if el.name == name:
                return el
        raise KeyError(name)

    def by_shortcut(self, key: str) -> CellType | None:
        key = key.lower()
        for el in self.elements:
            if el.shortcut == key:
                return el
        return None

    def by_ml_label(self, label: str) -> CellType | None:
        for el in self.elements:
            if el.ml_label and el.ml_label.lower() == label.lower():
                return el
        return None


def _opt_float(value: Any) -> float | None:
    return None if value is None or value == "" else float(value)


def builtin_templates_dir() -> Path:
    """Directory with the templates shipped with Bloo."""
    return Path(__file__).resolve().parent.parent / "templates"


def list_builtin_templates() -> list[Path]:
    return sorted(builtin_templates_dir().glob("*.json"))


def default_template() -> Template:
    path = builtin_templates_dir() / "diferencial_leucocitario.json"
    return Template.load(path)
