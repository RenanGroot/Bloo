"""Canonical white-blood-cell classes and name normalisation.

The Kaggle *White Blood Cells Dataset* (masoudnickparvar) organises images in
one folder per class: Basophil, Eosinophil, Lymphocyte, Monocyte, Neutrophil.
Folder names may vary in case/plural, and templates may use Portuguese or French
names, so everything goes through :func:`match_class`.
"""

from __future__ import annotations

import unicodedata

WBC_CLASSES: list[str] = ["Basophil", "Eosinophil", "Lymphocyte", "Monocyte", "Neutrophil"]

# Substrings (accent-free, lowercase) that identify each class in any language.
_ALIASES: dict[str, tuple[str, ...]] = {
    "Basophil": ("basophil", "basofil", "baso"),
    "Eosinophil": ("eosinophil", "eosinofil", "eosin", "eos"),
    "Lymphocyte": ("lymphocyt", "linfocit", "lympho", "linfo", "lym"),
    "Monocyte": ("monocyt", "monocit", "mono"),
    "Neutrophil": ("neutrophil", "neutrofil", "segment", "neut", "pmn"),
}

# Names that look like a class but are a different cell (must not be merged).
_EXCLUDE = ("atypi", "atipic", "reactiv", "reativ", "bastonet", "band", "blast", "promono", "metamiel")

PT_BR_NAMES: dict[str, str] = {
    "Basophil": "Basófilo",
    "Eosinophil": "Eosinófilo",
    "Lymphocyte": "Linfócito",
    "Monocyte": "Monócito",
    "Neutrophil": "Neutrófilo",
}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return text.lower().strip()


def match_class(name: str) -> str | None:
    """Return the canonical WBC class for ``name`` or ``None``.

    >>> match_class("Polynucléaire neutrophile")
    'Neutrophil'
    >>> match_class("LINFÓCITOS")
    'Lymphocyte'
    >>> match_class("Linfócito atípico") is None
    True
    """
    norm = normalize(name)
    if not norm or any(x in norm for x in _EXCLUDE):
        return None
    # Longest alias first so "mono" never shadows something more specific.
    candidates = sorted(
        ((alias, cls) for cls, aliases in _ALIASES.items() for alias in aliases),
        key=lambda t: -len(t[0]),
    )
    for alias, cls in candidates:
        if alias in norm:
            return cls
    return None
