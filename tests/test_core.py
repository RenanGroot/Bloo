import json

import pytest

from bloo.core.export import to_csv, to_text
from bloo.core.session import SOURCE_AI, CountingSession, wilson_interval
from bloo.core.template import Template, default_template, list_builtin_templates


def small_template(max_count=10):
    return Template.from_dict({
        "title": "t", "max_count": max_count, "concentration": 5.0,
        "elements": [
            {"name": "Neutrófilo", "shortcut": "z", "ref_min": 40, "ref_max": 75},
            {"name": "Linfócito", "shortcut": "v", "ref_min": 20, "ref_max": 45},
            {"name": "Eritroblasto", "shortcut": "n", "counts_in_total": False},
        ],
    })


def test_builtin_templates_load_and_map_to_classes():
    paths = list_builtin_templates()
    assert len(paths) >= 3
    for p in paths:
        Template.load(p)
    tpl = default_template()
    assert {e.ml_label for e in tpl.elements} == {"Basophil", "Eosinophil", "Lymphocyte", "Monocyte", "Neutrophil"}


def test_french_template_maps_to_classes():
    tpl = next(Template.load(p) for p in list_builtin_templates() if p.name == "formule_sanguine.json")
    assert tpl.by_shortcut("w").ml_label == "Neutrophil"
    assert tpl.by_ml_label("Basophil").name == "Polynucléaire basophile"


def test_duplicate_shortcut_rejected():
    with pytest.raises(ValueError):
        Template.from_dict({"title": "x", "elements": [{"name": "a", "shortcut": "q"}, {"name": "b", "shortcut": "Q"}]})


def test_counting_limits_undo_and_stats():
    s = CountingSession(small_template(max_count=10))
    for _ in range(7):
        s.key_pressed("z")
    for _ in range(5):
        s.key_pressed("v")  # only 3 fit
    assert s.counts == {"Neutrófilo": 7, "Linfócito": 3, "Eritroblasto": 0}
    assert s.is_complete
    assert s.key_pressed("n") is not None  # outside the total: still allowed
    assert s.key_pressed("z", shift=True).name == "Neutrófilo"
    assert s.counts["Neutrófilo"] == 6
    s.undo()
    assert s.counts["Neutrófilo"] == 7
    st = {x.name: x for x in s.stats()}
    assert st["Neutrófilo"].percent == pytest.approx(70)
    assert st["Neutrófilo"].absolute == pytest.approx(3.5)
    assert st["Linfócito"].flag == ""
    assert st["Eritroblasto"].percent == pytest.approx(10)  # per 100 WBC


def test_flags_and_sources():
    s = CountingSession(small_template(100))
    s.increment("Neutrófilo", 9, source=SOURCE_AI)
    s.increment("Linfócito", 1)
    st = {x.name: x for x in s.stats()}
    assert st["Neutrófilo"].flag == "H" and st["Linfócito"].flag == "L"
    assert s.source_breakdown()["Neutrófilo"] == {"manual": 0, "ai": 9}


def test_session_roundtrip_and_export(tmp_path):
    s = CountingSession(small_template(), sample_id="A1")
    s.key_pressed("z")
    s.notes = "ok"
    path = tmp_path / "s.bloo.json"
    s.save(path)
    s2 = CountingSession.load(path)
    assert s2.counts == s.counts and s2.sample_id == "A1" and len(s2.history) == 1
    assert json.loads(path.read_text())["bloo_session"] == 1
    assert "Neutrófilo,1,100.0" in to_csv(s2)
    assert "Amostra: A1" in to_text(s2)


def test_wilson_interval():
    lo, hi = wilson_interval(2, 100)
    assert 0.005 < lo < 0.006 and 0.07 < hi < 0.071
    assert wilson_interval(0, 0) == (0.0, 0.0)
