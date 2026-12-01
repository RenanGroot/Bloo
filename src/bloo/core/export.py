"""Export a counting session to CSV, JSON or a plain-text report."""

from __future__ import annotations

import csv
import io
from pathlib import Path

from bloo.core.session import SOURCE_AI, SOURCE_MANUAL, CountingSession

CSV_HEADER = [
    "sample_id", "element", "count", "percent", "ci95_low", "ci95_high",
    "absolute", "flag", "ref_min", "ref_max", "manual", "ai",
]


def to_csv(session: CountingSession) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(CSV_HEADER)
    sources = session.source_breakdown()
    for st in session.stats():
        el = session.template.element(st.name)
        writer.writerow([
            session.sample_id, st.name, st.count, f"{st.percent:.1f}", f"{st.ci_low:.1f}",
            f"{st.ci_high:.1f}", f"{st.absolute:.3f}", st.flag,
            "" if el.ref_min is None else el.ref_min, "" if el.ref_max is None else el.ref_max,
            sources[st.name][SOURCE_MANUAL], sources[st.name][SOURCE_AI],
        ])
    return buf.getvalue()


def to_text(session: CountingSession) -> str:
    tpl = session.template
    unit = f" {tpl.unit}" if tpl.unit else ""
    lines = [
        f"Bloo — {tpl.title}",
        f"Amostra: {session.sample_id or '-'}",
        f"Data: {session.finished_at or session.created_at}",
        f"Total contado: {session.total}/{tpl.max_count}",
        f"Concentração total: {session.concentration:g}{unit}",
        "",
        f"{'Elemento':<28}{'N':>5}{'%':>8}{'IC95%':>16}{'Absoluto':>12}  Ref.(%)",
        "-" * 84,
    ]
    for st in session.stats():
        el = tpl.element(st.name)
        ref = ""
        if el.ref_min is not None or el.ref_max is not None:
            ref = f"{el.ref_min if el.ref_min is not None else ''}–{el.ref_max if el.ref_max is not None else ''}"
        ci = f"{st.ci_low:.1f}–{st.ci_high:.1f}"
        name = st.name + ("" if st.counts_in_total else " *")
        lines.append(
            f"{name:<28}{st.count:>5}{st.percent:>8.1f}{ci:>16}{st.absolute:>12.3f}  {ref} {st.flag}".rstrip()
        )
    if any(not e.counts_in_total for e in tpl.elements):
        lines.append("\n* não entra no total; valor expresso por 100 células contadas.")
    if session.notes:
        lines += ["", "Observações:", session.notes]
    lines += ["", "Resultado de apoio à análise — requer validação por profissional habilitado."]
    return "\n".join(lines) + "\n"


def export(session: CountingSession, path: str | Path) -> Path:
    """Export according to the file extension (.csv, .json or .txt)."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".csv":
        path.write_text(to_csv(session), encoding="utf-8")
    elif ext == ".json":
        session.save(path)
    elif ext in (".txt", ".md", ""):
        path.write_text(to_text(session), encoding="utf-8")
    else:
        raise ValueError(f"Formato não suportado: {ext}")
    return path
