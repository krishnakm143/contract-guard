"""Renderers: terminal text report (ANSI, box-drawn) and a self-contained HTML report."""
from __future__ import annotations

import html
import os
import re
import sys
import textwrap

from .schemas import ReviewReport

_SEV_COLOR = {"high": "31", "medium": "33", "low": "36"}
_GRADE_COLOR = {"high": "31", "elevated": "33", "moderate": "33", "low": "32"}


def _use_color(stream=None) -> bool:
    stream = stream or sys.stdout
    return not os.getenv("NO_COLOR") and hasattr(stream, "isatty") and stream.isatty()


class _Style:
    def __init__(self, color: bool):
        self.color = color

    def __call__(self, text: str, code: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.color else text

    def bold(self, text: str) -> str:
        return self(text, "1")

    def dim(self, text: str) -> str:
        return self(text, "2")


def render_text(report: ReviewReport, color: bool | None = None, width: int = 96) -> str:
    s = _Style(_use_color() if color is None else color)
    inner = width - 4
    out: list[str] = []

    def box(title: str, lines: list[str]) -> None:
        out.append("┌─ " + s.bold(title) + " " + "─" * max(0, width - len(title) - 5) + "┐")
        for line in lines:
            pad = inner - _visible_len(line)
            out.append("│ " + line + " " * max(0, pad) + " │")
        out.append("└" + "─" * (width - 2) + "┘")

    counts = report.severity_counts()
    grade = s(f"{report.risk_grade.upper()} ({report.risk_score}/100)", "1;" + _GRADE_COLOR[report.risk_grade])
    header = [
        f"Document      : {report.document_name}",
        f"Contract type : {report.contract_type} (confidence {report.contract_type_confidence:.2f})",
        f"Reviewed as   : {report.perspective}",
        f"Overall risk  : {grade}  " + _bar(report.risk_score, s),
        "Issues        : "
        + s(f"{counts['high']} high", _SEV_COLOR["high"]) + "  "
        + s(f"{counts['medium']} medium", _SEV_COLOR["medium"]) + "  "
        + s(f"{counts['low']} low", _SEV_COLOR["low"]),
        f"Playbook      : {report.playbook_name}    LLM: {report.llm_mode}",
    ]
    box("ContractGuard Review", header)

    box("Executive Summary", _wrap(report.summary, inner) + [""] + [
        line for a in report.top_actions for line in _wrap(f"- {a}", inner, indent="  ")
    ])

    rows = [s.dim(f"{'#':>3}  {'Heading':<34} {'Type':<24} {'Conf':>5}  Source")]
    for c in report.clauses:
        heading = (c.heading[:32] + "..") if len(c.heading) > 34 else c.heading
        rows.append(f"{c.index:>3}  {heading:<34} {c.clause_type:<24} {c.confidence:>5.2f}  {c.label_source}")
    box(f"Clauses ({len(report.clauses)})", rows)

    lines: list[str] = []
    for f in report.findings:
        tag = s(f"[{f.severity.upper():<6}]", "1;" + _SEV_COLOR[f.severity])
        lines.append(f"{tag} {s.bold(f.title)}  {s.dim('(' + f.rule_id + ')')}")
        lines.append(s.dim(f"         in §{f.clause_index} {f.clause_heading}"))
        lines += _wrap(f"Why: {f.rationale}", inner, indent="         ", first="         ")
        lines += _wrap(f"- {f.evidence}", inner, indent="           ", first="         ", style=lambda t: s(t, "9;31"))
        if f.suggested_redline:
            lines += _wrap(f"+ {f.suggested_redline}", inner, indent="           ", first="         ",
                           style=lambda t: s(t, "32"))
        lines.append("")
    box(f"Risk Findings ({len(report.findings)})", lines[:-1] if lines else ["No playbook deviations found."])

    if report.missing_clauses:
        ml: list[str] = []
        for m in report.missing_clauses:
            tag = s(f"[{m.severity.upper():<6}]", "1;" + _SEV_COLOR[m.severity])
            ml.append(f"{tag} Missing {s.bold(m.clause_type.replace('_', ' '))}")
            ml += _wrap(f"Why: {m.rationale}", inner, indent="         ", first="         ")
            if m.suggested_text:
                ml += _wrap(f"+ {m.suggested_text}", inner, indent="           ", first="         ",
                            style=lambda t: s(t, "32"))
        box(f"Missing Clauses ({len(report.missing_clauses)})", ml)

    timing = "  ".join(f"{k}={v:.1f}ms" for k, v in report.node_timings_ms.items())
    box("Pipeline", _wrap(" -> ".join(report.graph_path), inner) + _wrap(timing, inner))
    out.append(s.dim("ContractGuard is a review aid, not legal advice."))
    return "\n".join(out)


def _bar(score: int, s: _Style, n: int = 20) -> str:
    filled = round(score / 100 * n)
    color = "31" if score >= 60 else "33" if score >= 15 else "32"
    return s("█" * filled, color) + s.dim("░" * (n - filled))


def _wrap(text: str, width: int, indent: str = "", first: str = "", style=None) -> list[str]:
    lines = textwrap.wrap(text, width=width, initial_indent=first, subsequent_indent=indent) or [""]
    if style:
        lines = [ln[: len(ln) - len(ln.lstrip())] + style(ln.lstrip()) for ln in lines]
    return lines


def _visible_len(text: str) -> int:
    return len(re.sub(r"\033\[[0-9;]*m", "", text))


# ------------------------------------------------------------------------------ HTML
_CSS = """
:root{--bg:#f7f7f5;--card:#fff;--ink:#1d1d1f;--mute:#6b6b70;--line:#e4e4e7;--high:#c0392b;--medium:#c87f0a;
--low:#2471a3;--ok:#1e8449;--del:#fdecea;--ins:#e8f6ee}
@media (prefers-color-scheme:dark){:root{--bg:#141416;--card:#1e1e22;--ink:#ececf1;--mute:#a0a0aa;--line:#2e2e35;
--del:#3a1f1d;--ins:#173325}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,-apple-system,
Segoe UI,Roboto,sans-serif}main{max-width:1040px;margin:0 auto;padding:32px 16px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:18px;margin:32px 0 12px}.mute{color:var(--mute)}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:18px 20px;margin-bottom:14px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}
.kpi .v{font-size:26px;font-weight:650}.kpi .l{color:var(--mute);font-size:13px}
.badge{display:inline-block;padding:2px 9px;border-radius:99px;font-size:12px;font-weight:600;color:#fff;
text-transform:uppercase;letter-spacing:.03em}.high{background:var(--high)}.medium{background:var(--medium)}
.low{background:var(--low)}.ok{background:var(--ok)}
.meter{height:10px;border-radius:5px;background:var(--line);overflow:hidden;margin-top:8px}
.meter>div{height:100%}table{width:100%;border-collapse:collapse;font-size:14px}
th,td{text-align:left;padding:7px 8px;border-bottom:1px solid var(--line);vertical-align:top}th{color:var(--mute);
font-weight:600}del{background:var(--del);text-decoration:line-through;display:block;padding:8px 10px;border-radius:6px}
ins{background:var(--ins);text-decoration:none;display:block;padding:8px 10px;border-radius:6px;margin-top:6px}
.finding h3{margin:0 0 4px;font-size:16px}code{font-size:12px;color:var(--mute)}
.table-wrap{overflow-x:auto}
"""


def render_html(report: ReviewReport) -> str:
    e = html.escape
    counts = report.severity_counts()
    meter_color = {"high": "var(--high)", "elevated": "var(--medium)", "moderate": "var(--medium)",
                   "low": "var(--ok)"}[report.risk_grade]
    parts = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width,initial-scale=1'>",
        f"<title>ContractGuard - {e(report.document_name)}</title><style>{_CSS}</style></head><body><main>",
        f"<h1>Contract review: {e(report.document_name)}</h1>",
        f"<div class='mute'>Type <b>{e(report.contract_type)}</b> &middot; reviewed as <b>{e(report.perspective)}</b>"
        f" &middot; playbook <b>{e(report.playbook_name)}</b>"
        f" &middot; {e(report.llm_mode)}</div>",
        "<p class='mute'>Review aid only, not legal advice.</p>",
        "<h2>Overview</h2><div class='grid'>",
        f"<div class='card kpi'><div class='v'>{report.risk_score}/100</div><div class='l'>Risk score "
        f"&middot; {e(report.risk_grade)}</div><div class='meter'><div style='width:{report.risk_score}%;"
        f"background:{meter_color}'></div></div></div>",
        *(f"<div class='card kpi'><div class='v'>{counts[k]}</div><div class='l'><span class='badge {k}'>{k}"
          f"</span> issues</div></div>" for k in ("high", "medium", "low")),
        f"<div class='card kpi'><div class='v'>{len(report.missing_clauses)}</div><div class='l'>Missing clauses"
        f"</div></div></div>",
        f"<div class='card'><p>{e(report.summary)}</p><ul>"
        + "".join(f"<li>{e(a)}</li>" for a in report.top_actions) + "</ul></div>",
        f"<h2>Risk findings ({len(report.findings)})</h2>",
    ]
    for f in report.findings:
        parts.append(
            f"<div class='card finding'><h3><span class='badge {f.severity}'>{f.severity}</span> {e(f.title)}</h3>"
            f"<div class='mute'>&sect;{f.clause_index} {e(f.clause_heading or '')} &middot; <code>{e(f.rule_id)}"
            f"</code></div><p>{e(f.rationale)}</p><del>{e(f.evidence)}</del>"
            + (f"<ins>{e(f.suggested_redline)}</ins>" if f.suggested_redline else "")
            + "</div>"
        )
    if not report.findings:
        parts.append("<div class='card'>No playbook deviations found.</div>")
    if report.missing_clauses:
        parts.append(f"<h2>Missing clauses ({len(report.missing_clauses)})</h2>")
        for m in report.missing_clauses:
            parts.append(
                f"<div class='card'><h3><span class='badge {m.severity}'>{m.severity}</span> "
                f"{e(m.clause_type.replace('_', ' ').title())}</h3><p>{e(m.rationale)}</p>"
                + (f"<ins>{e(m.suggested_text)}</ins>" if m.suggested_text else "") + "</div>"
            )
    parts.append(f"<h2>Clauses ({len(report.clauses)})</h2><div class='card table-wrap'><table>"
                 "<tr><th>#</th><th>Heading</th><th>Type</th><th>Confidence</th><th>Source</th></tr>")
    for c in report.clauses:
        parts.append(f"<tr><td>{c.index}</td><td>{e(c.heading)}</td><td>{e(c.clause_type)}</td>"
                     f"<td>{c.confidence:.2f}</td><td>{e(c.label_source)}</td></tr>")
    parts.append("</table></div><h2>Pipeline</h2><div class='card table-wrap'><table><tr><th>Node</th>"
                 "<th>Time (ms)</th></tr>")
    for node, ms in report.node_timings_ms.items():
        parts.append(f"<tr><td>{e(node)}</td><td>{ms:.2f}</td></tr>")
    parts.append("</table></div><p class='mute'>Generated by ContractGuard. Not legal advice.</p></main></body></html>")
    return "".join(parts)
