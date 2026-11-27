"""Heading- and numbering-aware contract segmentation.

Contracts are semi-structured: top-level sections ("7. CONFIDENTIALITY", "Section 7 -
Confidentiality", "ARTICLE VII"), sub-sections with their own run-in headings
("12.3 Governing Law. This Agreement ..."), and an unnumbered preamble. We split on
top-level headings and additionally on sub-sections that carry their own heading, since
"Miscellaneous" sections routinely bundle governing law, assignment and notices -
each of which must be classified and risk-scored on its own.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_ROMAN = r"[IVXLC]{1,6}"
# "1. DEFINITIONS" / "1) Term" / "Section 4 - Fees" / "ARTICLE IV. TERM" / "4. Fees and Payment."
TOP_HEADING = re.compile(
    rf"^\s*(?:(?:section|article|clause)\s+(?P<word_num>\d+|{_ROMAN})\b\s*[.:)\-\u2013\u2014]?\s*"
    rf"|(?P<num>\d{{1,2}})[.)]\s+)(?P<title>[A-Z][^\n]{{0,80}}?)\s*$",
    re.IGNORECASE,
)
# Run-in numbered heading on the same line as body text: "4. Fees and Payment. Customer shall ..."
RUN_IN_TOP = re.compile(r"^\s*(?P<num>\d{1,2})\.\s+(?P<title>[A-Z][A-Za-z ,&'/\-]{2,60}?)\.\s+(?P<body>\S.*)$")
# Sub-section with its own heading: "12.3 Governing Law. This Agreement ..."
SUB_HEADING = re.compile(
    r"^\s*(?P<num>\d{1,2}\.\d{1,2})\.?\s+(?P<title>[A-Z][A-Za-z ,&'/\-]{2,60}?)\.\s+(?P<body>\S.*)$"
)
# Stand-alone ALL CAPS heading line: "CONFIDENTIALITY" / "LIMITATION OF LIABILITY"
CAPS_HEADING = re.compile(r"^\s*(?P<title>[A-Z][A-Z &,'/\-]{3,60})\s*$")


@dataclass
class Segment:
    index: int
    heading: str
    text: str
    number: str | None = None

    @property
    def full_text(self) -> str:
        return f"{self.heading}. {self.text}" if self.heading else self.text


def _clean_title(title: str) -> str:
    title = title.strip().rstrip(".:").strip()
    return title.title() if title.isupper() else title


def segment(text: str, min_chars: int = 25) -> list[Segment]:
    """Split ``text`` into clause segments. Never returns an empty list for non-empty input."""
    lines = text.replace("\r\n", "\n").split("\n")
    raw: list[list] = []  # [number, heading, body_lines]
    current = [None, "Preamble", []]

    def flush() -> None:
        body = " ".join(" ".join(current[2]).split())
        if body or current[1] != "Preamble":
            raw.append([current[0], current[1], body])

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        m_sub = SUB_HEADING.match(stripped)
        m_run = RUN_IN_TOP.match(stripped) if not m_sub else None
        m_top = TOP_HEADING.match(stripped) if not (m_sub or m_run) else None
        m_caps = (
            CAPS_HEADING.match(stripped)
            if not (m_sub or m_run or m_top) and len(stripped.split()) <= 8
            else None
        )
        if m_sub or m_run:
            m = m_sub or m_run
            flush()
            current = [m.group("num"), _clean_title(m.group("title")), [m.group("body")]]
        elif m_top and len(stripped) <= 90 and not stripped.endswith((",", ";")):
            flush()
            num = m_top.group("num") or m_top.group("word_num")
            current = [num, _clean_title(m_top.group("title")), []]
        elif m_caps:
            flush()
            current = [None, _clean_title(m_caps.group("title")), []]
        else:
            current[2].append(stripped)
    flush()

    segments: list[Segment] = []
    for number, heading, body in raw:
        if not body:
            continue  # heading immediately followed by sub-sections: children carry the text
        if len(body) < min_chars and segments:
            segments[-1].text += " " + body
            continue
        segments.append(Segment(index=len(segments), heading=heading, text=body, number=number))
    if not segments and text.strip():
        segments.append(Segment(index=0, heading="Contract", text=" ".join(text.split())))
    return segments
