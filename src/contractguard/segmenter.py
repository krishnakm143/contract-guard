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
import unicodedata
from dataclasses import dataclass

_ROMAN = r"[IVXLC]{1,6}"
# Enumerators seen in real contracts besides "1.": "A." / "(b)" / "III." / "§ 4" / "1.1.1".
_ALT_ENUM = rf"(?:\((?:[a-z]{{1,2}}|\d{{1,2}}|[ivx]{{1,5}})\)|[A-Z]\.|{_ROMAN}\.|\u00a7\s*\d{{1,3}}(?:\.\d{{1,3}})*\.?)"
# "1. DEFINITIONS" / "1) Term" / "Section 4 - Fees" / "ARTICLE IV. TERM" / "4. Fees and Payment." / "§ 4 Fees"
TOP_HEADING = re.compile(
    rf"^\s*(?:(?:section|article|clause)\s+(?P<word_num>\d+|{_ROMAN})\b\s*[.:)\-\u2013\u2014]?\s*"
    rf"|(?P<num>\d{{1,2}})[.)]\s+|(?P<alt_num>{_ALT_ENUM})\s+)(?P<title>[A-Z][^\n]{{0,80}}?)\s*$",
    re.IGNORECASE,
)
# Run-in numbered heading on the same line as body text: "4. Fees and Payment. Customer shall ..."
RUN_IN_TOP = re.compile(
    rf"^\s*(?P<num>\d{{1,2}}\.|{_ALT_ENUM})\s+(?P<title>[A-Z][A-Za-z ,&'/\-]{{2,60}}?)\.\s+(?P<body>\S.*)$"
)
# Sub-section with its own heading: "12.3 Governing Law. This Agreement ..." (up to 4 levels: "1.2.3.4")
SUB_HEADING = re.compile(
    r"^\s*(?P<num>\d{1,3}(?:\.\d{1,3}){1,3})\.?\s+(?P<title>[A-Z][A-Za-z ,&'/\-]{2,60}?)\.\s+(?P<body>\S.*)$"
)
# Characters that are invisible or reorder text when rendered. They can hide words from a human
# reviewer ("Trojan Source"-style bidi overrides) or split a keyword so a playbook regex misses it
# ("in<ZWSP>demnify"), so they are removed before anything else looks at the text.
_INVISIBLE = re.compile("[\u00ad\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff]")
_ANSI = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])")
_CONTROL = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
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


def normalize_text(text: str) -> str:
    """Canonicalise contract text before review.

    NFKC folds compatibility forms (full-width digits, ligatures), invisible / bidi-control
    characters are dropped, other control characters (including ANSI escapes) become spaces,
    and line endings are unified. Visible wording is never changed.
    """
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _INVISIBLE.sub("", _ANSI.sub("", text))
    return _CONTROL.sub(" ", text.replace("\t", " "))


def has_content(text: str) -> bool:
    """True if ``text`` contains at least one letter or digit."""
    return any(ch.isalnum() for ch in text)


_SENTENCE = re.compile(r"[^.!?;\n]+(?:[.!?;]+|$)")
_ABBREVIATION = re.compile(r"\b(?:Inc|Ltd|Co|Corp|LLC|L\.L\.C|No|Nos|e\.g|i\.e|etc|vs|Mr|Ms|Mrs|Dr|St|U\.S)\.$")


def _sentences(text: str) -> list[str]:
    out: list[str] = []
    for piece in (m.group().strip() for m in _SENTENCE.finditer(" ".join(text.split()))):
        if not piece:
            continue
        if out and _ABBREVIATION.search(out[-1]):
            out[-1] += " " + piece  # "Northwind Analytics, Inc. (the Provider)" is one sentence
        else:
            out.append(piece)
    return out


def _split_unstructured(text: str, min_chars: int) -> list[Segment]:
    """Fallback for contracts with no recognisable headings: paragraphs, else sentences.

    Without this, a heading-less contract becomes one "Preamble" segment that is classified
    as boilerplate, and every risk in it is silently missed.
    """
    blocks = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    # a stand-alone title line ("MASTER SERVICES AGREEMENT") is not a clause
    paragraphs = [" ".join(p.split()) for p in blocks if not CAPS_HEADING.match(p)]
    if len(paragraphs) < 2:
        paragraphs = _sentences(" ".join(paragraphs))
    segments: list[Segment] = []
    for para in paragraphs:
        if segments and (len(para) < min_chars or not has_content(para)):
            segments[-1].text += " " + para
            continue
        segments.append(Segment(index=len(segments), heading=f"Paragraph {len(segments) + 1}", text=para))
    return segments


def _clean_title(title: str) -> str:
    title = title.strip().rstrip(".:").strip()
    return title.title() if title.isupper() else title


def segment(text: str, min_chars: int = 25) -> list[Segment]:
    """Split ``text`` into clause segments.

    Returns an empty list only when ``text`` has no letters or digits at all.
    """
    text = normalize_text(text)
    lines = text.split("\n")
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
            current = [m.group("num").rstrip("."), _clean_title(m.group("title")), [m.group("body")]]
        elif m_top and len(stripped) <= 90 and not stripped.endswith((",", ";")):
            flush()
            num = (m_top.group("num") or m_top.group("word_num") or m_top.group("alt_num")).rstrip(".")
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
        if len(body) < min_chars and segments and number is None:
            # a short unnumbered fragment belongs to the clause above; a short *numbered* clause
            # ("2. Governing Law. Laws of France govern.") is a real clause and must stay separate
            segments[-1].text += " " + body
            continue
        segments.append(Segment(index=len(segments), heading=heading, text=body, number=number))
    if not has_content(text):
        return []
    # No numbered heading anywhere and at most one block: the document has no usable structure.
    if len(segments) <= 1 and not any(seg.number for seg in segments):
        fallback = _split_unstructured(text, min_chars)
        if len(fallback) > 1:
            return fallback
    if not segments:
        segments.append(Segment(index=0, heading="Contract", text=" ".join(text.split())))
    return segments
