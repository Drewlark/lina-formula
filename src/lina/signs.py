"""Sign-level conventions: canonical names, C/V decomposition, numerals, logograms.

Linear A transliteration follows the standard practice of transcribing signs by
their Linear B values (Younger; GORILA numbering for ``*NNN`` signs).  Nothing in
this module asserts a phonetic value beyond that convention: signs whose value is
undetermined (``*301``, AB79 "ZU", ...) get no consonant/vowel content, so no
rule can accidentally treat them as ordinary syllabograms.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

_SUB = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")

# fraction glyphs -> ascii
_FRACTIONS = {
    "½": "1/2", "¼": "1/4", "¾": "3/4", "⅓": "1/3", "⅔": "2/3", "⅙": "1/6",
    "⅛": "1/8", "⅕": "1/5", "⅜": "3/8",
}
_SUPER = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")

CV_RE = re.compile(r"^(?P<C>NW|TW|DW|SW|PH|TH|KH|[BDGHJKMNPQRSTWZ]?)(?P<V>[AEIOU])(?P<idx>\d)?$")
NUMBERED_RE = re.compile(r"^\*\d+[A-Z]?[a-z]?$")
ABNUM_RE = re.compile(r"^A[B]?0*(\d+)$")

# AB79: transliterated "ZU" by convention only; value undetermined.
AB79_ALIASES = {"ZU", "AB79", "AB079", "A79", "A079", "*79"}
AB79 = "*79"

DEFAULT_LOGOGRAMS = {
    "OLE", "OLIV", "VIN", "GRA", "FIC", "CYP", "AROM", "VIR", "OVIS", "CAP",
    "SUS", "BOS", "HIDE", "TELA", "LANA", "VS", "MUL", "EQU", "HORD",
}

LAC_RE = re.compile(
    r"^(?:\.{2,}|…+|lac|LAC|\?|[-–—]{2,}|c?\.?\s*\d+\s*(?:signs?)?|\.{2,}\s*c\.?\s*\d+\s*signs?\s*\.{2,})$",
    re.I,
)

ALLOWED_DOTS = "̣"  # combining dot below: uncertain sign


@dataclass
class Sign:
    """One sign position in a word."""

    name: str                      # canonical name, upper case ('TA', 'PA3', '*301', '*79', '[…]')
    raw: str = ""
    C: str | None = None           # consonant series, e.g. 'T' ('' for pure vowels)
    V: str | None = None           # vowel, e.g. 'A'
    kind: str = "syllabogram"      # syllabogram | numbered | ligature | lacuna | unknown
    uncertain: bool = False        # dotted / damaged sign
    restored: bool = False         # editorially restored inside [ ]
    lac_size: int | None = None    # estimated number of lost signs (lacuna only)
    flags: list[str] = field(default_factory=list)

    @property
    def is_lac(self) -> bool:
        return self.kind == "lacuna"

    @property
    def is_cv(self) -> bool:
        return self.kind == "syllabogram" and self.V is not None

    def to_dict(self) -> dict:
        d = {"name": self.name}
        if self.raw and self.raw != self.name:
            d["raw"] = self.raw
        if self.uncertain:
            d["uncertain"] = True
        if self.restored:
            d["restored"] = True
        if self.flags:
            d["flags"] = list(self.flags)
        return d


LAC_NAME = "[…]"


def lacuna_sign(size: int | None = None, raw: str = "[lac]") -> Sign:
    return Sign(name=LAC_NAME, raw=raw, kind="lacuna", lac_size=size)


def normalize_text(s: str) -> str:
    """Unicode housekeeping applied to whole input before tokenizing."""
    s = unicodedata.normalize("NFC", s)
    s = s.replace("…", "...")
    for k, v in _FRACTIONS.items():
        s = s.replace(k, v)
    s = s.translate(_SUPER)
    s = s.replace("⁄", "/").replace("⁄", "/")
    return s


def strip_dots(part: str) -> tuple[str, bool]:
    """Remove combining dots below (uncertain-sign marks); return (clean, had_dot)."""
    d = unicodedata.normalize("NFD", part)
    had = ALLOWED_DOTS in d
    d = d.replace(ALLOWED_DOTS, "")
    return unicodedata.normalize("NFC", d), had


def canonical_sign_name(raw: str) -> str:
    """Canonical (upper-case, ascii-subscript) form of a sign name."""
    s = raw.strip().translate(_SUB).upper()
    s = s.replace("₃", "3")
    if s in AB79_ALIASES:
        return AB79
    m = re.match(r"^A0*(\d{3})$", s)   # A301 -> *301  (GORILA A-series numbering)
    if m:
        return "*" + m.group(1)
    return s


def make_sign(raw: str, *, uncertain: bool = False, restored: bool = False) -> Sign:
    clean, dotted = strip_dots(raw)
    name = canonical_sign_name(clean)
    sg = Sign(name=name, raw=raw, uncertain=uncertain or dotted, restored=restored)
    if name == AB79:
        sg.kind = "numbered"
        sg.flags.append("AB79")
        return sg
    m = CV_RE.match(name)
    if m:
        sg.C = m.group("C")
        sg.V = m.group("V")
        return sg
    if "+" in name:
        sg.kind = "ligature"
        return sg
    if NUMBERED_RE.match(name):
        sg.kind = "numbered"
        return sg
    sg.kind = "unknown"
    return sg


def is_numeral(tok: str) -> bool:
    t = tok.strip()
    return bool(re.fullmatch(r"\d+(?:[.,]\d+)?(?:/\d+)?|\d+\s*\d/\d|\.\d+|\d+/\d+", t))


def sign_key(signs: list[Sign]) -> str:
    """Hyphen-joined canonical key of a sign list (lacunae shown as '[…]')."""
    return "-".join(s.name for s in signs)
