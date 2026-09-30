"""Plain data classes shared across the analyzer (JSON-serialisable via to_dict)."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any

from .signs import Sign, sign_key


@dataclass
class Warn:
    """A warning / notice produced by the tool (not by a scholarly system)."""

    code: str
    message: str
    level: str = "warn"           # info | warn | error
    where: int | None = None      # token/word index if local
    source: str = "lina-core"
    citation: dict | None = None

    def to_dict(self) -> dict:
        d = {"code": self.code, "level": self.level, "message": self.message, "source": self.source}
        if self.where is not None:
            d["word"] = self.where
        if self.citation:
            d["citation"] = self.citation
        return d


@dataclass
class Token:
    kind: str                       # word | logogram | numeral | lacuna | other
    raw: str
    signs: list[Sign] = field(default_factory=list)
    index: int = 0
    line: int = 0
    line_start: bool = False
    line_end: bool = False
    open_left: bool = False
    open_right: bool = False
    glued: bool = False             # logogram written without divider after a word
    joined_from: list[str] = field(default_factory=list)   # line-break repair
    undivided: bool = False

    @property
    def key(self) -> str:
        return sign_key(self.signs) if self.signs else self.raw

    @property
    def has_lacuna(self) -> bool:
        return any(s.is_lac for s in self.signs)

    @property
    def visible_signs(self) -> list[Sign]:
        return [s for s in self.signs if not s.is_lac]

    def to_dict(self) -> dict:
        d: dict[str, Any] = {"index": self.index, "kind": self.kind, "raw": self.raw, "line": self.line}
        if self.signs:
            d["signs"] = [s.to_dict() for s in self.signs]
            d["key"] = self.key
        for f in ("open_left", "open_right", "glued", "undivided"):
            if getattr(self, f):
                d[f] = True
        if self.joined_from:
            d["joined_from"] = self.joined_from
        return d


@dataclass
class DocInfo:
    id: str
    site: str | None = None
    category: str | None = None
    doc_type: str | None = None
    findspot: str | None = None
    text: str = ""
    glyphs: str | None = None
    source: str = "db"

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v not in (None, "") and k != "glyphs"}
