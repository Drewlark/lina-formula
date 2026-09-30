"""Corpus access: the local SQLite database and its known quirks.

The database is *never* part of this repository (see .gitignore).  Its path is
resolved from, in order: an explicit argument / ``--db``, ``$LINA_DB``, a
``lina.local.toml`` (``db = "..."``) in the working directory or repo root.

Schema used (read-only)::

    tablets(id, site, findspot, category, doc_type, transcription, transcription_marked, ...)
    words(tablet_id, position, transliteration, ...)          # fallback only

Known quirks of the database, turned into warnings:

* it splits words at line breaks (KN Za 10, IO Za 16, IO Za 12, PK Za 11);
* it stores undivided inscriptions as ONE "word" (PO Zc 1, ...);
* "ZU" in it is AB79 (*79), whose phonetic value is undetermined.
"""
from __future__ import annotations

import os
import re
import sqlite3
import tomllib
from dataclasses import dataclass
from pathlib import Path

from .model import DocInfo, Token, Warn
from .parse import parse_text
from .signs import AB79, DEFAULT_LOGOGRAMS, make_sign

# Known split-at-line-break cases: doc -> [(left fragment, right fragment)]
LINEBREAK_SPLITS = {
    "KNZa10": [("JA-SA-SA-RA-MA", "NA")],
    "IOZa16": [("JA-SA-SA-RA", "ME")],
    "IOZa12": [("JA-SA", "SA-RA-ME")],
    "PKZa11": [("A", "SA-SA-RA-ME")],
}
# Known undivided inscriptions stored as a single "word".
UNDIVIDED_KNOWN = {"POZc1", "KNZf13", "KO(?)Zf2"}
UNDIVIDED_PROBABLE = {"PEZb3", "ZAWc2"}

DIVIDER_GLYPHS = "\U00010101\U00010100"
EXCLUDE_DOC_TYPES = {"sealing"}


def norm_id(s: str) -> str:
    return re.sub(r"[\s_.\-]+", "", s).upper()


def resolve_db_path(explicit: str | os.PathLike | None = None) -> Path | None:
    if explicit:
        return Path(explicit).expanduser()
    env = os.environ.get("LINA_DB")
    if env:
        return Path(env).expanduser()
    from .systems import repo_root
    for base in (Path.cwd(), repo_root()):
        cfg = base / "lina.local.toml"
        if cfg.exists():
            try:
                d = tomllib.loads(cfg.read_text())
                if d.get("db"):
                    return Path(d["db"]).expanduser()
            except Exception:  # noqa: BLE001
                pass
    return None


def repair_linebreaks(tokens: list[Token], doc_id: str | None, known_words: set[str] | None = None,
                      repair: bool = True) -> tuple[list[Token], list[Warn]]:
    """Detect (and optionally rejoin) words split at line breaks.

    A break is joined when the doc is a known quirk and the fragments match the
    registry, or when the joined form is a known word (``known_words``).
    """
    warns: list[Warn] = []
    known_words = known_words or set()
    nid = norm_id(doc_id) if doc_id else None
    registry = {norm_id(k): v for k, v in LINEBREAK_SPLITS.items()}
    pairs = registry.get(nid or "", [])
    out: list[Token] = []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if (t.kind == "word" and t.line_end and i + 1 < len(tokens) and tokens[i + 1].kind == "word"
                and tokens[i + 1].line_start and not t.signs[-1].is_lac and not tokens[i + 1].signs[0].is_lac):
            nxt = tokens[i + 1]
            joined_key = t.key + "-" + nxt.key
            in_registry = (t.key, nxt.key) in pairs
            in_known = joined_key in known_words
            if in_registry or in_known:
                if repair:
                    merged = Token(kind="word", raw=t.raw + "/" + nxt.raw, signs=t.signs + nxt.signs, index=t.index,
                                   line=t.line, line_start=t.line_start, line_end=nxt.line_end,
                                   open_left=t.open_left, open_right=nxt.open_right,
                                   joined_from=[t.key, nxt.key])
                    out.append(merged)
                    warns.append(Warn("LINEBREAK_SPLIT_REPAIRED",
                                      f"the database splits words at line breaks: rejoined {t.key} / {nxt.key} as {joined_key}"
                                      + (" (known quirk of this document)" if in_registry else " (joined form is a known word)"),
                                      "warn", merged.index))
                    i += 2
                    continue
                warns.append(Warn("LINEBREAK_SPLIT", f"{t.key} / {nxt.key} is probably one word split at a line break "
                                  f"({joined_key}); repair disabled", "warn", t.index))
        out.append(t)
        i += 1
    if nid in registry and not any(w.code.startswith("LINEBREAK") for w in warns):
        warns.append(Warn("LINEBREAK_QUIRK", f"{doc_id} is a known line-break-split document but no split was detected", "info"))
    for k, tk in enumerate(out):
        tk.index = k
    return out, warns


def doc_warnings(doc: DocInfo, tokens: list[Token]) -> list[Warn]:
    warns: list[Warn] = []
    words = [t for t in tokens if t.kind == "word"]
    nid = norm_id(doc.id)
    known = {norm_id(x) for x in UNDIVIDED_KNOWN}
    prob = {norm_id(x) for x in UNDIVIDED_PROBABLE}
    ndiv = sum((doc.glyphs or "").count(ch) for ch in DIVIDER_GLYPHS)
    single = len(words) == 1 and len(words[0].signs) >= 7
    if nid in known or (single and ndiv <= 1) or nid in prob:
        for w in words:
            w.undivided = True
        why = "known undivided inscription" if nid in known else (
            "probably undivided (single string, no internal word dividers in the glyph transcription)")
        warns.append(Warn("UNDIVIDED", f"{doc.id}: the database stores this undivided inscription as one 'word' "
                          f"({why}); internal word boundaries are unknown, so prefix/suffix-edge claims are unreliable "
                          f"and the string is excluded from corpus attestation", "warn"))
    return warns


class Corpus:
    def __init__(self, path: str | os.PathLike):
        self.path = Path(path).expanduser()
        if not self.path.exists():
            raise FileNotFoundError(f"corpus database not found: {self.path}")
        self._con = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
        self._con.row_factory = sqlite3.Row
        self._ids: dict[str, str] | None = None
        self._index: dict[str, set[str]] | None = None
        self._lig: dict[str, set[str]] = {}
        self.logograms = set(DEFAULT_LOGOGRAMS)

    # ---- documents -----------------------------------------------------------
    def _load_ids(self):
        if self._ids is None:
            self._ids = {norm_id(r[0]): r[0] for r in self._con.execute("select id from tablets")}
        return self._ids

    def resolve(self, doc: str) -> str | None:
        return self._load_ids().get(norm_id(doc))

    def get_doc(self, doc: str) -> DocInfo:
        rid = self.resolve(doc)
        if rid is None:
            raise KeyError(f"document {doc!r} not found in {self.path.name}")
        r = self._con.execute("select * from tablets where id=?", (rid,)).fetchone()
        text = r["transcription_marked"]
        if not text:
            rows = self._con.execute("select transliteration from words where tablet_id=? order by position", (rid,)).fetchall()
            text = " ".join(x[0] for x in rows)
        return DocInfo(id=rid, site=r["site"], category=r["category"], doc_type=r["doc_type"],
                       findspot=r["findspot"], text=text or "", glyphs=r["transcription"], source="db")

    def doc_ids(self) -> list[str]:
        return sorted(self._load_ids().values())

    def libation_docs(self) -> list[str]:
        return [r[0] for r in self._con.execute(
            "select id from tablets where category like '%Libation Formula%' order by id")]

    # ---- attestation index ---------------------------------------------------------
    def _build(self):
        if self._index is not None:
            return
        idx: dict[str, set[str]] = {}
        for r in self._con.execute("select id, doc_type, transcription, transcription_marked from tablets"):
            if (r["doc_type"] or "") in EXCLUDE_DOC_TYPES or not r["transcription_marked"]:
                continue
            doc = DocInfo(id=r["id"], glyphs=r["transcription"], text=r["transcription_marked"])
            toks, _ = parse_text(r["transcription_marked"], self.logograms)
            toks, _ = repair_linebreaks(toks, r["id"], set(), True)
            dw = doc_warnings(doc, toks)
            undiv = any(w.code == "UNDIVIDED" for w in dw)
            nid = norm_id(r["id"])
            lb_doc = nid in {norm_id(k) for k in LINEBREAK_SPLITS}
            for t in toks:
                if t.kind == "word" and len(t.signs) == 1 and t.signs[0].kind == "ligature" and t.signs[0].name.count("+") == 1:
                    # a ligature of two signs on its own (e.g. nodule HT Wa 1022 I+*301): evidence that the pair is a word
                    self._lig.setdefault(t.signs[0].name.replace("+", "-"), set()).add(r["id"])
                    continue
                if t.kind != "word" or t.has_lacuna or undiv:
                    continue
                if lb_doc and (t.line_start or t.line_end) and not t.joined_from:
                    continue        # fragment at a line edge of a known quirk document
                idx.setdefault(t.key, set()).add(r["id"])
        self._index = idx

    def attested(self, key: str, exclude_doc: str | None = None, limit: int | None = None) -> list[str]:
        self._build()
        docs = self._index.get(key, set())   # type: ignore[union-attr]
        lig = self._lig.get(key, set())
        if exclude_doc:
            docs = {d for d in docs if norm_id(d) != norm_id(exclude_doc)}
            lig = {d for d in lig if norm_id(d) != norm_id(exclude_doc)}
        out = sorted(docs) + sorted(f"{d} (ligature)" for d in lig)
        return out[:limit] if limit else out

    def paradigm(self, stem: list[str], edge: str, exclude_doc: str | None = None) -> list[str]:
        """Words sharing ``stem`` (>=3 signs) with a different 1-2 sign affix at ``edge``."""
        self._build()
        pre = "-".join(stem)
        out = []
        for key, docs in self._index.items():   # type: ignore[union-attr]
            parts = key.split("-")
            k = len(stem)
            if edge == "suffix" and parts[:k] == stem and 1 <= len(parts) - k <= 2:
                pass
            elif edge == "prefix" and parts[-k:] == stem and 1 <= len(parts) - k <= 2:
                pass
            else:
                continue
            if exclude_doc and docs <= {d for d in docs if norm_id(d) == norm_id(exclude_doc)}:
                continue
            out.append(key)
        return sorted(out)

    def word_types(self) -> int:
        self._build()
        return len(self._index)   # type: ignore[arg-type]
