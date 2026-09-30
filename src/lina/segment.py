"""Segmentation engine.

For each word, enumerate candidate segmentations into ``prefix* core suffix*``
(core = root/stem entry, or unanalysed residue, optionally with one infix)
using the morpheme inventories of the enabled systems.  Boundaries may fall
*inside* CV signs (a consonant-only atom ``T*`` donates its vowel to the next
morpheme, which spells it ``^I``), and systems may declare respelling
equivalences (ME ~ MA-I, *301 ~ MA-WA ...).

Guarantee: a candidate never contains two claims that the compatibility graph
declares mutually exclusive; incompatible readings become *separate* candidates
and are listed in ``WordSegmentation.conflicts``.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

from .conflicts import CompatGraph, Exclusion
from .model import Token
from .signs import Sign
from .spelling import Equivalence, Spelling, context_ok, expand, match_spelling
from .systems import Entry, format_citation

MAX_SIGNS = 12
MAX_PARSES = 4000
MAX_CANDIDATES = 60


@dataclass
class Piece:
    start: int
    end: int                       # exclusive end in *whole signs consumed*
    role: str                      # prefix | suffix | infix | root | word | residue
    entries: list[Entry]
    parts: list[tuple[int, str]]
    half_start: bool = False       # begins with a vowel donated by the previous sign
    half_end: bool = False         # ends with the consonant part of the last sign
    spelled: dict = field(default_factory=dict)   # claim -> (spelling str, via)

    def key(self) -> tuple:
        return (self.start, self.end, self.role, tuple(sorted(e.claim for e in self.entries)),
                tuple(self.parts))


@dataclass
class Value:
    """One proposal (from one system) for a segment or word."""

    entry: Entry
    spelling: str = ""
    via: str | None = None

    def to_dict(self) -> dict:
        e = self.entry
        d = {
            "system": e.system, "entry": e.id, "claim": e.claim, "form": e.form,
            "position": e.position, "category": e.category, "gloss": e.gloss,
            "function": e.function, "status": e.status,
            "citation": e.citation, "citation_text": format_citation(e.citation),
        }
        if e.confidence:
            d["confidence"] = e.confidence
        if e.examples:
            d["examples"] = e.examples
        if e.notes:
            d["notes"] = e.notes
        if e.claude_tag:
            d["claude_tag"] = True
        if self.spelling:
            d["spelled_as"] = self.spelling
        if self.via:
            d["via_equivalence"] = self.via
        return d


@dataclass
class Segment:
    role: str
    span: tuple[int, int]
    signs: list[dict]
    text: str
    values: list[Value] = field(default_factory=list)
    half_start: bool = False
    half_end: bool = False

    @property
    def label(self) -> str:
        if self.values:
            forms = []
            for v in self.values:
                if v.entry.form not in forms:
                    forms.append(v.entry.form)
            return " / ".join(forms)
        return self.text

    def to_dict(self) -> dict:
        d = {"role": self.role, "span": list(self.span), "signs": self.signs, "text": self.text,
             "values": [v.to_dict() for v in self.values]}
        if self.half_start:
            d["starts_inside_sign"] = True
        if self.half_end:
            d["ends_inside_sign"] = True
        return d


@dataclass
class Candidate:
    id: str
    segments: list[Segment]
    category: str | None
    claims: list[str]
    word_values: list[Value] = field(default_factory=list)
    score: float = 0.0
    score_parts: dict = field(default_factory=dict)
    attestation: dict | None = None
    notes: list[str] = field(default_factory=list)
    cuts: int = 0
    rank: int = 0

    def systems(self) -> list[str]:
        s = []
        for seg in self.segments:
            for v in seg.values:
                if v.entry.system not in s:
                    s.append(v.entry.system)
        for v in self.word_values:
            if v.entry.system not in s:
                s.append(v.entry.system)
        return s

    def to_dict(self) -> dict:
        d = {
            "id": self.id, "rank": self.rank, "category": self.category,
            "score": round(self.score, 3), "score_parts": {k: round(v, 3) for k, v in self.score_parts.items()},
            "systems": self.systems(), "claims": self.claims,
            "segmentation": " + ".join(s.label for s in self.segments),
            "segments": [s.to_dict() for s in self.segments],
            "word_values": [v.to_dict() for v in self.word_values],
        }
        if self.attestation is not None:
            d["attestation"] = self.attestation
        if self.notes:
            d["notes"] = self.notes
        return d


@dataclass
class WordConflict:
    kind: str                       # claim | atomic-vs-segmentation | alternatives
    a: str
    b: str
    reason: str
    basis: str
    citation: dict | None
    resolution: str = "separate candidates"
    detail: str = ""

    def to_dict(self) -> dict:
        d = {"kind": self.kind, "a": self.a, "b": self.b, "reason": self.reason, "basis": self.basis,
             "resolution": self.resolution}
        if self.detail:
            d["detail"] = self.detail
        if self.citation:
            d["citation"] = self.citation
            d["citation_text"] = format_citation(self.citation)
        return d


@dataclass
class WordSegmentation:
    token: Token
    candidates: list[Candidate]
    word_values: list[Value]
    conflicts: list[WordConflict]
    skipped: str | None = None


ROLE_GROUP = {"prefix": "prefix", "proclitic": "prefix", "suffix": "suffix", "enclitic": "suffix",
              "infix": "infix", "root": "core", "stem": "core", "word": "word"}


class Segmenter:
    def __init__(self, entries: list[Entry], equivalences: list[Equivalence], graph: CompatGraph,
                 corpus=None, weights: dict | None = None):
        self.entries = entries
        self.graph = graph
        self.corpus = corpus
        self.weights = {"corpus": 2.0, "tier": 0.6, "coverage": 0.4, "unsupported_cut": 0.15,
                        "slot_match": 0.4, "slot_mismatch": 0.4}
        if weights:
            self.weights.update(weights)
        self.groups: dict[str, list[tuple[Entry, Spelling]]] = {"prefix": [], "suffix": [], "infix": [], "core": [], "word": []}
        for e in entries:
            g = ROLE_GROUP[e.position]
            for sp in expand(e.spellings, equivalences):
                self.groups[g].append((e, sp))
        self.carry_vowels = {sp.atoms[0].vowel for g in ("suffix", "infix")
                             for (_, sp) in self.groups[g] if sp.leading_carry}
        self.categories = sorted({e.category for e in entries if e.category not in ("any", "particle")})

    # ---- piece matching ---------------------------------------------------
    def _match(self, group: str, signs: list[Sign], i: int, pend, allowed) -> list[Piece]:
        n = len(signs)
        found: dict[tuple, Piece] = {}
        for e, sp in self.groups[group]:
            if not allowed(e):
                continue
            r = match_spelling(sp, signs, i, pend)
            if r is None:
                continue
            j, pend2, parts = r
            if not context_ok(sp, i, j, pend2, n):
                continue
            k = (j, pend2, tuple(parts))
            role = {"prefix": "prefix", "suffix": "suffix", "infix": "infix", "core": "root", "word": "word"}[group]
            pc = found.get(k)
            if pc is None:
                pc = Piece(start=i, end=j, role=role, entries=[], parts=list(parts),
                           half_start=(pend is not None), half_end=(pend2 is not None))
                pc._pend_out = pend2  # type: ignore[attr-defined]
                found[k] = pc
            if e not in pc.entries:
                pc.entries.append(e)
                pc.spelled[e.claim] = (str(sp), sp.via)
        return list(found.values())

    def _stem_options(self, signs, i, pend, allowed, prev=None):
        n = len(signs)
        opts = []
        roots = self._match("core", signs, i, pend, allowed)
        rooted = {(p.end, p._pend_out) for p in roots}  # type: ignore[attr-defined]
        opts += roots
        starts_half = pend is not None
        if starts_half and not (prev is not None and any(x.raw.get("carry_to_stem") for x in prev.entries)):
            return opts          # a donated vowel may only go to a morpheme that spells it (^V), not to bare residue
        lo = i if starts_half else i + 1
        for e in range(lo, n + 1):
            if (e, None) not in rooted:
                pc = Piece(i, e, "residue", [], [(k, "whole") for k in range(i, e)], half_start=starts_half)
                if starts_half:
                    pc.parts = [(pend[1], "V")] + pc.parts
                pc._pend_out = None  # type: ignore[attr-defined]
                opts.append(pc)
            if e < n and signs[e].is_cv and signs[e].C and signs[e].V in self.carry_vowels and not signs[e].is_lac:
                pc = Piece(i, e + 1, "residue", [], [(k, "whole") for k in range(i, e)] + [(e, "C")],
                           half_start=starts_half, half_end=True)
                if starts_half:
                    pc.parts = [(pend[1], "V")] + pc.parts
                pc._pend_out = (signs[e].V, e)  # type: ignore[attr-defined]
                opts.append(pc)
        return opts

    # ---- parse enumeration --------------------------------------------------
    def enumerate_parses(self, signs: list[Sign], cat: str | None):
        n = len(signs)
        allowed = lambda e: e.category in ("any", "particle") or (cat is not None and e.category == cat)  # noqa: E731
        out: list[list[Piece]] = []

        def rec_suf(i, pend, pieces):
            if len(out) > MAX_PARSES:
                return
            if i == n and pend is None:
                out.append(pieces)
                return
            if i > n or (i == n and pend is None):
                return
            for pc in self._match("suffix", signs, i, pend, allowed):
                rec_suf(pc.end, pc._pend_out, pieces + [pc])  # type: ignore[attr-defined]

        def rec_core(i, pend, pieces):
            for st in self._stem_options(signs, i, pend, allowed, pieces[-1] if pieces else None):
                rec_suf(st.end, st._pend_out, pieces + [st])  # type: ignore[attr-defined]
                if st.end < n or st._pend_out is not None:  # type: ignore[attr-defined]
                    for ix in self._match("infix", signs, st.end, st._pend_out, allowed):  # type: ignore[attr-defined]
                        for st2 in self._stem_options(signs, ix.end, ix._pend_out, allowed, ix):  # type: ignore[attr-defined]
                            rec_suf(st2.end, st2._pend_out, pieces + [st, ix, st2])  # type: ignore[attr-defined]

        def rec_pre(i, pend, pieces):
            rec_core(i, pend, pieces)
            if len(out) > MAX_PARSES:
                return
            if i < n or pend is not None:
                for pc in self._match("prefix", signs, i, pend, allowed):
                    rec_pre(pc.end, pc._pend_out, pieces + [pc])  # type: ignore[attr-defined]

        rec_pre(0, None, [])
        # whole-word atomic lexemes
        for pc in self._match("word", signs, 0, None, lambda e: e.atomic and (e.category in ("any", "particle") or cat is None or e.category == cat)):
            if pc.end == n and pc._pend_out is None:  # type: ignore[attr-defined]
                out.append([pc])
        return out

    # ---- constraint filtering -------------------------------------------------
    @staticmethod
    def _stem_key(signs: list[Sign], pieces: list[Piece]) -> str:
        toks = []
        for p in pieces:
            if p.role in ("prefix", "suffix", "infix"):
                continue
            for (k, part) in p.parts:
                nm = signs[k].name
                if part == "C":
                    nm = signs[k].C + "*"
                elif part == "V":
                    nm = signs[k].V
                toks.append(nm)
        return "-".join(toks)

    def _filter(self, signs, pieces: list[Piece], word_key: str) -> list[Piece] | None:
        stem = self._stem_key(signs, pieces)
        new: list[Piece] = []
        for idx, p in enumerate(pieces):
            if p.role == "residue":
                new.append(p)
                continue
            keep = []
            prev = new[-1] if new else None
            for e in p.entries:
                if e.stem_regex and not e.stem_regex.search(stem):
                    continue
                if e.word_regex and not e.word_regex.search(word_key):
                    continue
                if e.after:
                    if not prev or not any((x.id in e.after or x.claim in e.after) for x in prev.entries):
                        continue
                keep.append(e)
            if not keep:
                return None
            q = Piece(p.start, p.end, p.role, keep, p.parts, p.half_start, p.half_end,
                      {c: v for c, v in p.spelled.items() if any(c == k.claim for k in keep)})
            new.append(q)
        return new

    # ---- selections (compatible viewpoints) ---------------------------------------
    def _selections(self, pieces: list[Piece]):
        """Yield (selection: {piece_idx: [entries]}, conflicts_found)."""
        items = [(pi, e) for pi, p in enumerate(pieces) for e in p.entries]
        if not items:
            yield {}, []
            return
        n = len(items)
        conflict = [[None] * n for _ in range(n)]
        found: list[tuple[Entry, Entry, Exclusion]] = []
        for a in range(n):
            for b in range(a + 1, n):
                ex = self.graph.between(items[a][1].claim, items[b][1].claim)
                if ex:
                    conflict[a][b] = conflict[b][a] = ex
                    found.append((items[a][1], items[b][1], ex))
        if not found:
            sel: dict[int, list[Entry]] = {}
            for pi, e in items:
                sel.setdefault(pi, []).append(e)
            yield sel, []
            return
        # maximal independent sets
        sets: list[list[int]] = []

        def rec(k, cur):
            if k == n:
                if not any(set(cur) < set(s) for s in sets):
                    sets.append(list(cur))
                return
            if all(conflict[k][c] is None for c in cur):
                rec(k + 1, cur + [k])
            rec(k + 1, cur)
        rec(0, [])
        maximal = [s for s in sets if not any(set(s) < set(o) for o in sets)]
        piece_idx = {pi for pi, _ in items}
        for s in maximal:
            sel = {}
            for k in s:
                pi, e = items[k]
                sel.setdefault(pi, []).append(e)
            if set(sel) != piece_idx:
                continue           # a piece would be left without any value: that is a different parse, enumerated separately
            yield sel, found

    # ---- word-level values --------------------------------------------------------
    def _word_values(self, signs: list[Sign], cat_ok=lambda e: True) -> list[Value]:
        vals = []
        n = len(signs)
        for e, sp in self.groups["word"]:
            if e.atomic:
                continue
            r = match_spelling(sp, signs, 0, None)
            if r and r[0] == n and r[1] is None and context_ok(sp, 0, n, None, n):
                if not any(v.entry is e for v in vals):
                    vals.append(Value(e, str(sp), sp.via))
        return vals

    # ---- main ------------------------------------------------------------------------
    def segment(self, token: Token, doc_id: str | None = None) -> WordSegmentation:
        signs = token.signs
        n = len(signs)
        conflicts: list[WordConflict] = []
        wvals = self._word_values(signs)
        if n > MAX_SIGNS:
            base = self._baseline(token, wvals)
            return WordSegmentation(token, [base], wvals, conflicts,
                                    skipped=f"{n} signs: too long to enumerate segmentations (undivided string?)")
        cands: list[Candidate] = []
        seen: set = set()
        cats: list[str | None] = list(self.categories) + [None]
        for cat in cats:
            for pieces in self.enumerate_parses(signs, cat):
                fp = self._filter(signs, pieces, token.key)
                if fp is None:
                    continue
                for sel, found in self._selections(fp):
                    key = (tuple(p.key() for p in fp), tuple(sorted((pi, tuple(sorted(e.claim for e in es))) for pi, es in sel.items())))
                    if key in seen:
                        continue
                    seen.add(key)
                    cands.extend(self._build_candidates(token, fp, sel, cat, wvals))
                if len(cands) > MAX_CANDIDATES * 4:
                    break
        # baseline (no cuts)
        base = self._baseline(token, wvals)
        if not any(len(c.segments) == 1 and c.segments[0].role == "residue" for c in cands):
            cands.append(base)
        # dedupe by segmentation text + claims
        uniq, seen2 = [], set()
        for c in cands:
            k = (tuple(sorted(c.claims)),
                 tuple((s.role, s.span, tuple(s.signs and [(x["i"], x["part"]) for x in s.signs]),
                        tuple(sorted(v.entry.claim for v in s.values))) for s in c.segments))
            if k in seen2:
                continue
            seen2.add(k)
            uniq.append(c)
        cands = self._prune_dominated(uniq)
        self._rank(token, cands, doc_id)
        cands = cands[:MAX_CANDIDATES]
        for i, c in enumerate(cands, 1):
            c.rank = i
            c.id = f"w{token.index}c{i}"
        # atomic-vs-segmentation conflicts (aggregated per atomic lexeme, after ranks are known)
        for e, sp in self.groups["word"]:
            if not e.atomic:
                continue
            r = match_spelling(sp, signs, 0, None)
            if not (r and r[0] == n and r[1] is None):
                continue
            cut = [c for c in cands if c.cuts > 0 and any(s.values for s in c.segments)]
            if not cut:
                continue
            claims = sorted({v.entry.claim for c in cut for s in c.segments for v in s.values})
            ex = None
            for x in claims:
                ex = self.graph.between(e.claim, x)
                if ex:
                    break
            conflicts.append(WordConflict(
                "atomic-vs-segmentation", e.claim, ", ".join(claims),
                (f"{e.claim} reads the whole word as ONE lexeme ({e.form}); any segmentation that cuts it cannot be "
                 f"asserted with it"),
                (ex.basis if ex else "structural"), (ex.citation if ex else e.citation),
                "the lexeme and each cutting segmentation are separate candidates",
                detail="cutting candidates: " + "; ".join(f"#{c.rank} {c.segments_text()}" for c in cut)))
        conflicts += self._competing_claims(cands, wvals)
        return WordSegmentation(token, cands, wvals, conflicts)

    def _competing_claims(self, cands: list[Candidate], wvals: list[Value]) -> list[WordConflict]:
        """Report exclusive claim pairs that both occur among this word's readings (always in different
        candidates).  Pairs governed by the same declaration are grouped into one entry."""
        where: dict[str, list[int]] = {}
        for c in cands:
            for cl in c.claims:
                where.setdefault(cl, []).append(c.rank)
        for v in wvals:
            where.setdefault(v.entry.claim, [])
        groups: dict[int, dict] = {}
        keys = sorted(where)
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                ex = self.graph.between(a, b)
                if not ex:
                    continue
                g = groups.setdefault(id(ex), {"ex": ex, "pairs": []})
                g["pairs"].append((a, b))
        out = []
        for g in groups.values():
            ex = g["ex"]
            side_a = sorted({p[0] for p in g["pairs"]} | ({p[1] for p in g["pairs"]} if ex.level == "frame" and False else set()))
            side_b = sorted({p[1] for p in g["pairs"]})
            if ex.level in ("frame", "system"):
                sa = ex.a.split(":", 1)[0]
                side_a = sorted({x for p in g["pairs"] for x in p if x.split(":", 1)[0] == sa})
                side_b = sorted({x for p in g["pairs"] for x in p if x.split(":", 1)[0] != sa})
            def where_of(cl):
                return ",".join(map(str, sorted(set(sum((where.get(x, []) for x in cl), []))))) or "word-level only"
            out.append(WordConflict(
                {"frame": "frame", "system": "system"}.get(ex.level, "alternatives" if ex.level == "alternatives" else "claim"),
                ", ".join(side_a), ", ".join(side_b), ex.reason, ex.basis, ex.citation,
                "never co-asserted: they occur in different candidates",
                detail=f"[{', '.join(side_a)}] in candidate(s) {where_of(side_a)}; [{', '.join(side_b)}] in candidate(s) {where_of(side_b)}"))
        return out

    @staticmethod
    def _prune_dominated(cands: list[Candidate]) -> list[Candidate]:
        """Drop a candidate that is strictly less informative than another: same category, its claims a
        strict subset of the other's, and every entry-bearing span also present in the other."""
        def spans(c):
            return {(s.span, s.role) for s in c.segments if s.values}
        keep = []
        for a in cands:
            if len(a.segments) == 1 and a.segments[0].role == "residue":
                keep.append(a)          # the unsegmented baseline is always kept
                continue
            dom = False
            for b in cands:
                if b is a or not b.claims or (len(b.segments) == 1 and b.segments[0].role == "residue"):
                    continue
                if a.category != b.category and a.category is not None:
                    continue
                if set(a.claims) < set(b.claims) and spans(a) <= spans(b):
                    dom = True
                    break
            if not dom:
                keep.append(a)
        return keep

    def _baseline(self, token: Token, wvals: list[Value]) -> Candidate:
        signs = token.signs
        seg = Segment("residue", (0, len(signs)), [{"i": k, "sign": s.name, "part": "whole"} for k, s in enumerate(signs)],
                      "-".join(s.name for s in signs))
        c = Candidate("", [seg], None, [], list(wvals), cuts=0)
        c.notes.append("unsegmented: the word is treated as one unanalysed stem")
        c.claims = sorted({v.entry.claim for v in c.word_values})
        return c

    def _build_candidates(self, token, pieces, sel, cat, wvals) -> list[Candidate]:
        signs = token.signs
        segs: list[Segment] = []
        claims: list[str] = []
        cuts = 0
        for pi, p in enumerate(pieces):
            vals = []
            for e in sel.get(pi, []):
                sp, via = p.spelled.get(e.claim, ("", None))
                vals.append(Value(e, sp, via))
                claims.append(e.claim)
            sign_list = []
            for (k, part) in p.parts:
                sign_list.append({"i": k, "sign": signs[k].name, "part": part})
            text = "".join(
                ("-" if idx else "") + (s["sign"] if s["part"] == "whole" else (signs[s["i"]].C + "…" if s["part"] == "C" else "…" + signs[s["i"]].V))
                for idx, s in enumerate(sign_list))
            if p.role in ("prefix", "suffix", "infix"):
                cuts += 1
            segs.append(Segment(p.role, (p.start, p.end), sign_list, text, vals, p.half_start, p.half_end))
        if len(pieces) > 1:
            cuts = max(cuts, len(pieces) - 1)
        # word-level (whole-word gloss) values: keep only those compatible with this candidate's claims,
        # and split mutually exclusive ones into separate candidates
        ok = [v for v in wvals if all(self.graph.between(v.entry.claim, c) is None for c in claims)]
        out = []
        for subset in self._independent_value_sets(ok):
            cl = sorted(set(claims) | {v.entry.claim for v in subset})
            cat_ok = cat if any(v.entry.category == cat for s in segs for v in s.values) else None
            out.append(Candidate("", [Segment(s.role, s.span, s.signs, s.text, list(s.values), s.half_start, s.half_end) for s in segs],
                                 cat_ok, cl, list(subset), cuts=cuts))
        return out

    def _independent_value_sets(self, vals: list[Value]) -> list[list[Value]]:
        if not vals:
            return [[]]
        n = len(vals)
        conf = [[self.graph.between(vals[a].entry.claim, vals[b].entry.claim) is not None for b in range(n)] for a in range(n)]
        sets: list[list[int]] = []

        def rec(k, cur):
            if k == n:
                if not any(set(cur) < set(x) for x in sets):
                    sets.append(list(cur))
                return
            if all(not conf[k][c] for c in cur):
                rec(k + 1, cur + [k])
            rec(k + 1, cur)
        rec(0, [])
        maximal = [x for x in sets if not any(set(x) < set(o) for o in sets)]
        return [[vals[i] for i in x] for x in maximal]

    # ---- ranking ------------------------------------------------------------------------
    def _rank(self, token: Token, cands: list[Candidate], doc_id: str | None):
        W = self.weights
        n = len(token.signs)
        for c in cands:
            parts: dict[str, float] = {}
            ent_segs = [s for s in c.segments if s.values]
            covered = sum(len({i["i"] for i in s.signs}) for s in ent_segs)
            parts["coverage"] = W["coverage"] * (min(covered, n) / n if n else 0)
            tiers = [max(v.entry.tier for v in s.values) for s in ent_segs]
            parts["tier"] = W["tier"] * (sum(tiers) / len(tiers) if tiers else 0.0)
            if self.corpus is not None and c.cuts > 0:
                att = self.corpus_attestation(token, c, doc_id)
                c.attestation = att
                parts["corpus"] = W["corpus"] * att["support"]
                if att["support"] == 0:
                    parts["unsupported_cuts"] = -W["unsupported_cut"] * c.cuts
            elif self.corpus is not None:
                c.attestation = {"word_docs": self.corpus.attested(token.key, doc_id, limit=8)}
            c.score_parts = parts
            c.score = sum(parts.values())
        cands.sort(key=lambda c: (-c.score, c.cuts, c.segments_text()))

    def corpus_attestation(self, token: Token, c: Candidate, doc_id: str | None) -> dict:
        signs = token.signs
        aff = [s for s in c.segments if s.role in ("prefix", "suffix", "infix") and s.values]
        att: dict = {"word_docs": self.corpus.attested(token.key, doc_id, limit=8), "affixes": [], "stem": None}
        support = 0.0

        def w(nsigns: int) -> float:
            # 2-sign remainders collide by chance (DA-RA, KI-RA ...): near-zero weight; 1-sign: none
            return 1.0 if nsigns >= 3 else (0.1 if nsigns == 2 else 0.0)

        core = [s for s in c.segments if s.role in ("root", "residue", "word")]
        if aff and core and not any(t["part"] != "whole" for s in core for t in s.signs):
            idx = [t["i"] for s in core for t in s.signs]
            if not any(signs[i].is_lac for i in idx):
                key = "-".join(signs[i].name for i in idx)
                docs = self.corpus.attested(key, doc_id, limit=8)
                stem_w = w(len(idx)) if docs else 0.0
                att["stem"] = {"key": key, "signs": len(idx), "attested_bare": bool(docs), "docs": docs, "weight": stem_w}
                support += stem_w
        seen_rem = {att["stem"]["key"]} if att["stem"] else set()   # do not count the same remainder twice
        per = 0.0
        for s in aff:
            if all(v.entry.testable is False for v in s.values):
                att["affixes"].append({"affix": s.text, "tested": False})
                continue
            if any(t["part"] != "whole" for t in s.signs):
                att["affixes"].append({"affix": s.text, "tested": False, "why": "boundary inside a sign"})
                continue
            idx = {t["i"] for t in s.signs}
            rem = [signs[i] for i in range(len(signs)) if i not in idx]
            if not rem or any(x.is_lac for x in rem):
                att["affixes"].append({"affix": s.text, "tested": False, "why": "lacuna or empty remainder"})
                continue
            key = "-".join(x.name for x in rem)
            if key in seen_rem:
                continue
            seen_rem.add(key)
            docs = self.corpus.attested(key, doc_id, limit=8)
            entry = {"affix": s.text, "remainder": key, "attested_bare": bool(docs), "docs": docs,
                     "weight": w(len(rem)) if docs else 0.0}
            edge = "prefix" if s.role == "prefix" else "suffix"
            if s.role in ("prefix", "suffix") and len(rem) >= 3:
                par = self.corpus.paradigm([x.name for x in rem], edge, doc_id)
                if par:
                    entry["paradigm"] = par[:6]
                    entry["weight"] = max(entry["weight"], 0.3)
            per += entry["weight"]
            att["affixes"].append(entry)
        support += 0.5 * per
        att["support"] = round(min(support, 2.0), 3)
        return att


def _seg_text(self: Candidate) -> str:
    return " + ".join(s.label for s in self.segments)


Candidate.segments_text = _seg_text  # type: ignore[attr-defined]
