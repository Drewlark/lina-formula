"""Orchestration: text/doc -> Analysis (JSON + text)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from types import SimpleNamespace

from . import __version__
from .conflicts import CompatGraph, branches as make_branches, resolve_enabled
from .corpus import Corpus, doc_warnings, repair_linebreaks, resolve_db_path, norm_id
from .model import DocInfo, Token, Warn
from .parse import build_items, parse_text
from .reminders import evaluate_pattern_tags, evaluate_reminders, run_hooks
from .segment import Segmenter, WordSegmentation
from .signs import AB79, DEFAULT_LOGOGRAMS
from .slots import align, resolve_templates, word_slots
from .spelling import match_spelling
from .systems import System, SystemRegistry, format_citation, load_systems


class ConflictError(Exception):
    """Raised when enabled systems exclude each other and on_conflict='error'."""

    def __init__(self, message: str, conflicts: list[dict]):
        super().__init__(message)
        self.conflicts = conflicts


HOW_TO_READ = (
    "Each analysis branch lists the input tokens in order. For every word: 'candidates' are alternative "
    "segmentations (never co-asserted), ranked by 'score' (score_parts shows corpus support, coverage, "
    "system-stated tier, slot congruence). Each segment carries 'values': one entry per system that proposes "
    "a value for that segment, each with its own 'citation'. 'slots' gives the candidate syntactic slot(s) "
    "(with template citation). 'conflicts' lists claims that exclude each other; they are never merged into "
    "one candidate. 'reminders' are cautions registered by systems (each cited). Claims flagged claude_tag "
    "come from vault notes tagged #claude and need human verification. page_status 'unverified' means the "
    "page reference could not be checked."
)


@dataclass
class WordResult:
    token: Token
    seg: WordSegmentation | None = None
    slots: list[dict] = field(default_factory=list)
    pattern_tags: list[dict] = field(default_factory=list)
    hook_tags: list[dict] = field(default_factory=list)
    reminders: list[dict] = field(default_factory=list)
    warnings: list[Warn] = field(default_factory=list)

    def to_dict(self, max_candidates: int | None = None) -> dict:
        d = self.token.to_dict()
        if self.seg is not None:
            cands = self.seg.candidates if max_candidates is None else self.seg.candidates[:max_candidates]
            d["candidates"] = [c.to_dict() for c in cands]
            d["candidates_total"] = len(self.seg.candidates)
            d["word_values"] = [v.to_dict() for v in self.seg.word_values]
            d["conflicts"] = [c.to_dict() for c in self.seg.conflicts]
            if self.seg.skipped:
                d["segmentation_skipped"] = self.seg.skipped
        if self.slots:
            d["slots"] = self.slots
        if self.pattern_tags:
            d["pattern_tags"] = self.pattern_tags
        if self.hook_tags:
            d["hook_tags"] = self.hook_tags
        if self.reminders:
            d["reminders"] = self.reminders
        if self.warnings:
            d["warnings"] = [w.to_dict() for w in self.warnings]
        return d


@dataclass
class Branch:
    id: str
    systems: list[str]
    words: list[WordResult]
    alignments: list[dict]
    text_reminders: list[dict]
    claim_exclusions: list[dict]
    notes: list[str] = field(default_factory=list)

    def to_dict(self, max_candidates=None) -> dict:
        return {
            "branch": self.id, "systems": self.systems,
            "claim_level_exclusions_between_enabled_systems": self.claim_exclusions,
            "alignments": self.alignments,
            "text_reminders": self.text_reminders,
            "notes": self.notes,
            "tokens": [w.to_dict(max_candidates) for w in self.words],
        }


@dataclass
class Analysis:
    input: dict
    requested: list[str]
    auto_enabled: list[str]
    system_conflicts: list[dict]
    warnings: list[Warn]
    branches: list[Branch]
    notes: list[dict] = field(default_factory=list)

    def to_dict(self, max_candidates: int | None = None) -> dict:
        return {
            "tool": {"name": "lina-formula", "version": __version__},
            "how_to_read": HOW_TO_READ,
            "input": self.input,
            "systems": {"requested": self.requested, "auto_enabled": self.auto_enabled,
                        "branches": [b.systems for b in self.branches]},
            "system_conflicts": self.system_conflicts,
            "notes": self.notes,
            "warnings": [w.to_dict() for w in self.warnings],
            "analyses": [b.to_dict(max_candidates) for b in self.branches],
        }

    def to_json(self, indent: int = 2, max_candidates: int | None = None) -> str:
        return json.dumps(self.to_dict(max_candidates), ensure_ascii=False, indent=indent)

    def to_text(self, max_candidates: int = 3, verbose: bool = False) -> str:
        from .report import render_text
        return render_text(self, max_candidates=max_candidates, verbose=verbose)

    # convenience accessors ---------------------------------------------------
    @property
    def words(self) -> list[WordResult]:
        return [w for w in self.branches[0].words if w.token.kind == "word"]


def _expand_system_args(reg: SystemRegistry, systems) -> list[str]:
    if systems is None:
        return reg.ids("published")
    if isinstance(systems, str):
        systems = [s.strip() for s in systems.split(",") if s.strip()]
    out: list[str] = []
    for s in systems:
        if s == "all":
            out += reg.ids()
        elif s == "published":
            out += reg.ids("published")
        elif s == "private":
            out += reg.ids("private")
        else:
            out.append(s)
    seen = []
    for x in out:
        if x not in seen:
            seen.append(x)
    return seen


def _spelling_strings(sp, limit: int = 16):
    """Concrete hyphenated strings for a spelling made only of exact-name atoms."""
    outs = [[]]
    for a in sp.atoms:
        if a.kind != "names":
            return None
        outs = [o + [n] for o in outs for n in sorted(a.names)]
        if len(outs) > limit:
            return None
    return ["-".join(o) for o in outs]


class Analyzer:
    def __init__(self, systems=None, *, registry: SystemRegistry | None = None, db=None, use_corpus: bool = True,
                 on_conflict: str = "branch", strict: bool = False, repair_linebreaks: bool = True,
                 extra_system_dirs=None, weights: dict | None = None):
        self.registry = registry or load_systems(extra_system_dirs)
        self.requested = _expand_system_args(self.registry, systems)
        self.on_conflict = on_conflict
        self.strict = strict
        self.repair = repair_linebreaks
        self.weights = weights
        self.corpus: Corpus | None = None       # used for attestation checks
        self.corpus_note: str | None = None
        self._db_path = resolve_db_path(db)
        if use_corpus:
            if self._db_path is not None and self._db_path.exists():
                self.corpus = Corpus(self._db_path)
            elif self._db_path is not None:
                self.corpus_note = f"corpus database not found at {self._db_path}: corpus attestation disabled"
            else:
                self.corpus_note = ("no corpus database configured (--db / $LINA_DB / lina.local.toml): "
                                    "corpus attestation disabled")

    # ---- public --------------------------------------------------------------------
    def load_doc(self, doc_id: str) -> DocInfo:
        c = self.corpus
        if c is None:
            if self._db_path is not None and self._db_path.exists():
                c = Corpus(self._db_path)
            else:
                raise FileNotFoundError("no corpus database configured: pass db=... / --db / $LINA_DB / lina.local.toml")
        return c.get_doc(doc_id)

    def analyze_doc(self, doc_id: str) -> Analysis:
        doc = self.load_doc(doc_id)
        return self.analyze(doc.text, doc=doc)

    def analyze(self, text: str, doc: DocInfo | None = None) -> Analysis:
        enabled, auto, notes = resolve_enabled(self.registry, self.requested, self.strict)
        systems = [self.registry[i] for i in enabled]
        if any(n["level"] == "error" for n in notes):
            raise ConflictError("; ".join(n["message"] for n in notes if n["level"] == "error"), notes)
        graph = CompatGraph(systems)
        sysx = graph.system_exclusions(enabled)
        sys_conflicts = []
        branch_sets = make_branches(enabled, graph)
        common = set.intersection(*[set(b) for b in branch_sets]) if branch_sets else set()
        summary = "; ".join(f"branch B{i}: shared systems + {', '.join(sorted(set(b) - common))}"
                            for i, b in enumerate(branch_sets, 1))
        for ex in sysx:
            d = ex.to_dict()
            d["resolution"] = ("analyses are produced per branch and the two systems are never merged in one analysis ("
                               + summary + "; shared: " + ", ".join(sorted(common)) + ")")
            sys_conflicts.append(d)
        if sysx and self.on_conflict == "error":
            raise ConflictError("enabled systems exclude each other: " + "; ".join(f"{e.a} x {e.b}" for e in sysx), sys_conflicts)

        warnings: list[Warn] = []
        if self.corpus_note:
            warnings.append(Warn("NO_CORPUS", self.corpus_note, "info"))
        for n in notes:
            warnings.append(Warn("SYSTEM_NOTE", n["message"], n["level"], source=n.get("system", "lina-core")))

        logos = set(DEFAULT_LOGOGRAMS)
        for s in systems:
            logos |= set(s.logograms)
        tokens, pw = parse_text(text, logos)
        warnings += pw
        doc_id = doc.id if doc else None
        known_words: set[str] = set()
        for s in systems:
            for e in s.entries:
                if e.position == "word":
                    for sp in e.spellings:
                        ks = _spelling_strings(sp)
                        if ks:
                            known_words.update(ks)
        tokens, lw = repair_linebreaks(tokens, doc_id, known_words, self.repair)
        warnings += lw
        if doc:
            warnings += doc_warnings(doc, tokens)
        if any(s.name == AB79 for t in tokens for s in t.signs):
            warnings.append(Warn("AB79_ZU", '"ZU" (or AB79/*79) is AB79: the Younger/database transliteration "zu" is a '
                                 "convention only; its phonetic value is undetermined, so it is treated as an opaque sign "
                                 "(no consonant/vowel content) throughout", "warn"))
        for t in tokens:
            for sg in t.signs:
                if sg.kind == "unknown":
                    warnings.append(Warn("UNKNOWN_SIGN", f"sign {sg.name!r} in {t.key} is neither a CV syllabogram, a numbered "
                                         f"sign (*NNN), nor a ligature: check the transliteration", "warn", t.index))
        for t in tokens:
            if t.kind == "word" and t.has_lacuna:
                warnings.append(Warn("LACUNA", f"word {t.key} contains a lacuna: affix and stem claims are partial",
                                     "info", t.index))
        inp = {"text": text, "source": "db" if doc else "text", "tokens": len(tokens)}
        if doc:
            inp["doc"] = doc.to_dict()
        branches_out = []
        for bi, bset in enumerate(branch_sets, 1):
            bsystems = [self.registry[i] for i in bset]
            branches_out.append(self._run_branch(f"B{bi}", bsystems, tokens, doc_id, doc))
        return Analysis(inp, self.requested, auto, sys_conflicts, warnings, branches_out, notes=[
            {"level": n["level"], "message": n["message"]} for n in notes])

    # ---- one conflict-free branch -----------------------------------------------------
    def _run_branch(self, bid: str, systems: list[System], tokens: list[Token], doc_id, doc) -> Branch:
        graph = CompatGraph(systems)
        entries = [e for s in systems for e in s.entries]
        equivs = [q for s in systems for q in s.equivalences]
        seg = Segmenter(entries, equivs, graph, self.corpus, self.weights)
        by_claim = {e.claim: e for e in entries}

        def lexeme_match(claim: str, tok: Token) -> bool:
            e = by_claim.get(claim)
            if e is None:
                return False
            n = len(tok.signs)
            from .spelling import expand
            for sp in expand(e.spellings, equivs):
                r = match_spelling(sp, tok.signs, 0, None)
                if r and r[0] == n and r[1] is None:
                    return True
            return False

        results: dict[int, WordResult] = {}
        for t in tokens:
            wr = WordResult(token=t)
            if t.kind == "word":
                wr.seg = seg.segment(t, doc_id)
                wr.pattern_tags = evaluate_pattern_tags(systems, t)
                if t.undivided:
                    wr.warnings.append(Warn("UNDIVIDED", "undivided string: word boundaries unknown; treat segment edges with caution", "warn", t.index))
            results[t.index] = wr

        # pattern tags that exclude each other are alternatives, not co-assertions
        for wr in results.values():
            for a in wr.pattern_tags:
                alts = [b["claim"] for b in wr.pattern_tags if b is not a and graph.between(a["claim"], b["claim"])]
                if alts:
                    a["alternative_to"] = alts
        # pattern tags that exclude some candidate's claims are never co-asserted with that candidate
        for wr in results.values():
            if wr.seg is None:
                continue
            for tg in wr.pattern_tags:
                bad = []
                for c in wr.seg.candidates:
                    if any(graph.between(tg["claim"], cl) for cl in c.claims):
                        bad.append(c.rank)
                if bad:
                    tg["not_co_asserted_with_candidates"] = bad

        # ---- slots ------------------------------------------------------------------------
        items = build_items(tokens)
        templates, tw = resolve_templates(systems)
        notes = list(tw)
        alignments_out = []
        best_slot_cat: dict[int, tuple[float, str | None]] = {}
        for tpl in templates:
            als = align(tpl, items, lexeme_match)
            for a in als[:3]:
                assign = []
                for it, sid in zip(items, a.assign):
                    if it["type"] in ("word", "commodity"):
                        assign.append({"token": it["tokens"][0].index, "raw": " ".join(x.raw for x in it["tokens"]),
                                       "slot": sid or "(outside template)"})
                alignments_out.append({"template": tpl.claim, "order": a.variant, "score": round(a.score, 2),
                                       "assignment": assign, "template_citation": format_citation(tpl.citation)})
            ws = word_slots(tpl, items, als, lexeme_match)
            for ii, lst in ws.items():
                tk = items[ii]["tokens"][0]
                results[tk.index].slots += lst
                top = lst[0]
                if top["best_alignment"] and top["slot"] in tpl.slots:
                    cur = best_slot_cat.get(tk.index)
                    if cur is None or top["alignment_score"] > cur[0]:
                        best_slot_cat[tk.index] = (top["alignment_score"], tpl.slots[top["slot"]].get("category"))
        # ---- slot-category congruence: adjust candidate ranking ------------------------------------
        W = seg.weights
        for idx, (_, cat) in best_slot_cat.items():
            wr = results[idx]
            if wr.seg is None or not cat:
                continue
            for c in wr.seg.candidates:
                if c.category is None:
                    continue
                if c.category == cat or {c.category, cat} <= {"nominal", "adjectival"}:
                    bonus = W["slot_match"] if c.category == cat else 0.1
                else:
                    bonus = -W["slot_mismatch"]
                c.score_parts["slot_congruence"] = bonus
                c.score += bonus
            wr.seg.candidates.sort(key=lambda c: (-c.score, c.cuts, c.segments_text()))
            for i, c in enumerate(wr.seg.candidates, 1):
                c.rank = i
                c.id = f"w{idx}c{i}"

        # ---- reminders / hooks ------------------------------------------------------------------------
        winfo = []
        for t in tokens:
            if t.kind != "word":
                continue
            wr = results[t.index]
            best_slots = [s["slot"] for s in wr.slots if s["best_alignment"]]
            top_claims = []
            if wr.seg:
                for c in wr.seg.candidates[:5]:
                    top_claims += c.claims
            winfo.append({"token": t, "best_slots": best_slots, "top_claims": top_claims,
                          "candidates": wr.seg.candidates if wr.seg else []})
        text_rem, word_rem = evaluate_reminders(systems, winfo, doc_id)
        for idx, lst in word_rem.items():
            results[idx].reminders += lst
        ctx = SimpleNamespace(doc_id=doc_id, corpus=self.corpus, systems=systems, doc=doc)
        htags, hrem = run_hooks(systems, ctx, tokens, winfo)
        for idx, lst in htags.items():
            results[idx].hook_tags += lst
        text_rem += hrem
        return Branch(bid, [s.id for s in systems], [results[t.index] for t in tokens], alignments_out, text_rem,
                      [e.to_dict() for e in graph.claim_level_exclusions([s.id for s in systems])], notes)


def analyze(text: str, systems=None, **kw) -> Analysis:
    return Analyzer(systems, **kw).analyze(text)


def analyze_doc(doc_id: str, systems=None, **kw) -> Analysis:
    return Analyzer(systems, **kw).analyze_doc(doc_id)
