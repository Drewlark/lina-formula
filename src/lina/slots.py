"""Syntactic slot templates (e.g. Davis 2013's VSO frame) and word-to-slot alignment.

A template lists slots with *anchors* (regexes over the hyphenated sign key,
whole-word lexeme claims, or "commodity" = logogram + numeral phrase), and
ordering variants (VSO, V-I-S-O, VOS, OVS ...).  Alignment is a small dynamic
program over the items of the text; every word gets its candidate slot(s),
with the evidence and the citation of the slot definition.
"""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field

from .model import Token
from .systems import System, format_citation

OUTSIDE_WORD = -1.0
OUTSIDE_ANCHORED = -3.0
UNKNOWN_FIT = 1.0
MISFIT = -0.5
OTHER_ANCHOR_PENALTY = -3.0
SKIP_PENALTY = -0.1


@dataclass
class ResolvedTemplate:
    system: str
    id: str
    name: str
    slots: dict
    variants: list
    citation: dict
    note: str = ""

    @property
    def claim(self) -> str:
        return f"{self.system}:{self.id}"


def resolve_templates(systems: list[System]) -> tuple[list[ResolvedTemplate], list[str]]:
    """Resolve ``extends`` between templates of enabled systems."""
    raw = {f"{s.id}:{t['id']}": (s, t) for s in systems for t in s.slot_templates}
    warnings: list[str] = []
    out: dict[str, ResolvedTemplate] = {}

    def build(key: str, stack: tuple = ()) -> ResolvedTemplate | None:
        if key in out:
            return out[key]
        if key in stack:
            warnings.append(f"cyclic template extension at {key}")
            return None
        s, t = raw[key]
        slots = {}
        variants = []
        base_ref = t.get("extends")
        if base_ref:
            if base_ref not in raw:
                warnings.append(f"template {key} extends {base_ref}, which is not enabled: template skipped")
                return None
            base = build(base_ref, stack + (key,))
            if base is None:
                return None
            slots = copy.deepcopy(base.slots)
            variants = copy.deepcopy(base.variants)
        for sl in t.get("slots", []) or []:
            slots[sl["id"]] = dict(sl)
        for ins in t.get("insert", []) or []:
            after, before = ins.get("after"), ins.get("before")
            sid = ins["slot"] if isinstance(ins["slot"], str) else ins["slot"]["id"]
            if isinstance(ins["slot"], dict):
                slots[sid] = dict(ins["slot"])
            for v in variants:
                order = v["order"]
                if sid in order:
                    continue
                if after in order:
                    order.insert(order.index(after) + 1, sid)
                elif before in order:
                    order.insert(order.index(before), sid)
                else:
                    order.append(sid)
        for v in t.get("variants", []) or []:
            variants.append(copy.deepcopy(v))
        out[key] = ResolvedTemplate(s.id, t["id"], t.get("name", t["id"]), slots, variants, t["citation"], t.get("note", ""))
        return out[key]

    for k in raw:
        build(k)
    return list(out.values()), warnings


# ---------------------------------------------------------------------------
@dataclass
class ItemFit:
    weight: float = 0.0
    evidence: str = ""


def _fit(slot: dict, item: dict, lexeme_match) -> ItemFit:
    tok0 = item["tokens"][0]
    best = ItemFit()
    for a in slot.get("anchors", []) or []:
        w = float(a.get("weight", 3.0))
        ok = False
        ev = ""
        if item["type"] == "commodity":
            if a.get("kind") == "commodity":
                ok, ev = True, "commodity phrase (logogram + numeral) in this slot"
        elif item["type"] == "word":
            if "regex" in a and re.search(a["regex"], tok0.key):
                ok, ev = True, f"matches /{a['regex']}/"
            elif "lexeme" in a and lexeme_match(a["lexeme"], tok0):
                ok, ev = True, f"is lexeme {a['lexeme']}"
            elif a.get("kind") == "word":
                ok, ev = True, "any word"
        if ok and w > best.weight:
            best = ItemFit(w, ev)
    return best


@dataclass
class Alignment:
    template: str
    variant: str
    score: float
    assign: list            # per item: slot id or None
    note: str = ""


def align(template: ResolvedTemplate, items: list[dict], lexeme_match, delta: float = 1.0, cap: int = 300) -> list[Alignment]:
    m = len(items)
    results: list[Alignment] = []
    slot_of = template.slots
    # anchor of any slot for each item
    any_anchor = []
    for it in items:
        best = 0.0
        if it["type"] in ("word", "commodity"):
            for sid, sl in slot_of.items():
                f = _fit(sl, it, lexeme_match)
                best = max(best, f.weight)
        any_anchor.append(best)

    for var in template.variants:
        order = var["order"]
        S = len(order)
        fits = [[_fit(slot_of[order[t]], items[i], lexeme_match) if items[i]["type"] in ("word", "commodity") else ItemFit()
                 for t in range(S)] for i in range(m)]

        def place_score(i, t):
            it = items[i]
            sl = slot_of[order[t]]
            f = fits[i][t]
            if f.weight > 0:
                return f.weight
            if it["type"] == "word" and sl.get("accepts_unknown") and any_anchor[i] == 0:
                return UNKNOWN_FIT
            if any_anchor[i] > 0:
                return OTHER_ANCHOR_PENALTY
            return MISFIT

        def outside_score(i):
            it = items[i]
            if it["type"] not in ("word", "commodity"):
                return 0.0
            return OUTSIDE_ANCHORED if any_anchor[i] > 0 else OUTSIDE_WORD

        from functools import lru_cache

        @lru_cache(maxsize=None)
        def best(i, last, gap):
            """best future score from item i, given last used slot index (or -1)."""
            if i == m:
                return 0.0
            it = items[i]
            opts = []
            if it["type"] in ("lacuna", "other"):
                opts.append(best(i + 1, last, gap or it["type"] == "lacuna"))
            else:
                opts.append(outside_score(i) + best(i + 1, last, gap))
                for t in range(max(last, 0), S):
                    if t == last and not slot_of[order[t]].get("repeatable"):
                        continue
                    skip = 0 if (t <= last + 1 or gap or last == -1) else SKIP_PENALTY * (t - last - 1)
                    if last == -1 and t > 0 and not gap:
                        skip = SKIP_PENALTY * t
                    opts.append(place_score(i, t) + skip + best(i + 1, t, False))
            return max(opts)

        top = best(0, -1, False)

        def gen(i, last, gap, acc, score):
            if len(results) >= cap:
                return
            if i == m:
                results.append(Alignment(template.claim, var["id"], score, list(acc), var.get("note", "")))
                return
            it = items[i]
            if it["type"] in ("lacuna", "other"):
                nxt_gap = gap or it["type"] == "lacuna"
                if score + best(i + 1, last, nxt_gap) >= top - delta - 1e-9 + 0 and True:
                    gen(i + 1, last, nxt_gap, acc + [None], score)
                return
            o = outside_score(i)
            if score + o + best(i + 1, last, gap) >= top - delta - 1e-9 + 0:
                gen(i + 1, last, gap, acc + [None], score + o)
            for t in range(max(last, 0), S):
                if t == last and not slot_of[order[t]].get("repeatable"):
                    continue
                skip = 0 if (t <= last + 1 or gap or last == -1) else SKIP_PENALTY * (t - last - 1)
                if last == -1 and t > 0 and not gap:
                    skip = SKIP_PENALTY * t
                sc = score + place_score(i, t) + skip
                if sc + best(i + 1, t, False) >= top - delta - 1e-9:
                    gen(i + 1, t, False, acc + [order[t]], sc)

        gen(0, -1, False, [], 0.0)
    results.sort(key=lambda a: -a.score)
    if results:
        top_all = results[0].score
        results = [a for a in results if a.score >= top_all - delta - 1e-9]
    return results


def word_slots(template: ResolvedTemplate, items: list[dict], alignments: list[Alignment], lexeme_match) -> dict[int, list[dict]]:
    """Per item index: candidate slots with evidence."""
    out: dict[int, list[dict]] = {}
    if not alignments:
        return out
    top = alignments[0].score
    for i, it in enumerate(items):
        if it["type"] not in ("word", "commodity"):
            continue
        agg: dict[str, dict] = {}
        for a in alignments:
            sid = a.assign[i]
            key = sid if sid is not None else "(outside template)"
            d = agg.setdefault(key, {"score": a.score, "variants": [], "best": False})
            d["score"] = max(d["score"], a.score)
            if a.variant not in d["variants"]:
                d["variants"].append(a.variant)
            if abs(a.score - top) < 1e-9:
                d["best"] = True
        for key, d in agg.items():
            sl = template.slots.get(key)
            ev = ""
            cit = template.citation
            if sl is not None:
                f = _fit(sl, it, lexeme_match)
                ev = f.evidence or ("no lexical anchor: fills the slot by position" if sl.get("accepts_unknown") else "positional only")
                cit = sl.get("citation") or template.citation
            out.setdefault(i, []).append({
                "template": template.claim, "slot": key, "label": (sl or {}).get("label", key),
                "category": (sl or {}).get("category"),
                "alignment_score": round(d["score"], 2), "score_vs_best": round(d["score"] - top, 2),
                "best_alignment": d["best"], "orders": d["variants"],
                "evidence": ev, "citation": cit, "citation_text": format_citation(cit),
            })
        out[i].sort(key=lambda x: (not x["best_alignment"], -x["alignment_score"]))
    return out
