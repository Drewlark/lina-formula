"""Human-readable rendering of an Analysis."""
from __future__ import annotations

import textwrap

W = 100


def _wrap(s: str, indent: str, width: int = W) -> str:
    return textwrap.fill(s, width=width, initial_indent=indent, subsequent_indent=indent + "  ")


def _value_line(v: dict) -> str:
    bits = [f"[{v['system']}]"]
    head = v["form"]
    if v.get("spelled_as") and v["spelled_as"].replace("|", "/") != head:
        head += f" (written {v['spelled_as']})"
    bits.append(head)
    cat = v.get("category")
    if cat and cat != "any":
        bits.append(f"({cat})")
    gloss = v.get("gloss") or v.get("function") or ""
    s = " ".join(bits)
    if gloss:
        s += f": {gloss.strip()}"
    s += f"  -- {v['citation_text']}"
    tags = [v.get("status", "")]
    if v.get("claude_tag"):
        tags.append("#claude")
    if v.get("via_equivalence"):
        tags.append(f"via {v['via_equivalence']}")
    s += "  {" + ", ".join(t for t in tags if t) + "}"
    return s


def render_text(a, max_candidates: int = 3, verbose: bool = False) -> str:
    d = a.to_dict(max_candidates=None)
    out: list[str] = []
    inp = d["input"]
    out.append("=" * W)
    if inp.get("doc"):
        doc = inp["doc"]
        out.append(f"Document {doc['id']}  ({doc.get('site', '?')}; {doc.get('category') or doc.get('doc_type') or ''})")
    out.append("Input: " + inp["text"].replace("\n", " / "))
    out.append("Systems requested: " + ", ".join(d["systems"]["requested"]))
    if d["systems"]["auto_enabled"]:
        out.append("Auto-enabled (required by others): " + ", ".join(d["systems"]["auto_enabled"]))
    out.append("=" * W)
    if d["system_conflicts"]:
        out.append("")
        out.append("!! SYSTEM CONFLICTS -- these systems exclude each other and are NEVER merged into one analysis:")
        for c in d["system_conflicts"]:
            out.append(_wrap(f"* {c['a']}  x  {c['b']}: {c['reason']} [{c['basis']}]", "  "))
            if c.get("citation_text"):
                out.append(_wrap(f"basis: {c['citation_text']}", "    "))
            out.append(_wrap(c["resolution"], "    "))
    if d["warnings"]:
        out.append("")
        out.append("Warnings:")
        for w in d["warnings"]:
            loc = f" (word {w['word']})" if "word" in w else ""
            out.append(_wrap(f"* [{w['level']}] {w['code']}{loc}: {w['message']}", "  "))
    seen_rem: dict[str, int] = {}
    for br in d["analyses"]:
        out.append("")
        out.append("#" * W)
        out.append(f"ANALYSIS {br['branch']}   systems: {', '.join(br['systems'])}")
        out.append("#" * W)
        if br["claim_level_exclusions_between_enabled_systems"]:
            out.append("Claim-level exclusions among these systems (never co-asserted; shown as separate candidates):")
            for ex in br["claim_level_exclusions_between_enabled_systems"]:
                out.append(_wrap(f"* {ex['a']}  x  {ex['b']}: {ex['reason']} [{ex['basis']}]", "  "))
        for al in br["alignments"][:2] if not verbose else br["alignments"]:
            seq = "  ".join(f"{x['slot']}={x['raw']}" for x in al["assignment"])
            out.append(_wrap(f"Slot alignment [{al['template']}, order {al['order']}, score {al['score']}]: {seq}", ""))
        for r in br["text_reminders"]:
            out.append(_wrap(f"REMINDER [{r['system']}/{r['id']}]: {r['text']}  -- {r['citation_text']}", ""))
        out.append("")
        for t in br["tokens"]:
            k = t["kind"]
            if k == "word":
                title = t["key"]
                extra = []
                if t.get("open_left"):
                    extra.append("broken at start")
                if t.get("open_right"):
                    extra.append("broken at end")
                if t.get("joined_from"):
                    extra.append("rejoined from line-break split")
                if t.get("undivided"):
                    extra.append("UNDIVIDED string")
                out.append(f"[{t['index']}] {title}" + (f"   ({'; '.join(extra)})" if extra else ""))
                if t.get("slots"):
                    for s in t["slots"][:4]:
                        star = "*" if s["best_alignment"] else " "
                        dv = "" if s["best_alignment"] else f" ({s['score_vs_best']:+.1f} vs best)"
                        out.append(_wrap(f"slot{star} {s['slot']} ({s['label']}){dv} [{s['template']}], order(s) {'/'.join(s['orders'])}: "
                                         f"{s['evidence']} -- {s['citation_text']}", "    "))
                for v in t.get("word_values", []):
                    out.append(_wrap("word: " + _value_line(v), "    "))
                for p in t.get("pattern_tags", []):
                    nc = p.get("not_co_asserted_with_candidates")
                    tail = f"  (NOT co-asserted with candidate(s) {', '.join(map(str, nc))}: exclusive claims)" if nc else ""
                    if p.get("alternative_to"):
                        tail += f"  (ALTERNATIVE to {', '.join(p['alternative_to'])}: exclusive, never co-asserted)"
                    out.append(_wrap(f"pattern [{p['system']}] {p['tag']}: {p['gloss']} -- {p['citation_text']}{tail}", "    "))
                for p in t.get("hook_tags", []):
                    out.append(_wrap(f"hook [{p['system']}] {p.get('tag', '')}: {p.get('gloss', '')} -- {p['citation_text']}", "    "))
                if t.get("segmentation_skipped"):
                    out.append(f"    (segmentation skipped: {t['segmentation_skipped']})")
                cands = t.get("candidates", [])
                shown = cands if verbose else cands[:max_candidates]
                for c in shown:
                    sp = ", ".join(f"{k} {v:+.2f}" for k, v in c["score_parts"].items()) or "no parts"
                    cat = c["category"] or "-"
                    out.append(f"    candidate {c['rank']}: {c['segmentation']}   [score {c['score']:+.2f}: {sp}; category {cat}]")
                    for s in c["segments"]:
                        vals = s["values"]
                        if not vals:
                            out.append(f"        {s['text']}  (unanalysed {s['role']})")
                            continue
                        out.append(f"        {s['text']}  <{s['role']}>")
                        for v in vals:
                            out.append(_wrap(_value_line(v), "          "))
                    att = c.get("attestation")
                    if att:
                        st = att.get("stem")
                        if st:
                            msg = (f"stem {st['key']} attested bare in {', '.join(st['docs'][:4])}" if st["attested_bare"]
                                   else f"stem {st['key']} NOT attested bare")
                            out.append(f"        corpus: {msg}")
                        for af in att.get("affixes", []):
                            if af.get("attested_bare"):
                                out.append(f"        corpus: without {af['affix']} -> {af['remainder']} attested ({', '.join(af['docs'][:3])})")
                            if af.get("paradigm"):
                                out.append(f"        corpus: paradigm for {af.get('remainder')}: {', '.join(af['paradigm'][:5])}")
                    for n in c.get("notes", []):
                        out.append(f"        note: {n}")
                if len(cands) > len(shown):
                    out.append(f"    ... {len(cands) - len(shown)} more candidates (use --all-candidates / --json)")
                for cf in t.get("conflicts", []):
                    out.append(_wrap(f"CONFLICT ({cf['kind']}) {cf['a']}  x  {cf['b']}: {cf['reason']} [{cf['basis']}] -> {cf['resolution']}", "    "))
                for r in t.get("reminders", []):
                    rk = f"{r['system']}/{r['id']}"
                    if rk in seen_rem:
                        out.append(f"    REMINDER [{rk}] (as at word {seen_rem[rk]})")
                    else:
                        seen_rem[rk] = t["index"]
                        out.append(_wrap(f"REMINDER [{rk}] {r['text']} -- {r['citation_text']}", "    "))
                for w in t.get("warnings", []):
                    out.append(_wrap(f"warning {w['code']}: {w['message']}", "    "))
            elif k == "lacuna":
                out.append(f"[{t['index']}] {t['raw']}   (lacuna)")
            elif k in ("logogram", "numeral"):
                sl = t.get("slots")
                ann = ""
                if sl:
                    ann = "   slot " + ", ".join(f"{s['slot']}{'*' if s['best_alignment'] else ''}" for s in sl[:3])
                out.append(f"[{t['index']}] {t['raw']}   ({k}){ann}")
            else:
                out.append(f"[{t['index']}] {t['raw']}   ({k})")
    out.append("")
    return "\n".join(out)
