"""Reminder rules and pattern tags declared by systems (plus hook-provided ones)."""
from __future__ import annotations

from .signs import canonical_sign_name
from .systems import System, format_citation
from .corpus import norm_id


def _word_matches(when: dict, tok, ctx: dict) -> bool:
    checks = 0
    if when.get("always"):
        return True
    if "_re" in when:
        checks += 1
        if not when["_re"].search(tok.key):
            return False
    if when.get("sign_in"):
        checks += 1
        names = {canonical_sign_name(x) for x in when["sign_in"]}
        if not any(s.name in names for s in tok.signs):
            return False
    if when.get("has_lacuna"):
        checks += 1
        if not tok.has_lacuna:
            return False
    if when.get("slot_in"):
        checks += 1
        if not (set(when["slot_in"]) & set(ctx.get("best_slots", []))):
            return False
    if when.get("candidate_claim"):
        checks += 1
        want = set(when["candidate_claim"] if isinstance(when["candidate_claim"], list) else [when["candidate_claim"]])
        if not (want & set(ctx.get("top_claims", []))):
            return False
    if when.get("doc_in"):
        checks += 1
        ids = {norm_id(x) for x in when["doc_in"]}
        if not (ctx.get("doc_id") and norm_id(ctx["doc_id"]) in ids):
            return False
    return checks > 0


def evaluate_reminders(systems: list[System], words: list[dict], doc_id: str | None) -> tuple[list[dict], dict[int, list[dict]]]:
    """words: list of {"token", "best_slots", "top_claims"}.  Returns (text-level, per-word reminders)."""
    text_level: list[dict] = []
    per_word: dict[int, list[dict]] = {}
    seen = set()
    for s in systems:
        for r in s.reminders:
            when = r.get("when") or {}
            scope = r.get("scope", "word")
            base = {"system": s.id, "id": r["id"], "text": r["text"].strip(), "severity": r.get("severity", "info"),
                    "citation": r["citation"], "citation_text": format_citation(r["citation"])}
            if scope == "text":
                doc_ok = True
                if when.get("doc_in"):
                    doc_ok = doc_id is not None and norm_id(doc_id) in {norm_id(x) for x in when["doc_in"]}
                other = {k: v for k, v in when.items() if k not in ("doc_in", "always") and v}
                if when.get("always"):
                    ok = True
                elif not other:
                    ok = doc_ok
                else:
                    ok = doc_ok and any(_word_matches(other, w["token"], {**w, "doc_id": doc_id}) for w in words)
                if ok and (s.id, r["id"], None) not in seen:
                    seen.add((s.id, r["id"], None))
                    text_level.append({**base, "scope": "text"})
            else:
                for w in words:
                    tok = w["token"]
                    if _word_matches(when, tok, {**w, "doc_id": doc_id}):
                        k = (s.id, r["id"], tok.index)
                        if k in seen:
                            continue
                        seen.add(k)
                        per_word.setdefault(tok.index, []).append({**base, "scope": "word", "word": tok.index})
    return text_level, per_word


def evaluate_pattern_tags(systems: list[System], tok) -> list[dict]:
    out = []
    for s in systems:
        for p in s.pattern_tags:
            m = p["_re"].search(tok.key)
            if m:
                out.append({"system": s.id, "id": p["id"], "claim": f"{s.id}:{p['id']}", "tag": p.get("tag", p["id"]),
                            "gloss": (p.get("gloss") or "").strip(), "match": m.group(0),
                            "status": p.get("status", "proposed"),
                            "citation": p["citation"], "citation_text": format_citation(p["citation"]),
                            "claude_tag": bool(p["citation"].get("claude_tag"))})
    return out


def run_hooks(systems: list[System], ctx, tokens, word_infos) -> tuple[dict[int, list[dict]], list[dict]]:
    tags: dict[int, list[dict]] = {}
    reminders: list[dict] = []
    for s in systems:
        h = s.hooks
        if h is None:
            continue
        fn = getattr(h, "on_word", None)
        if fn:
            for info in word_infos:
                try:
                    res = fn(ctx, info["token"], info) or []
                except Exception as ex:  # noqa: BLE001
                    res = [{"tag": "hook-error", "gloss": f"{s.id}.hooks.on_word failed: {ex}"}]
                for t in res:
                    t = dict(t)
                    t.setdefault("system", s.id)
                    t.setdefault("citation", {"ref": f"{s.id} hook", "page_status": "unverified"})
                    t["citation_text"] = format_citation(t["citation"])
                    tags.setdefault(info["token"].index, []).append(t)
        fr = getattr(h, "reminders", None)
        if fr:
            try:
                for r in fr(ctx, tokens, word_infos) or []:
                    r = dict(r)
                    r.setdefault("system", s.id)
                    r.setdefault("severity", "info")
                    r.setdefault("citation", {"ref": f"{s.id} hook", "page_status": "unverified"})
                    r["citation_text"] = format_citation(r["citation"])
                    reminders.append(r)
            except Exception as ex:  # noqa: BLE001
                reminders.append({"system": s.id, "id": "hook-error", "text": f"{s.id}.hooks.reminders failed: {ex}",
                                  "severity": "warn", "citation": {"ref": "hook"}, "citation_text": "hook"})
    return tags, reminders
