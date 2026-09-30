"""Compatibility resolution: requires / extends / excludes at system and claim level.

Design rules (see README "Mixtures and conflicts"):

* Every entry, template, pattern tag and equivalence is a *claim* with the id
  ``<system>:<id>``.
* ``excludes`` is symmetric.  It can be declared system-vs-system (the systems
  cannot be enabled together in one analysis: the analyzer builds one *branch*
  per maximal conflict-free subset) or claim-vs-claim / claim-vs-system (the
  systems can coexist, but the two claims are never asserted in the same
  interpretation of a word; the analyzer emits them as separate candidates and
  reports the conflict).
* Alternative proposals of one author for the same form (``alt_group``) exclude
  each other implicitly.
* Nothing here ever merges incompatible claims: callers must ask
  ``CompatGraph.between`` before combining two claims.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

from .systems import System, SystemRegistry, Issue, format_citation


@dataclass
class Exclusion:
    a: str                      # claim id or system id
    b: str
    level: str                  # system | claim | alternatives
    reason: str = ""
    basis: str = "unspecified"  # author_stated | modelling_choice | alternative_group | structural
    citation: dict | None = None
    declared_by: str = ""

    def to_dict(self) -> dict:
        d = {"a": self.a, "b": self.b, "level": self.level, "reason": self.reason,
             "basis": self.basis, "declared_by": self.declared_by}
        if self.citation:
            d["citation"] = self.citation
            d["citation_text"] = format_citation(self.citation)
        return d


def _norm_excl(item, default_reason: str = "") -> dict:
    if isinstance(item, str):
        return {"target": item, "reason": default_reason, "basis": "unspecified"}
    d = dict(item)
    tgt = d.get("system") or d.get("claim") or d.get("target")
    return {"target": tgt, "reason": d.get("reason", default_reason), "basis": d.get("basis", "unspecified"),
            "citation": d.get("citation"), "by": d.get("by"), "pair": d.get("pair"), "scope": d.get("scope")}


class CompatGraph:
    def __init__(self, systems: list[System]):
        self.by_id = {s.id: s for s in systems}
        self.entry_by_claim = {e.claim: e for s in systems for e in s.entries}
        self.sys_pairs: dict[frozenset, Exclusion] = {}
        self.claim_pairs: dict[frozenset, Exclusion] = {}
        self.claim_sys: list[tuple[str, str, Exclusion]] = []   # (claim, system, excl)
        self.frame_pairs: dict[frozenset, Exclusion] = {}       # scope: candidate (systems coexist, readings never merge)
        for s in systems:
            for raw in _list(s.compat.get("excludes")):
                x = _norm_excl(raw)
                if x.get("pair"):
                    a, b = x["pair"]
                    self._add_claim_pair(a, b, x, s.id)
                elif x.get("scope") == "candidate":
                    tgt = x["target"]
                    self.frame_pairs[frozenset((s.id, tgt))] = Exclusion(
                        s.id, tgt, "frame", x.get("reason", ""), x.get("basis", "unspecified"), x.get("citation"), s.id)
                else:
                    self._add_target(f"{s.id}", x, s.id, subject_is_system=True)
            for e in s.entries:
                for raw in e.excludes:
                    x = _norm_excl(raw)
                    self._add_target(e.claim, x, s.id, subject_is_system=False)
            for c in s.claims:
                for raw in _list(c.get("excludes")):
                    x = _norm_excl(raw)
                    self._add_target(f"{s.id}:{c['id']}", x, s.id, subject_is_system=False)
            for p in s.pattern_tags:
                for raw in _list(p.get("excludes")):
                    x = _norm_excl(raw)
                    self._add_target(f"{s.id}:{p['id']}", x, s.id, subject_is_system=False)
        # implicit alternatives
        groups: dict[str, list[str]] = {}
        for c, e in self.entry_by_claim.items():
            if e.alt_group:
                groups.setdefault(e.alt_group, []).append(c)
        for g, cl in groups.items():
            for a, b in itertools.combinations(cl, 2):
                self.claim_pairs.setdefault(frozenset((a, b)), Exclusion(
                    a, b, "alternatives", "alternative proposals for the same form by the same author",
                    "alternative_group", None, g.split(":")[0]))

    def _add_claim_pair(self, a, b, x, declared_by):
        key = frozenset((a, b))
        ex = Exclusion(a, b, "claim", x.get("reason", ""), x.get("basis", "unspecified"), x.get("citation"), declared_by)
        old = self.claim_pairs.get(key)
        if old is None or (not old.reason and ex.reason):
            self.claim_pairs[key] = ex

    def _add_target(self, subject: str, x: dict, declared_by: str, subject_is_system: bool):
        tgt = x["target"]
        if tgt is None:
            return
        tgt_is_sys = ":" not in tgt or tgt.endswith(":*")
        tgt_sys = tgt.split(":", 1)[0]
        ex = Exclusion(subject, tgt, "system" if (subject_is_system and tgt_is_sys) else "claim",
                       x.get("reason", ""), x.get("basis", "unspecified"), x.get("citation"), declared_by)
        if subject_is_system and tgt_is_sys:
            self.sys_pairs[frozenset((subject, tgt_sys))] = ex
        elif subject_is_system:                    # system excludes a specific claim
            self.claim_sys.append((tgt, subject, ex))
        elif tgt_is_sys:                           # claim excludes a whole system
            self.claim_sys.append((subject, tgt_sys, ex))
        else:
            key = frozenset((subject, tgt))
            old = self.claim_pairs.get(key)
            if old is None or (not old.reason and ex.reason):
                self.claim_pairs[key] = ex

    # ---- queries ---------------------------------------------------------
    def system_exclusions(self, enabled: list[str]) -> list[Exclusion]:
        out = []
        for pair, ex in self.sys_pairs.items():
            if all(p in enabled for p in pair):
                out.append(ex)
        return out

    def between(self, a: str, b: str) -> Exclusion | None:
        """Exclusion between two claim ids (or None if they may be co-asserted)."""
        if a == b:
            return None
        ex = self.claim_pairs.get(frozenset((a, b)))
        if ex:
            return ex
        sa, sb = a.split(":", 1)[0], b.split(":", 1)[0]
        if sa != sb:
            ex = self.sys_pairs.get(frozenset((sa, sb))) or self.frame_pairs.get(frozenset((sa, sb)))
            if ex:
                return ex
        for claim, sysid, ex in self.claim_sys:
            if (claim == a and sb == sysid) or (claim == b and sa == sysid):
                return ex
            if claim.endswith(":*"):
                pass
        return None

    def claim_level_exclusions(self, enabled: list[str]) -> list[Exclusion]:
        out = []
        for pair, ex in self.frame_pairs.items():
            if all(p in enabled for p in pair):
                out.append(ex)
        for pair, ex in self.claim_pairs.items():
            if all(c.split(":", 1)[0] in enabled for c in pair):
                out.append(ex)
        for claim, sysid, ex in self.claim_sys:
            if claim.split(":", 1)[0] in enabled and sysid in enabled:
                out.append(ex)
        return out


def _list(x):
    if x is None:
        return []
    return x if isinstance(x, list) else [x]


# ---------------------------------------------------------------------------
def resolve_enabled(reg: SystemRegistry, requested: list[str], strict: bool = False):
    """Expand ``requires`` (auto-enable) and note ``extends`` gaps.

    Returns (enabled ids in stable order, auto_enabled ids, notes: list[dict]).
    """
    notes: list[dict] = []
    enabled: list[str] = []
    auto: list[str] = []
    for r in requested:
        if r not in reg:
            raise KeyError(f"unknown system {r!r}; known: {', '.join(reg.ids())}")
        if r not in enabled:
            enabled.append(r)
    changed = True
    while changed:
        changed = False
        for sid in list(enabled):
            for req in _list(reg[sid].compat.get("requires")):
                if req not in reg:
                    notes.append({"level": "error", "system": sid, "message": f"requires unknown system {req!r}"})
                    continue
                if req not in enabled:
                    if strict:
                        notes.append({"level": "error", "system": sid,
                                      "message": f"requires {req!r}, which is not enabled (strict mode)"})
                    else:
                        enabled.append(req); auto.append(req); changed = True
                        notes.append({"level": "info", "system": sid,
                                      "message": f"{sid} requires {req}: auto-enabled"})
    for sid in enabled:
        for ext in _list(reg[sid].compat.get("extends")):
            if ext not in enabled:
                notes.append({"level": "info", "system": sid,
                              "message": f"{sid} extends {ext}, which is not enabled; "
                                         f"claims that presuppose it may look incomplete"})
    return enabled, auto, notes


def branches(enabled: list[str], graph: CompatGraph) -> list[list[str]]:
    """Maximal subsets of ``enabled`` with no system-level exclusion inside."""
    ex = {frozenset(p) for p in graph.sys_pairs if all(x in enabled for x in p)}
    if not ex:
        return [list(enabled)]
    result: list[list[str]] = []

    def compatible(sub: list[str], cand: str) -> bool:
        return all(frozenset((cand, s)) not in ex for s in sub)

    # simple maximal independent set enumeration (systems lists are tiny)
    def rec(i: int, cur: list[str]):
        if i == len(enabled):
            if not any(set(cur) < set(r) for r in result) and cur not in result:
                result.append(list(cur))
            return
        c = enabled[i]
        if compatible(cur, c):
            rec(i + 1, cur + [c])
        rec(i + 1, cur)
    rec(0, [])
    maximal = [r for r in result if not any(set(r) < set(o) for o in result)]
    maximal.sort(key=lambda r: (-len(r), r))
    return maximal
