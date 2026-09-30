"""System plugins: discovery, loading, validation.

A *system* is a directory containing ``system.yaml`` (or .json/.toml) and an
optional ``hooks.py``.  See README.md ("Writing a system") for the schema.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .spelling import Equivalence, Spelling, compile_spellings
from .signs import canonical_sign_name

POSITIONS = {"prefix", "suffix", "infix", "root", "stem", "enclitic", "proclitic", "word"}
CATEGORIES = {"verbal", "nominal", "adjectival", "particle", "any"}
STATUS_TIER = {
    "established": 1.0, "well_supported": 0.9, "proposed": 0.6, "tentative": 0.5,
    "observation": 0.5, "contested": 0.4, "speculative": 0.25, "retreated": 0.1, "withdrawn": 0.05,
}
KINDS = {"published", "private"}
PAGE_STATUS = {"verified", "unverified", "cited_via", "n/a"}
SYSTEM_FILES = ("system.yaml", "system.yml", "system.json", "system.toml")


class SystemError_(Exception):
    pass


@dataclass
class Issue:
    level: str          # error | warn | info
    system: str
    where: str
    message: str

    def __str__(self) -> str:
        return f"[{self.level}] {self.system}: {self.where}: {self.message}"


# ---------------------------------------------------------------------------
# citations
# ---------------------------------------------------------------------------
def _short_ref(src: dict | None, key: str) -> str:
    if not src:
        return key
    authors = src.get("authors") or []
    last = []
    for a in authors:
        last.append(str(a).split(",")[0].strip())
    if len(last) > 2:
        names = f"{last[0]} et al."
    else:
        names = " & ".join(last)
    year = src.get("year", "")
    return f"{names} {year}".strip() or key


def normalize_citation(raw: dict | None, system: "System", where: str, issues: list[Issue]) -> dict:
    raw = dict(raw or {})
    out: dict = {}
    if not raw:
        issues.append(Issue("error", system.id, where, "missing citation"))
        return {"ref": "(no citation)", "page_status": "unverified"}
    src_key = raw.get("source")
    if src_key:
        src = system.sources.get(src_key)
        if src is None:
            issues.append(Issue("error", system.id, where, f"citation source {src_key!r} not in sources:"))
        out["source"] = src_key
        out["ref"] = _short_ref(src, src_key)
    pages = raw.get("pages")
    status = raw.get("page_status") or raw.get("status")
    if pages is not None:
        out["pages"] = str(pages)
    if "via" in raw:
        out["via"] = str(raw["via"])
        status = status or "cited_via"
    if pages is None and status not in ("n/a",):
        status = "unverified"
        if src_key:
            issues.append(Issue("info", system.id, where, "no page given: recorded as page: unverified"))
    if pages is not None and not status:
        status = "verified"
    if status not in PAGE_STATUS:
        issues.append(Issue("error", system.id, where, f"bad page_status {status!r}"))
        status = "unverified"
    out["page_status"] = status
    for k in ("vault_note", "section", "date", "date_basis", "note", "tags"):
        if k in raw:
            out[k] = raw[k]
    if "claude_tag" in raw:
        out["claude_tag"] = bool(raw["claude_tag"])
    if system.kind == "private" and not out.get("vault_note") and not src_key:
        issues.append(Issue("error", system.id, where, "private claims need vault_note (+ date) or source"))
    if out.get("vault_note") and not out.get("date"):
        issues.append(Issue("warn", system.id, where, "vault citation without date"))
    if "ref" not in out:
        out["ref"] = f"vault:{out.get('vault_note', '?')}"
    return out


def format_citation(c: dict) -> str:
    if c.get("vault_note") and not c.get("source"):
        s = f"vault: {c['vault_note']}"
        if c.get("section"):
            s += f" § {c['section']}"
        if c.get("date"):
            b = c.get("date_basis")
            s += f" ({c['date']}{', ' + b if b else ''})"
        if c.get("claude_tag"):
            s += " #claude"
        return s
    s = c.get("ref", "?")
    pg = c.get("pages")
    if pg:
        multi = bool(re.search(r"[-–,]", pg))
        s += f", {'pp.' if multi else 'p.'} {pg}"
    if c.get("page_status") == "unverified":
        s += ", page: unverified"
    if c.get("via"):
        s += f" [cited via {c['via']}]"
    if c.get("vault_note"):
        s += f" (vault: {c['vault_note']}"
        if c.get("date"):
            s += f", {c['date']}"
        s += ")"
    return s


# ---------------------------------------------------------------------------
# data classes
# ---------------------------------------------------------------------------
@dataclass
class Entry:
    system: str
    id: str
    kind: str                       # morpheme | lexeme
    form: str
    position: str
    category: str
    gloss: str
    function: str
    status: str
    confidence: str | None
    citation: dict
    examples: list
    notes: str
    spellings: list[Spelling]
    atomic: bool = False
    alt_group: str | None = None
    excludes: list = field(default_factory=list)
    requires: list = field(default_factory=list)
    extends: list = field(default_factory=list)
    stem_regex: re.Pattern | None = None
    word_regex: re.Pattern | None = None
    after: list = field(default_factory=list)
    stem_vowel_alternation: bool = False
    testable: bool = True
    claude_tag: bool = False
    role_note: str | None = None
    raw: dict = field(default_factory=dict)

    @property
    def claim(self) -> str:
        return f"{self.system}:{self.id}"

    @property
    def tier(self) -> float:
        return STATUS_TIER.get(self.status, 0.5)


@dataclass
class System:
    id: str
    name: str
    kind: str
    path: Path | None
    attribution: dict
    description: str = ""
    sources: dict = field(default_factory=dict)
    compat: dict = field(default_factory=dict)
    logograms: list = field(default_factory=list)
    equivalences: list[Equivalence] = field(default_factory=list)
    entries: list[Entry] = field(default_factory=list)
    slot_templates: list[dict] = field(default_factory=list)
    pattern_tags: list[dict] = field(default_factory=list)
    reminders: list[dict] = field(default_factory=list)
    claims: list[dict] = field(default_factory=list)
    conventions_notes: list[dict] = field(default_factory=list)
    hooks: object | None = None
    issues: list[Issue] = field(default_factory=list)
    raw: dict = field(default_factory=dict)

    def claim_ids(self) -> set[str]:
        ids = {e.claim for e in self.entries}
        ids |= {f"{self.id}:{c['id']}" for c in self.claims}
        ids |= {f"{self.id}:{t['id']}" for t in self.slot_templates}
        ids |= {f"{self.id}:{p['id']}" for p in self.pattern_tags}
        ids |= {e.claim for e in self.equivalences}
        return ids

    def summary(self) -> dict:
        return {
            "id": self.id, "name": self.name, "kind": self.kind,
            "attribution": self.attribution,
            "counts": {
                "morphemes": sum(1 for e in self.entries if e.kind == "morpheme"),
                "lexemes": sum(1 for e in self.entries if e.kind == "lexeme"),
                "slot_templates": len(self.slot_templates),
                "pattern_tags": len(self.pattern_tags),
                "reminders": len(self.reminders),
                "claims": len(self.claims),
                "equivalences": len(self.equivalences),
            },
            "compatibility": self.compat,
        }


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
def _read_file(p: Path) -> dict:
    if p.suffix in (".yaml", ".yml"):
        return yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if p.suffix == ".json":
        return json.loads(p.read_text(encoding="utf-8"))
    if p.suffix == ".toml":
        return tomllib.loads(p.read_text(encoding="utf-8"))
    raise SystemError_(f"unsupported system file {p}")


def _as_list(x):
    if x is None:
        return []
    return x if isinstance(x, list) else [x]


def _load_entry(raw: dict, kind: str, sysobj: System, issues: list[Issue]) -> Entry | None:
    eid = raw.get("id")
    where = f"{kind}s/{eid}"
    if not eid:
        issues.append(Issue("error", sysobj.id, where, "entry without id"))
        return None
    pos = raw.get("position", "word" if kind == "lexeme" else None)
    if pos not in POSITIONS:
        issues.append(Issue("error", sysobj.id, where, f"bad position {pos!r} (one of {sorted(POSITIONS)})"))
        return None
    cat = raw.get("category", "any")
    if cat not in CATEGORIES:
        issues.append(Issue("error", sysobj.id, where, f"bad category {cat!r}"))
        cat = "any"
    status = raw.get("status", "proposed")
    if status not in STATUS_TIER:
        issues.append(Issue("error", sysobj.id, where, f"bad status {status!r} (one of {sorted(STATUS_TIER)})"))
        status = "proposed"
    spell_specs = raw.get("spellings", raw.get("spelling"))
    try:
        spellings = compile_spellings(spell_specs)
    except Exception as ex:  # noqa: BLE001
        issues.append(Issue("error", sysobj.id, where, f"bad spelling: {ex}"))
        return None
    if not spellings:
        issues.append(Issue("error", sysobj.id, where, "no spelling"))
        return None
    cit = normalize_citation(raw.get("citation"), sysobj, where, issues)
    atomic = bool(raw.get("atomic", False))
    if kind == "lexeme" and pos != "word":
        issues.append(Issue("warn", sysobj.id, where, "lexeme entries normally have position: word"))
    ent = Entry(
        system=sysobj.id, id=str(eid), kind=kind, form=str(raw.get("form", eid)), position=pos, category=cat,
        gloss=str(raw.get("gloss", "") or ""), function=str(raw.get("function", "") or ""), status=status,
        confidence=raw.get("confidence"), citation=cit, examples=_as_list(raw.get("examples")),
        notes=str(raw.get("notes", "") or ""), spellings=spellings, atomic=atomic,
        alt_group=(f"{sysobj.id}:{raw['alt_group']}" if raw.get("alt_group") else None),
        excludes=_as_list(raw.get("excludes")), requires=_as_list(raw.get("requires")),
        extends=_as_list(raw.get("extends")),
        stem_regex=re.compile(raw["stem_regex"]) if raw.get("stem_regex") else None,
        word_regex=re.compile(raw["word_regex"]) if raw.get("word_regex") else None,
        after=[str(a) for a in _as_list(raw.get("after"))],
        stem_vowel_alternation=bool(raw.get("stem_vowel_alternation", False)),
        testable=bool(raw.get("testable", True)),
        claude_tag=bool(cit.get("claude_tag", False)),
        raw=raw,
    )
    return ent


def load_system_file(path: Path, kind_hint: str | None = None) -> System:
    data = _read_file(path)
    sid = data.get("id")
    issues: list[Issue] = []
    if not sid or not re.fullmatch(r"[a-z][a-z0-9_]*", str(sid)):
        raise SystemError_(f"{path}: system id missing or not [a-z][a-z0-9_]*: {sid!r}")
    kind = data.get("kind", kind_hint or "published")
    if kind not in KINDS:
        issues.append(Issue("error", sid, "kind", f"kind must be one of {sorted(KINDS)}"))
    attribution = data.get("attribution") or {}
    for req in ("authors", "year", "work"):
        if not attribution.get(req):
            (issues if kind == "published" else issues).append(
                Issue("error" if kind == "published" else "warn", sid, "attribution", f"missing {req}"))
    s = System(
        id=sid, name=str(data.get("name", sid)), kind=kind, path=path.parent, attribution=attribution,
        description=str(data.get("description", "") or ""), sources=data.get("sources") or {},
        compat=data.get("compatibility") or {}, issues=issues, raw=data,
    )
    conv = data.get("conventions") or {}
    s.logograms = [str(x).upper() for x in _as_list(conv.get("logograms"))]
    s.conventions_notes = _as_list(conv.get("notes"))

    for i, eq in enumerate(_as_list(conv.get("equivalences"))):
        eid = eq.get("id") or f"eq{i}"
        a = tuple(canonical_sign_name(x) for x in _as_list(eq.get("a")))
        b = tuple(canonical_sign_name(x) for x in _as_list(eq.get("b")))
        if not a or not b:
            issues.append(Issue("error", sid, f"equivalences/{eid}", "needs a: and b:"))
            continue
        ctx = set(_as_list(eq.get("context")))
        s.equivalences.append(Equivalence(
            system=sid, id=str(eid), a=a, b=b, kind=eq.get("kind", "respelling"),
            context=frozenset(ctx), direction=eq.get("direction", "both"),
            citation=normalize_citation(eq.get("citation"), s, f"equivalences/{eid}", issues),
            note=str(eq.get("note", "") or "")))

    seen_ids: set[str] = set()
    for sect, kind_name in (("morphemes", "morpheme"), ("lexemes", "lexeme")):
        for raw in _as_list(data.get(sect)):
            ent = _load_entry(raw, kind_name, s, issues)
            if ent:
                if ent.id in seen_ids:
                    issues.append(Issue("error", sid, f"{sect}/{ent.id}", "duplicate id"))
                seen_ids.add(ent.id)
                s.entries.append(ent)

    for t in _as_list(data.get("slot_templates")):
        t = dict(t)
        t["citation"] = normalize_citation(t.get("citation"), s, f"slot_templates/{t.get('id')}", issues)
        for sl in t.get("slots", []) or []:
            if sl.get("citation"):
                sl["citation"] = normalize_citation(sl["citation"], s, f"slot_templates/{t.get('id')}/{sl.get('id')}", issues)
        s.slot_templates.append(t)
    for p in _as_list(data.get("pattern_tags")):
        p = dict(p)
        p["citation"] = normalize_citation(p.get("citation"), s, f"pattern_tags/{p.get('id')}", issues)
        try:
            p["_re"] = re.compile(p["regex"])
        except Exception as ex:  # noqa: BLE001
            issues.append(Issue("error", sid, f"pattern_tags/{p.get('id')}", f"bad regex: {ex}"))
            continue
        s.pattern_tags.append(p)
    for r in _as_list(data.get("reminders")):
        r = dict(r)
        r["citation"] = normalize_citation(r.get("citation"), s, f"reminders/{r.get('id')}", issues)
        w = r.get("when") or {}
        if w.get("word_regex"):
            try:
                w["_re"] = re.compile(w["word_regex"])
            except Exception as ex:  # noqa: BLE001
                issues.append(Issue("error", sid, f"reminders/{r.get('id')}", f"bad regex: {ex}"))
                continue
        r["when"] = w
        s.reminders.append(r)
    for c in _as_list(data.get("claims")):
        c = dict(c)
        c["citation"] = normalize_citation(c.get("citation"), s, f"claims/{c.get('id')}", issues)
        s.claims.append(c)

    hook_path = path.parent / "hooks.py"
    if hook_path.exists():
        try:
            spec = importlib.util.spec_from_file_location(f"lina_hooks_{sid}", hook_path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)  # type: ignore[union-attr]
            s.hooks = mod
        except Exception as ex:  # noqa: BLE001
            issues.append(Issue("error", sid, "hooks.py", f"failed to import: {ex}"))
    return s


class SystemRegistry:
    """All discovered systems (loaded, not necessarily enabled)."""

    def __init__(self) -> None:
        self.systems: dict[str, System] = {}
        self.errors: list[str] = []

    def add(self, s: System) -> None:
        if s.id in self.systems:
            self.errors.append(f"duplicate system id {s.id!r} at {s.path} (already at {self.systems[s.id].path})")
            return
        self.systems[s.id] = s

    def discover(self, root: Path, kind_hint: str | None = None) -> None:
        root = Path(root)
        if not root.exists():
            return
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if not d.startswith((".", "__")))
            for fn in SYSTEM_FILES:
                if fn in filenames:
                    try:
                        self.add(load_system_file(Path(dirpath) / fn, kind_hint))
                    except Exception as ex:  # noqa: BLE001
                        self.errors.append(f"{Path(dirpath) / fn}: {ex}")
                    break

    def __getitem__(self, k: str) -> System:
        return self.systems[k]

    def __contains__(self, k: str) -> bool:
        return k in self.systems

    def ids(self, kind: str | None = None) -> list[str]:
        return sorted(i for i, s in self.systems.items() if kind is None or s.kind == kind)

    def validate(self) -> list[Issue]:
        """Load-time issues plus cross-system reference checks."""
        issues: list[Issue] = []
        all_claims: set[str] = set()
        for s in self.systems.values():
            all_claims |= s.claim_ids()
        for s in self.systems.values():
            issues += s.issues
            refs = []
            for ex in _as_list(s.compat.get("excludes")):
                refs.append(("compatibility.excludes", ex.get("system") or ex.get("claim") or (ex.get("pair") or [None])[0]))
                if not (ex.get("reason")):
                    issues.append(Issue("warn", s.id, "compatibility.excludes", f"exclusion of {ex.get('system') or ex.get('claim')} without reason"))
            for k in ("requires", "extends"):
                for r in _as_list(s.compat.get(k)):
                    refs.append((f"compatibility.{k}", r))
            def _t(x):
                return x if isinstance(x, str) or x is None else (x.get("claim") or x.get("system") or x.get("target"))
            for e in s.entries:
                for k in ("excludes", "requires", "extends"):
                    for r in getattr(e, k):
                        refs.append((f"{e.id}.{k}", _t(r)))
            for c in s.claims:
                for r in _as_list(c.get("excludes")):
                    refs.append((f"claims/{c['id']}.excludes", _t(r)))
            for p in s.pattern_tags:
                for r in _as_list(p.get("excludes")):
                    refs.append((f"pattern_tags/{p['id']}.excludes", _t(r)))
            refs = [(w, (_t(r) if not isinstance(r, str) else r)) for w, r in refs]
            for where, r in refs:
                if r is None:
                    continue
                sysid = r.split(":", 1)[0]
                if sysid not in self.systems:
                    issues.append(Issue("info", s.id, where, f"references system {sysid!r} which is not loaded"))
                elif ":" in r and r not in all_claims and not r.endswith(":*"):
                    issues.append(Issue("error", s.id, where, f"unknown claim {r!r}"))
        return issues


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for p in [here.parent, *here.parents]:
        if (p / "systems").is_dir() and (p / "pyproject.toml").exists():
            return p
    return Path.cwd()


def default_system_dirs(extra: list[str | Path] | None = None) -> list[tuple[Path, str | None]]:
    dirs: list[tuple[Path, str | None]] = []
    env = os.environ.get("LINA_SYSTEMS_PATH")
    if env:
        for p in env.split(os.pathsep):
            if p:
                dirs.append((Path(p), None))
    root = repo_root() / "systems"
    dirs.append((root / "published", "published"))
    dirs.append((root / "private", "private"))
    for p in extra or []:
        dirs.append((Path(p), None))
    return dirs


def load_systems(extra_dirs: list[str | Path] | None = None, only_dirs: list[str | Path] | None = None) -> SystemRegistry:
    reg = SystemRegistry()
    if only_dirs is not None:
        for p in only_dirs:
            reg.discover(Path(p))
    else:
        for p, kind in default_system_dirs(extra_dirs):
            reg.discover(p, kind)
    return reg
