"""Spelling patterns: how a morpheme is written in signs.

A *spelling* is a sequence of atoms matched against the signs of a word.

Atom syntax (as written in system files):

    TA            exact sign
    WA|U          alternatives (one sign)
    (J)A          optional glide: JA or A
    T*            consonant only: matches any CV sign whose consonant is T and
                  *donates its vowel* to the next piece (sign-internal boundary)
    ^I            the vowel I: the sign I, OR the vowel donated by the previous
                  piece's ``C*`` atom (the morpheme is "carried by the vowel of a sign")
    .             any single (non-lacuna) sign
    *301          numbered signs are ordinary exact names

A spelling may carry a context: ``initial``, ``final``, ``not_initial``,
``not_final`` (position within the word).  Systems may also declare
*equivalences* (e.g. ME ~ MA-I word-finally, *301 ~ MA-WA) which add spelling
variants to every morpheme of every enabled system.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .signs import canonical_sign_name, Sign

VOWELS = "AEIOU"


@dataclass(frozen=True)
class Atom:
    kind: str                       # names | cstar | carry | any
    names: frozenset[str] = frozenset()
    cons: str = ""
    vowel: str = ""
    text: str = ""

    def __str__(self) -> str:
        return self.text


@dataclass
class Spelling:
    atoms: tuple[Atom, ...]
    context: frozenset[str] = frozenset()
    via: str | None = None          # equivalence id that produced this variant

    def __str__(self) -> str:
        return "-".join(str(a) for a in self.atoms)

    @property
    def leading_carry(self) -> bool:
        return bool(self.atoms) and self.atoms[0].kind == "carry"

    @property
    def trailing_cstar(self) -> bool:
        return bool(self.atoms) and self.atoms[-1].kind == "cstar"


def compile_atom(text: str) -> Atom:
    t = text.strip()
    if t == ".":
        return Atom(kind="any", text=".")
    if t.startswith("^"):
        v = t[1:].upper()
        if v not in list(VOWELS):
            raise ValueError(f"carry atom needs a vowel: {text!r}")
        return Atom(kind="carry", vowel=v, text="^" + v)
    m = re.fullmatch(r"([A-Za-z]+)\*([AEIOUaeiou]?)", t)
    if m and not t.startswith("*"):
        c, v = m.group(1).upper(), m.group(2).upper()
        return Atom(kind="cstar", cons=c, vowel=v, text=c + "*" + v)
    m = re.fullmatch(r"\(([A-Za-z]+)\)([A-Za-z0-9]+)", t)
    if m:
        a = canonical_sign_name(m.group(2))
        b = canonical_sign_name(m.group(1) + m.group(2))
        return Atom(kind="names", names=frozenset({a, b}), text=t.upper())
    names = frozenset(canonical_sign_name(x) for x in t.split("|") if x.strip())
    if not names:
        raise ValueError(f"empty atom: {text!r}")
    return Atom(kind="names", names=names, text="|".join(sorted(names)) if len(names) > 1 else next(iter(names)))


def compile_spelling(spec) -> Spelling:
    """spec: list of atom strings, or dict {signs: [...], context: [...]}, or 'a-b-c' string."""
    ctx: set[str] = set()
    if isinstance(spec, dict):
        ctx = set(spec.get("context", []) or [])
        for k in ("initial", "final", "not_initial", "not_final"):
            if spec.get(k):
                ctx.add(k)
        signs = spec["signs"]
    else:
        signs = spec
    if isinstance(signs, str):
        signs = [x for x in signs.split("-") if x]
    atoms = tuple(compile_atom(x) for x in signs)
    return Spelling(atoms=atoms, context=frozenset(ctx))


def compile_spellings(specs) -> list[Spelling]:
    if specs is None:
        return []
    if specs and isinstance(specs, list) and all(isinstance(x, str) for x in specs):
        # a single spelling given as a flat list of atoms
        return [compile_spelling(specs)]
    return [compile_spelling(s) for s in specs]


# ---------------------------------------------------------------------------
# matching
# ---------------------------------------------------------------------------
Pend = tuple[str, int] | None   # (vowel, sign index) donated by a previous C* atom


def match_spelling(sp: Spelling, signs: list[Sign], i: int, pend: Pend):
    """Match a spelling at sign index i.

    Returns (j, pend_out, parts) or None; ``parts`` lists (sign_index, part) with
    part in {'whole','C','V'}.
    """
    pos, cur, parts = i, pend, []
    n = len(signs)
    for atom in sp.atoms:
        if atom.kind == "carry":
            if cur is not None:
                if cur[0] != atom.vowel:
                    return None
                parts.append((cur[1], "V"))
                cur = None
            else:
                if pos >= n or signs[pos].name != atom.vowel:
                    return None
                parts.append((pos, "whole"))
                pos += 1
            continue
        if cur is not None:
            return None                       # a donated vowel must be taken first
        if pos >= n:
            return None
        s = signs[pos]
        if s.is_lac:
            return None
        if atom.kind == "any":
            parts.append((pos, "whole")); pos += 1
        elif atom.kind == "names":
            if s.name not in atom.names:
                return None
            parts.append((pos, "whole")); pos += 1
        elif atom.kind == "cstar":
            if not (s.is_cv and s.C == atom.cons) or (atom.vowel and s.V != atom.vowel):
                return None
            parts.append((pos, "C")); cur = (s.V, pos); pos += 1
    return pos, cur, parts


def context_ok(sp: Spelling, start: int, end: int, pend_out: Pend, n: int) -> bool:
    for c in sp.context:
        if c == "initial" and start != 0:
            return False
        if c == "not_initial" and start == 0:
            return False
        if c == "final" and not (end == n and pend_out is None):
            return False
        if c == "not_final" and (end == n and pend_out is None):
            return False
    return True


# ---------------------------------------------------------------------------
# equivalences
# ---------------------------------------------------------------------------
@dataclass
class Equivalence:
    system: str
    id: str
    a: tuple[str, ...]
    b: tuple[str, ...]
    kind: str = "respelling"       # respelling | sign_value | carried
    context: frozenset[str] = frozenset()
    direction: str = "both"        # both | a->b | b->a
    citation: dict = field(default_factory=dict)
    note: str = ""

    @property
    def claim(self) -> str:
        return f"{self.system}:{self.id}"


def _rewrite(sp: Spelling, src: tuple[str, ...], dst: tuple[str, ...], eq: Equivalence, only_index0: bool) -> list[Spelling]:
    out = []
    atoms = sp.atoms
    L = len(src)
    for k in range(0, len(atoms) - L + 1):
        if only_index0 and k != 0:
            continue
        seg = atoms[k:k + L]
        if all(a.kind == "names" and src[m] in a.names for m, a in enumerate(seg)):
            new_atoms = atoms[:k] + tuple(compile_atom(x) for x in dst) + atoms[k + L:]
            ctx = set(sp.context)
            ctx |= set(eq.context - {"initial_only"})
            if only_index0:
                ctx.add("initial")
            out.append(Spelling(atoms=new_atoms, context=frozenset(ctx), via=eq.id if sp.via is None else f"{sp.via}+{eq.id}"))
    return out


def expand(spellings: list[Spelling], equivs: list[Equivalence]) -> list[Spelling]:
    """Add variant spellings licensed by the enabled systems' equivalences (one pass each)."""
    result = list(spellings)
    seen = {(tuple(str(a) for a in s.atoms), s.context) for s in result}
    for eq in equivs:
        only0 = "initial_only" in eq.context
        for sp in list(result):
            variants = []
            if eq.direction in ("both", "a->b"):
                variants += _rewrite(sp, eq.a, eq.b, eq, only0)
            if eq.direction in ("both", "b->a"):
                variants += _rewrite(sp, eq.b, eq.a, eq, only0)
            for v in variants:
                key = (tuple(str(a) for a in v.atoms), v.context)
                if key not in seen:
                    seen.add(key)
                    result.append(v)
    return result
