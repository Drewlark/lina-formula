"""System loading/validation, mixtures, conflicts (branches vs claim-level), hooks, reminders."""
import json
import textwrap
from pathlib import Path

import pytest
import yaml

from lina.analyzer import Analyzer, ConflictError
from lina.systems import load_systems

from conftest import PUBLISHED, make_analyzer, words_by_key


def write_system(root: Path, sid: str, body: dict, hooks: str | None = None) -> Path:
    d = root / sid
    d.mkdir(parents=True, exist_ok=True)
    base = {
        "id": sid, "name": sid, "kind": "published",
        "attribution": {"authors": ["Test, T."], "year": 2000, "work": "Toy"},
        "sources": {"toy": {"authors": ["Test, T."], "year": 2000, "work": "Toy"}},
    }
    base.update(body)
    (d / "system.yaml").write_text(yaml.safe_dump(base, allow_unicode=True, sort_keys=False), encoding="utf-8")
    if hooks:
        (d / "hooks.py").write_text(textwrap.dedent(hooks), encoding="utf-8")
    return d


CIT = {"source": "toy", "pages": "1"}


def test_published_systems_validate_cleanly(pub_registry):
    assert pub_registry.errors == []
    bad = [i for i in pub_registry.validate() if i.level == "error"]
    assert bad == []
    assert set(pub_registry.ids()) >= {"davis2013", "thomas2020", "duhoux1997", "finkelberg2001", "owens1999",
                                      "steele_meissner2017", "younger_gorila"}


def test_published_systems_contain_no_private_material():
    """The committed systems carry only published scholarship: no vault citations, no #claude claims."""
    for p in PUBLISHED.rglob("*"):
        if p.is_file():
            t = p.read_text(encoding="utf-8").lower()
            for needle in ("vault_note", "#claude", "claude_tag: true", "drewfirst", "systems/private"):
                assert needle not in t, (p, needle)


def test_every_published_claim_has_attribution_and_citation(pub_registry):
    for s in pub_registry.systems.values():
        assert s.attribution.get("authors") and s.attribution.get("year") and s.attribution.get("work")
        for e in s.entries:
            assert e.citation.get("ref") and e.citation.get("page_status")


def test_system_level_exclusion_makes_branches(tmp_path):
    write_system(tmp_path, "sys_a", {"compatibility": {"excludes": [{"system": "sys_b", "reason": "rival", "basis": "author_stated", "citation": CIT}]},
                                     "morphemes": [{"id": "x", "position": "suffix", "category": "nominal", "spelling": ["NA"], "gloss": "A-reading", "citation": CIT}]})
    write_system(tmp_path, "sys_b", {"morphemes": [{"id": "x", "position": "suffix", "category": "nominal", "spelling": ["NA"], "gloss": "B-reading", "citation": CIT}]})
    reg = load_systems(only_dirs=[tmp_path])
    an = Analyzer(["sys_a", "sys_b"], registry=reg, use_corpus=False)
    res = an.analyze("ku-ra-na")
    assert res.system_conflicts and len(res.branches) == 2
    assert sorted(b.systems for b in res.branches) == [["sys_a"], ["sys_b"]]
    for br in res.branches:                      # never merged: each branch has one system's values only
        for wr in br.words:
            for c in wr.seg.candidates:
                assert len(c.systems()) <= 1
    with pytest.raises(ConflictError):
        Analyzer(["sys_a", "sys_b"], registry=reg, use_corpus=False, on_conflict="error").analyze("ku-ra-na")


def test_atomic_lexeme_excludes_segmentation_like_ja_sa_sa_ra_me(tmp_path):
    """A one-lexeme reading of a word excludes a (j)a- + stem segmentation (user's example)."""
    write_system(tmp_path, "seg", {"morphemes": [{"id": "pfx_ja", "position": "prefix", "category": "nominal",
                                                  "spellings": [{"signs": ["(J)A"], "context": ["initial"]}], "gloss": "prefix", "citation": CIT}]})
    write_system(tmp_path, "lex", {"lexemes": [{"id": "whole", "position": "word", "atomic": True, "category": "nominal",
                                                "spellings": [["(J)A", "SA", "SA", "RA", "ME"]], "gloss": "one lexeme", "citation": CIT,
                                                "excludes": [{"claim": "seg:pfx_ja", "reason": "one lexeme, no prefix", "basis": "author_stated", "citation": CIT}]}]})
    reg = load_systems(only_dirs=[tmp_path])
    res = Analyzer(["seg", "lex"], registry=reg, use_corpus=False).analyze("ja-sa-sa-ra-me")
    w = res.words[0]
    lex_c = [c for c in w.seg.candidates if "lex:whole" in c.claims]
    seg_c = [c for c in w.seg.candidates if "seg:pfx_ja" in c.claims]
    assert lex_c and seg_c
    assert not any({"lex:whole", "seg:pfx_ja"} <= set(c.claims) for c in w.seg.candidates)
    kinds = {c.kind for c in w.seg.conflicts}
    assert "atomic-vs-segmentation" in kinds and "claim" in kinds


def test_requires_autoenables_and_extends_notes(tmp_path):
    write_system(tmp_path, "base", {})
    write_system(tmp_path, "needs", {"compatibility": {"requires": ["base"], "extends": ["other"]}})
    write_system(tmp_path, "other", {})
    reg = load_systems(only_dirs=[tmp_path])
    res = Analyzer(["needs"], registry=reg, use_corpus=False).analyze("ku-ro")
    assert res.auto_enabled == ["base"]
    res2 = Analyzer(["needs", "base"], registry=reg, use_corpus=False).analyze("ku-ro")
    assert any("extends other" in n["message"] for n in res2.notes)
    with pytest.raises(ConflictError):
        Analyzer(["needs"], registry=reg, use_corpus=False, strict=True).analyze("ku-ro")


def test_alt_group_alternatives_are_separate_candidates(tmp_path):
    write_system(tmp_path, "alt", {"morphemes": [
        {"id": "e1", "position": "suffix", "category": "verbal", "spelling": ["E"], "gloss": "one", "alt_group": "g", "citation": CIT},
        {"id": "e2", "position": "suffix", "category": "verbal", "spelling": ["E"], "gloss": "two", "alt_group": "g", "citation": CIT}]})
    reg = load_systems(only_dirs=[tmp_path])
    w = Analyzer(["alt"], registry=reg, use_corpus=False).analyze("ku-ra-e").words[0]
    with_e = [c for c in w.seg.candidates if c.claims]
    assert len(with_e) == 2 and all(len(c.claims) == 1 for c in with_e)
    assert any(c.kind == "alternatives" for c in w.seg.conflicts)


def test_hooks_and_declarative_reminders(tmp_path):
    hooks = '''
        def on_word(ctx, token, info):
            if token.key.startswith("KU-"):
                return [{"tag": "ku-word", "gloss": "starts with KU", "citation": {"ref": "Toy 2000", "pages": "9", "page_status": "verified"}}]
            return []

        def reminders(ctx, tokens, infos):
            return [{"id": "hook-rem", "text": "hook reminder", "citation": {"ref": "Toy 2000", "page_status": "unverified"}}]
    '''
    write_system(tmp_path, "hk", {"reminders": [{"id": "r1", "text": "fires on -RO", "scope": "word", "when": {"word_regex": "-RO$"}, "citation": CIT}]}, hooks)
    reg = load_systems(only_dirs=[tmp_path])
    res = Analyzer(["hk"], registry=reg, use_corpus=False).analyze("ku-ro si-ru")
    d = res.to_dict()["analyses"][0]
    ku = d["tokens"][0]
    assert ku["hook_tags"][0]["tag"] == "ku-word" and ku["hook_tags"][0]["system"] == "hk"
    assert ku["reminders"][0]["id"] == "r1" and ku["reminders"][0]["citation_text"].startswith("Test 2000")
    assert "reminders" not in d["tokens"][1]
    assert d["text_reminders"][0]["id"] == "hook-rem"


def test_validation_reports_missing_citation_and_bad_fields(tmp_path):
    write_system(tmp_path, "bad", {"morphemes": [
        {"id": "m1", "position": "suffix", "category": "nominal", "spelling": ["NA"]},                    # no citation
        {"id": "m2", "position": "sideways", "category": "nominal", "spelling": ["NA"], "citation": CIT},  # bad position
        {"id": "m3", "position": "suffix", "category": "nominal", "spelling": ["NA"], "citation": CIT, "excludes": ["nosuch:claim"]}]})
    reg = load_systems(only_dirs=[tmp_path])
    msgs = [str(i) for i in reg.validate() if i.level == "error"]
    assert any("missing citation" in m for m in msgs)
    assert any("bad position" in m for m in msgs)


def test_unknown_page_recorded_as_unverified(tmp_path):
    write_system(tmp_path, "nopage", {"morphemes": [
        {"id": "m1", "position": "suffix", "category": "nominal", "spelling": ["NA"], "citation": {"source": "toy"}}]})
    reg = load_systems(only_dirs=[tmp_path])
    e = reg["nopage"].entries[0]
    assert e.citation["page_status"] == "unverified" and "pages" not in e.citation


def test_equivalence_from_a_system_reaches_other_systems_morphemes(tmp_path):
    write_system(tmp_path, "eq", {"conventions": {"equivalences": [{"id": "ma_i_me", "a": ["ME"], "b": ["MA", "I"], "direction": "b->a", "context": ["final"], "citation": CIT}]}})
    write_system(tmp_path, "mor", {"morphemes": [{"id": "mai", "position": "suffix", "category": "nominal", "spelling": ["MA", "I"], "gloss": "-mai", "citation": CIT}]})
    reg = load_systems(only_dirs=[tmp_path])
    with_eq = Analyzer(["eq", "mor"], registry=reg, use_corpus=False).analyze("ja-sa-ra-me").words[0]
    without = Analyzer(["mor"], registry=reg, use_corpus=False).analyze("ja-sa-ra-me").words[0]
    assert any("mor:mai" in c.claims for c in with_eq.seg.candidates)
    assert not any("mor:mai" in c.claims for c in without.seg.candidates)
    seg = [s for c in with_eq.seg.candidates for s in c.segments if s.values][0]
    assert seg.values[0].via == "ma_i_me"
