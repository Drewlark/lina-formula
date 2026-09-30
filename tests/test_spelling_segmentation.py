"""Segmentation engine: sign-internal boundaries, respellings, categories, ranking."""
import textwrap

import pytest

from lina.analyzer import Analyzer
from lina.spelling import compile_spelling, match_spelling, expand, Equivalence
from lina.parse import parse_text
from lina.systems import load_systems

from conftest import make_analyzer, words_by_key


def signs_of(text):
    toks, _ = parse_text(text)
    return toks[0].signs


def test_carried_vowel_atoms():
    # T* takes the consonant of TI; ^I takes its vowel: a-na-t|i-*301
    sg = signs_of("a-na-ti-*301-wa-ja")
    pre = compile_spelling(["A"])
    r = match_spelling(pre, sg, 0, None)
    assert r[0] == 1
    t = compile_spelling(["T*"])
    j, pend, parts = match_spelling(t, sg, 2, None)
    assert (j, pend) == (3, ("I", 2)) and parts == [(2, "C")]
    root = compile_spelling(["^I", "*301"])
    j2, pend2, parts2 = match_spelling(root, sg, 3, pend)
    assert j2 == 4 and pend2 is None and (2, "V") in parts2


def test_vowel_restricted_cstar():
    sp = compile_spelling(["J*A"])
    assert match_spelling(sp, signs_of("ja-sa"), 0, None) is not None
    assert match_spelling(sp, signs_of("je-sa"), 0, None) is None


def test_equivalence_expansion_and_context():
    eq = Equivalence("x", "mai", ("ME",), ("MA", "I"), direction="b->a", context=frozenset({"final"}))
    base = [compile_spelling(["MA", "I"])]
    out = expand(base, [eq])
    assert len(out) == 2
    me = [s for s in out if s.via][0]
    assert str(me) == "ME" and "final" in me.context
    sg = signs_of("ja-sa-sa-ra-me")
    assert match_spelling(me, sg, 4, None) is not None


def test_thomas_verb_parse_with_carried_i(pub_registry):
    an = make_analyzer(pub_registry, ["davis2013", "thomas2020"])
    res = an.analyze("a-na-ti-*301-wa-ja")
    top = res.words[0].seg.candidates[0]
    roles = [(s.role, s.text) for s in top.segments]
    assert roles[0] == ("prefix", "A")
    assert roles[1] == ("prefix", "NA")
    assert roles[2][0] == "prefix" and roles[2][1].startswith("T")      # -t- : consonant of TI only
    assert roles[3][0] == "root" and roles[3][1].startswith("…I")       # root i-*301 begins inside TI
    sign_parts = [(x["sign"], x["part"]) for s in top.segments for x in s.signs]
    assert ("TI", "C") in sign_parts and ("TI", "V") in sign_parts
    # every value carries a system id and a citation
    for s in top.segments:
        for v in s.values:
            assert v.entry.system in ("thomas2020", "davis2013") and v.entry.citation


def test_standard_verb_parse_and_citations(pub_registry):
    an = make_analyzer(pub_registry, ["davis2013", "thomas2020"])
    w = an.analyze("a-ta-i-*301-wa-ja").words[0]
    top = w.seg.candidates[0]
    assert [s.text for s in top.segments] == ["A", "TA", "I-*301", "WA", "JA"]
    assert top.category == "verbal"
    d = top.to_dict()
    pfx = d["segments"][0]["values"][0]
    assert pfx["system"] == "thomas2020" and pfx["citation"]["pages"] == "3, 14, 17"
    root_systems = {v["system"] for v in d["segments"][2]["values"]}
    assert root_systems == {"davis2013", "thomas2020"}


def test_noun_takes_duhoux_i_prefix_under_davis_slot(pub_registry):
    """A word that is a noun under Davis's slot analysis may also take Duhoux's i- 'to/in'."""
    an = make_analyzer(pub_registry, ["davis2013", "thomas2020", "duhoux1997"])
    res = an.analyze("a-ta-i-*301-wa-ja ja-di-ki-tu ja-sa-sa-ra-me u-na-ka-na-si i-pi-na-ma si-ru-te")
    w = words_by_key(res)["I-PI-NA-MA"]
    slots = [s["slot"] for s in w.slots if s["best_alignment"]]
    assert "O2" in slots
    with_i = [c for c in w.seg.candidates if "duhoux1997:pfx_i_to_in" in c.claims]
    assert with_i, "Duhoux's i- should be offered for a noun"
    assert with_i[0].category == "nominal"
    assert with_i[0].score_parts.get("slot_congruence", 0) > 0        # noun in a nominal slot


def test_candidates_never_coassert_exclusive_claims(pub_registry):
    from conftest import TEXTS
    from lina.conflicts import CompatGraph
    ids = ["davis2013", "thomas2020", "duhoux1997", "finkelberg2001", "owens1999", "valerio2007", "steele_meissner2017"]
    an = make_analyzer(pub_registry, ids)
    graph = CompatGraph([pub_registry[i] for i in ids])
    for name, txt in TEXTS.items():
        res = an.analyze(txt)
        for br in res.branches:
            for wr in br.words:
                if wr.seg is None:
                    continue
                for c in wr.seg.candidates:
                    cl = c.claims
                    for i, a in enumerate(cl):
                        for b in cl[i + 1:]:
                            assert graph.between(a, b) is None, (name, wr.token.key, a, b)


def test_finkelberg_and_thomas_never_merge_but_conflict_is_reported(pub_registry):
    an = make_analyzer(pub_registry, ["davis2013", "thomas2020", "finkelberg2001"])
    w = an.analyze("a-ta-i-*301-wa-ja").words[0]
    systems_per_candidate = [set(c.systems()) for c in w.seg.candidates]
    assert not any({"finkelberg2001"} & s and {"thomas2020", "davis2013"} & s for s in systems_per_candidate)
    assert any("finkelberg2001" in s for s in systems_per_candidate)
    assert any("thomas2020" in s for s in systems_per_candidate)
    kinds = {c.kind for c in w.seg.conflicts}
    assert "frame" in kinds


def test_finkelberg_boundary_inside_ti(pub_registry):
    an = make_analyzer(pub_registry, ["finkelberg2001"])
    w = an.analyze("a-na-ti-*301-wa-ja").words[0]
    top = [c for c in w.seg.candidates if "finkelberg2001:dat_loc_i" in c.claims][0]
    txt = [s.text for s in top.segments]
    assert txt[0].endswith("T…")                # residue a-na-t|
    assert any(s.role == "suffix" and "…I" in s.text for s in top.segments)


def test_lacuna_blocks_edge_claims(pub_registry):
    an = make_analyzer(pub_registry, ["davis2013", "thomas2020"])
    w = an.analyze("[…]-ta-i-*301-wa-ja").words[0]
    for c in w.seg.candidates:
        for s in c.segments:
            if s.role == "prefix":
                assert 0 not in [x["i"] for x in s.signs]      # nothing is read into the lost sign


def test_unknown_word_falls_back_to_unsegmented(pub_registry):
    an = make_analyzer(pub_registry, ["davis2013"])
    w = an.analyze("ku-ro").words[0]
    assert len(w.seg.candidates) >= 1
    assert w.seg.candidates[-1].segments[0].role == "residue"


def test_very_long_undivided_strings_do_not_explode(pub_registry):
    an = make_analyzer(pub_registry, ["davis2013", "thomas2020"])
    w = an.analyze("a-re-ne-si-di-*301-pi-ke-pa-ja-ta-ri-se-te-ri-mu-a-ja-ku").words[0]
    assert w.seg.skipped and w.seg.candidates
