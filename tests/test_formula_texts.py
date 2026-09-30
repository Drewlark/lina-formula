"""Real formula texts: IO Za 2, PK Za 11, KO Za 1, TL Za 1, AP Za 2, SY Za 2 (Thomas 2020, App. 1)."""
import pytest

from conftest import TEXTS, make_analyzer, words_by_key

DAVIS = ["davis2013", "thomas2020", "duhoux1997"]


def best_slots(res, branch=0):
    """token key -> set of slots in the best alignment (first template)."""
    out = {}
    for wr in res.branches[branch].words:
        if wr.token.kind not in ("word", "logogram"):
            continue
        s = {x["slot"] for x in wr.slots if x["best_alignment"]}
        out[wr.token.raw if wr.token.kind == "logogram" else wr.token.key] = s
    return out


@pytest.fixture
def an(pub_registry):
    return make_analyzer(pub_registry, DAVIS)


def test_io_za_2(an):
    res = an.analyze(TEXTS["IOZa2"])
    bs = best_slots(res)
    assert bs["A-TA-I-*301-WA-JA"] == {"V"}
    assert bs["JA-DI-KI-TU"] == {"S"}
    assert bs["JA-SA-SA-RA-[…]-SI"] == {"O"}
    assert bs["I-PI-NA-MA"] == {"O2"}
    assert bs["SI-RU-TE"] == {"Mod"}
    # ta-na-ra-te-u-ti-nu lies outside Davis's frame; Thomas (p. 16) still tags it a verb with root ra-te
    assert bs["TA-NA-RA-TE-U-TI-NU"] == {"(outside template)"}
    top = words_by_key(res)["TA-NA-RA-TE-U-TI-NU"].seg.candidates[0]
    assert [s.text for s in top.segments] == ["TA", "NA", "RA-TE", "U", "TI", "NU"]
    assert res.to_dict()["analyses"][0]["alignments"][0]["order"] == "VSO"


def test_pk_za_11_two_dedicants_and_indirect_object(an):
    res = an.analyze(TEXTS["PKZa11"])
    bs = best_slots(res)
    assert bs["A-TA-I-*301-WA-E"] == {"V"}
    assert bs["A-DI-KI-TE-TE"] == {"I"}
    assert bs["PI-TE-RI"] == {"S"} and bs["A-KO-A-NE"] == {"S"}
    assert bs["A-SA-SA-RA-ME"] == {"O"}
    assert bs["U-NA-RU-KA-NA-TI"] == {"V2"}
    assert bs["I-PI-NA-MI-NA"] == {"O2"}
    assert res.to_dict()["analyses"][0]["alignments"][0]["order"] == "V-I-S-O"
    # Thomas 2020, p. 12-13: -ti after -na-, infix -ru-
    v2 = words_by_key(res)["U-NA-RU-KA-NA-TI"].seg.candidates[0]
    claims = set(v2.claims)
    assert "thomas2020:sfx_ti_verbal" in claims and "thomas2020:root_ka_na" in claims
    # plural -(V)na on i-pi-na-mi-na (Thomas p. 10)
    pl = words_by_key(res)["I-PI-NA-MI-NA"]
    assert any("thomas2020:pl_Vna" in c.claims for c in pl.seg.candidates)


def test_ko_za_1_ida_as_object(an):
    res = an.analyze(TEXTS["KOZa1"])
    bs = best_slots(res)
    assert bs["TU-RU-SA"] == {"S"}
    assert bs["DU-*314-RE"] == {"I"}
    assert bs["I-DA-A"] == {"O"}                       # Davis 2013, pp. 45-46
    assert res.to_dict()["analyses"][0]["alignments"][0]["order"] == "V-S-I-O"
    ida = words_by_key(res)["I-DA-A"]
    assert any(v.entry.id == "idaa_object" for v in ida.seg.word_values)


def test_tl_za_1_with_lacunae(an):
    res = an.analyze(TEXTS["TLZa1"])
    bs = best_slots(res)
    assert bs["A-TA-I-*301-WA-JA"] == {"V"} and bs["O-SU-QA-RE"] == {"S"}
    assert bs["JA-SA-SA-RA-ME"] == {"O"}
    assert bs["U-NA-KA-[…]-NA-MA"] == {"V2"}
    assert bs["SI-RU-[…]"] == {"Mod"}
    codes = [w.code for w in res.warnings]
    assert codes.count("LACUNA") >= 2


def test_ap_za_2_fragment(an):
    res = an.analyze(TEXTS["APZa2"])
    words = words_by_key(res)
    # the broken word: lacuna + uncertain i- + ku-pa3-na-tu-na-te (Thomas 2020, p. 18)
    key = "[…]-I-KU-PA3-NA-TU-NA-TE"
    assert key in words
    top = words[key].seg.candidates[0]
    claims = set(top.claims)
    assert {"thomas2020:pl_Vna", "thomas2020:sfx_te_ti_from"} <= claims          # -na + -te (pp. 10-11)
    assert "duhoux1997:pfx_i_to_in" not in claims                                # nothing is read into the lost edge
    # the same word complete: i- (Duhoux) + ku-pa3-na-tu + -na + -te
    top2 = make_analyzer(res_registry(an), DAVIS).analyze("i-ku-pa3-na-tu-na-te").words[0].seg.candidates[0]
    assert [s.text for s in top2.segments] == ["I", "KU-PA3-NA-TU", "NA", "TE"]
    assert {"duhoux1997:pfx_i_to_in", "thomas2020:pl_Vna", "thomas2020:sfx_te_ti_from"} <= set(top2.claims)
    assert any(k.startswith("I-NA-JA-RE") for k in words)


def res_registry(an):
    return an.registry


def test_sy_za_2_commodity_slots(an):
    res = an.analyze(TEXTS["SYZa2"])
    d = res.to_dict()["analyses"][0]
    toks = d["tokens"]
    by_raw = {t["raw"]: t for t in toks}
    assert {s["slot"] for s in by_raw["OLIV"]["slots"] if s["best_alignment"]} == {"O"}
    assert {s["slot"] for s in by_raw["OLE"]["slots"] if s["best_alignment"]} == {"O2"}
    assert {s["slot"] for s in words_by_key(res)["A-JA"].slots if s["best_alignment"]} == {"Mod"}
    assert {s["slot"] for s in words_by_key(res)["JA-SU-MA-TU"].slots if s["best_alignment"]} == {"S"}
    rem = {r["id"] for r in words_by_key(res)["JA-SU-MA-TU"].reminders}
    assert "oliv_vs_re" in rem and "oliv_re_ambiguity" in rem     # OLIV / RE ambiguity (Davis p. 39-40; Thomas n. 7)


def test_every_tag_carries_system_and_citation(pub_registry):
    an = make_analyzer(pub_registry, list(pub_registry.ids()))
    for txt in TEXTS.values():
        d = an.analyze(txt).to_dict()
        for br in d["analyses"]:
            for t in br["tokens"]:
                for c in t.get("candidates", []):
                    for s in c["segments"]:
                        for v in s["values"]:
                            assert v["system"] and v["citation"]["ref"] and v["citation_text"]
                for v in t.get("word_values", []):
                    assert v["system"] and v["citation_text"]
                for s in t.get("slots", []):
                    assert s["template"] and s["citation_text"]
                for r in t.get("reminders", []):
                    assert r["system"] and r["citation_text"]


def test_unverified_pages_are_marked_not_guessed(pub_registry):
    """Claims cited at second hand or without a page must say so."""
    seen = 0
    for s in pub_registry.systems.values():
        for e in s.entries:
            c = e.citation
            if c.get("via"):
                assert c["page_status"] in ("cited_via", "unverified")
                seen += 1
            if "pages" not in c:
                assert c["page_status"] in ("unverified", "n/a")
    assert seen > 5
