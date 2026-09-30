from lina.parse import parse_text, build_items
from lina.signs import make_sign, canonical_sign_name

from conftest import TEXTS


def kinds(toks):
    return [t.kind for t in toks]


def test_basic_words_and_dividers():
    toks, _ = parse_text("A-TA-I-*301-WA-JA · JA-DI-KI-TU • JA-SA-SA-RA-ME | U-NA-KA-NA-SI")
    assert [t.key for t in toks] == ["A-TA-I-*301-WA-JA", "JA-DI-KI-TU", "JA-SA-SA-RA-ME", "U-NA-KA-NA-SI"]


def test_lowercase_and_subscripts_normalised():
    toks, _ = parse_text("ku-pa₃-na-tu qe-ra₂-u pu2")
    assert toks[0].key == "KU-PA3-NA-TU"
    assert toks[1].key == "QE-RA2-U"
    assert toks[2].key == "PU2"


def test_lacunae_forms():
    toks, _ = parse_text("[…] [lac] [....] ...]-ta-nu ta-[…]-nu [?] [c.8 signs]")
    assert kinds(toks) == ["lacuna", "lacuna", "lacuna", "word", "word", "lacuna", "lacuna"]
    assert toks[3].open_left and toks[3].signs[0].is_lac
    assert toks[4].has_lacuna and not toks[4].open_left and not toks[4].open_right


def test_lacuna_inside_word_and_brackets_with_dividers():
    toks, _ = parse_text("ja-sa-sa-ra-[…………]-si [∙?] i-pi-na-ma")
    assert toks[0].key == "JA-SA-SA-RA-[…]-SI"
    assert toks[1].kind == "lacuna"
    assert toks[2].key == "I-PI-NA-MA"


def test_restored_signs_in_brackets():
    toks, _ = parse_text("ja-[di]-ki-tu")
    assert toks[0].key == "JA-DI-KI-TU"
    assert toks[0].signs[1].restored


def test_dotted_uncertain_signs():
    toks, _ = parse_text("ạ-ṭạ-i-*301-wa-ja ṭị-ṛẹ")
    w = toks[0]
    assert w.key == "A-TA-I-*301-WA-JA"
    assert [s.uncertain for s in w.signs] == [True, True, False, False, False, False]
    assert toks[1].key == "TI-RE" and all(s.uncertain for s in toks[1].signs)


def test_numbered_sign_dots_on_digits():
    toks, _ = parse_text("ḍụ-*3̣1̣4-ṛẹ")
    assert toks[0].key == "DU-*314-RE"


def test_numerals_and_logograms():
    toks, _ = parse_text("a-ta-i-*301-wa-ja OLE 1/2 GRA+PA 3 VIN 32 ¼ VIR+[?]")
    assert kinds(toks) == ["word", "logogram", "numeral", "logogram", "numeral", "logogram", "numeral", "numeral", "logogram"]
    assert toks[2].raw == "1/2"


def test_glued_logogram_is_split():
    toks, _ = parse_text("ja-su-ma-tu-OLIV 1 u-na-ka-na-si-OLE")
    assert kinds(toks) == ["word", "logogram", "numeral", "word", "logogram"]
    assert toks[0].key == "JA-SU-MA-TU" and toks[1].glued and toks[1].raw == "OLIV"
    assert toks[3].key == "U-NA-KA-NA-SI" and toks[4].glued


def test_commodity_items_for_slots():
    toks, _ = parse_text(TEXTS["SYZa2"])
    items = build_items(toks)
    assert [i["type"] for i in items] == ["word", "word", "commodity", "word", "commodity", "word"]


def test_line_breaks_flagged():
    toks, _ = parse_text("a-ta i-pi\nna-ma si-ru")
    ends = [t.key for t in toks if t.line_end]
    starts = [t.key for t in toks if t.line_start]
    assert ends == ["I-PI"]
    assert starts == ["NA-MA"]


def test_ab79_aliases_are_one_opaque_sign():
    for alias in ("ZU", "zu", "AB79", "*79", "AB079"):
        assert canonical_sign_name(alias) == "*79"
    s = make_sign("zu")
    assert s.C is None and s.V is None and "AB79" in s.flags


def test_star301_has_no_phonetic_content():
    s = make_sign("*301")
    assert s.C is None and s.V is None and s.kind == "numbered"


def test_cv_decomposition():
    s = make_sign("ja")
    assert (s.C, s.V) == ("J", "A")
    s = make_sign("i")
    assert (s.C, s.V) == ("", "I")
    s = make_sign("nwa")
    assert (s.C, s.V) == ("NW", "A")


def test_bare_numerals_do_not_become_commodity_items():
    toks, _ = parse_text("1 2 OLE 3")
    items = build_items(toks)
    assert [i["type"] for i in items] == ["other", "commodity"]


def test_unknown_signs_are_warned(pub_registry):
    from conftest import make_analyzer
    res = make_analyzer(pub_registry, ["davis2013"]).analyze("xx-ta a-ta")
    assert [w.code for w in res.warnings].count("UNKNOWN_SIGN") == 1
