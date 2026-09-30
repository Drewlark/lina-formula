"""Tests that need the local corpus database (skipped when it is not configured)."""
import pytest

from lina.analyzer import Analyzer
from lina.corpus import Corpus

from conftest import PUBLISHED_IDS, words_by_key

pytestmark = pytest.mark.usefixtures("db_path")


@pytest.fixture(scope="module")
def corpus(db_path):
    return Corpus(db_path)


@pytest.fixture(scope="module")
def an(db_path, pub_registry):
    return Analyzer(["davis2013", "thomas2020", "duhoux1997"], registry=pub_registry, db=db_path)


def test_doc_id_forms_resolve(corpus):
    ids = {corpus.resolve(x) for x in ("IOZa2", "IO Za 2", "io za 2", "IO-Za-2")}
    assert ids == {"IOZa2"}
    with pytest.raises(KeyError):
        corpus.get_doc("NoSuch 99")


def test_load_io_za_2_from_db(an):
    res = an.analyze_doc("IO Za 2")
    assert res.input["source"] == "db" and res.input["doc"]["id"] == "IOZa2"
    words = words_by_key(res)
    assert "A-TA-I-*301-WA-JA" in words and "SI-RU-TE" in words
    assert words["A-TA-I-*301-WA-JA"].seg.candidates[0].attestation is not None


def test_linebreak_quirk_pk_za_11_repaired_with_warning(an):
    res = an.analyze_doc("PKZa11")
    w = [x for x in res.warnings if x.code == "LINEBREAK_SPLIT_REPAIRED"]
    assert w and "SA-SA-RA-ME" in w[0].message
    assert "A-SA-SA-RA-ME" in words_by_key(res)
    joined = [t for t in res.branches[0].words if t.token.joined_from]
    assert joined[0].token.joined_from == ["A", "SA-SA-RA-ME"]


@pytest.mark.parametrize("doc,joined", [("KNZa10", "JA-SA-SA-RA-MA-NA"), ("IOZa16", "JA-SA-SA-RA-ME"),
                                        ("IOZa12", "JA-SA-SA-RA-ME"), ("PKZa11", "A-SA-SA-RA-ME")])
def test_all_four_known_linebreak_docs(an, doc, joined):
    res = an.analyze_doc(doc)
    keys = [w.token.key for w in res.branches[0].words if w.token.kind == "word"]
    assert joined in keys, keys
    assert any(w.code == "LINEBREAK_SPLIT_REPAIRED" for w in res.warnings)


def test_repair_can_be_disabled(db_path, pub_registry):
    an = Analyzer(["davis2013"], registry=pub_registry, db=db_path, repair_linebreaks=False)
    res = an.analyze_doc("IOZa16")
    keys = [w.token.key for w in res.branches[0].words if w.token.kind == "word"]
    assert "JA-SA-SA-RA" in keys and "ME" in keys


def test_undivided_inscription_po_zc_1_warns(an):
    res = an.analyze_doc("POZc1")
    assert any(w.code == "UNDIVIDED" for w in res.warnings)
    assert res.branches[0].words[0].token.undivided


def test_zu_is_ab79_warning(an):
    res = an.analyze_doc("KO(?)Zf2")
    assert any(w.code == "AB79_ZU" for w in res.warnings)
    res2 = an.analyze("a-*79-ra")
    assert any(w.code == "AB79_ZU" for w in res2.warnings)


def test_corpus_attestation_excludes_false_bare_stems(corpus):
    # SA-SA-RA-ME is attested bare (KH Zc 106); JA-SA-SA-RA exists only as a line-break fragment (IO Za 16)
    assert "KHZc106" in corpus.attested("SA-SA-RA-ME")
    assert corpus.attested("JA-SA-SA-RA") == []
    # the ligature I+*301 on nodule HT Wa 1022 counts as evidence that i-*301 is a word (Thomas p. 3; Davis p. 38 n. 16)
    assert any(d.startswith("HTWa1022") for d in corpus.attested("I-*301"))


def test_own_document_never_supports_itself(corpus):
    docs = corpus.attested("U-NA-KA-NA-SI", exclude_doc="KOZa1")
    assert "KOZa1" not in docs and docs


def test_bare_stem_support_ranks_jasasarame_cut(an):
    res = an.analyze_doc("TLZa1")
    w = words_by_key(res)["JA-SA-SA-RA-ME"]
    top = w.seg.candidates[0]
    assert top.attestation["stem"]["attested_bare"] is True
    assert [s.text for s in top.segments][-1] == "SA-SA-RA-ME"


def test_all_libation_docs_analyze_without_error_and_never_coassert(db_path, pub_registry):
    from lina.conflicts import CompatGraph
    ids = PUBLISHED_IDS
    an = Analyzer(ids, registry=pub_registry, db=db_path)
    graph = CompatGraph([pub_registry[i] for i in ids])
    docs = an.corpus.libation_docs()
    assert len(docs) > 25
    for d in docs:
        res = an.analyze_doc(d)
        assert res.to_json()
        for br in res.branches:
            for wr in br.words:
                if wr.seg:
                    for c in wr.seg.candidates:
                        cl = c.claims
                        for i, a in enumerate(cl):
                            for b in cl[i + 1:]:
                                assert graph.between(a, b) is None, (d, wr.token.key, a, b)


def test_db_never_needed_for_text_input(pub_registry):
    an = Analyzer(["davis2013"], registry=pub_registry, use_corpus=False)
    assert an.analyze("a-ta-i-*301-wa-ja").words[0].seg.candidates[0].attestation is None
