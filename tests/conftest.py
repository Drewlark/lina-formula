"""Shared fixtures. Tests never require the corpus DB or the private module: those tests skip."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lina.analyzer import Analyzer  # noqa: E402
from lina.corpus import resolve_db_path  # noqa: E402
from lina.systems import load_systems  # noqa: E402

PUBLISHED = ROOT / "systems" / "published"
PRIVATE = ROOT / "systems" / "private"

# Formula texts as printed in Thomas 2020, Appendix 1 (pp. 18-20), normalised for typographic
# artefacts of the PDF (stray space in "[...]- qa", en-dash in "*314 -re"); word dividers kept.
TEXTS = {
    "IOZa2": "a-ta-i-*301-wa-ja ∙ ja-di-ki-tu ∙ ja-sa-sa-ra-[…………]-si [∙?] i-pi-na-ma ∙\nsi-ru-te ∙ ta-na-ra-te-u-ti-nu ∙ i-[…",
    "PKZa11": "a-ta-i-*301-wa-e ∙ a-di-ki-te-te [......]-ṛẹ ∙ pi-te-ṛị ∙ a-ko-ạ-ṇẹ ∙ ạ-sa-sa-ra-me ∙\nu-na-ru-ka-na-ti ∙ i-pi-ṇạ-ṃị-ṇạ […]-si-ru-[...] ∙ i-na-ja-pa-qa",
    "KOZa1": "a-ta-i-*301-wa-ja tu-ru-sa ∙ ḍụ-*314-ṛẹ ∙ i-da-a ∙ u-na-ka-na-si ∙ i-pi-na-ma\n∙ si-ru-te",
    "TLZa1": "a-ta-i-*301-wa-ja ∙ o-su-qa-re ∙ ja-sa-sa-ra-me ∙ u-na-ka-[…………]-na-ma\nsi-ṛụ-[…]",
    "APZa2": "...]-na-si ∙ i-pi-na-ma [………]-ị-ku-pa3-na-tu-na-te\n...]-pi-mi-na-te ∙ i-na-ja-re-ṭạ-[…]-qa ∙",
    "SYZa2": "a-ta-i-*301-wa-ja ∙ ja-su-ma-tu OLIV ∙ u-na-ka-na-si OLE a-ja",
}

PUBLISHED_IDS = ["davis2013", "thomas2020", "duhoux1997", "finkelberg2001", "owens1999",
                 "steele_meissner2017", "younger_gorila", "valerio2007"]


@pytest.fixture(scope="session")
def pub_registry():
    return load_systems(only_dirs=[PUBLISHED])


@pytest.fixture(scope="session")
def full_registry():
    return load_systems()


@pytest.fixture(scope="session")
def db_path():
    p = resolve_db_path(None)
    if p is None or not p.exists():
        pytest.skip("no corpus database configured ($LINA_DB / lina.local.toml)")
    return p


@pytest.fixture(scope="session")
def private_registry():
    if not (PRIVATE / "drew_vault").exists():
        pytest.skip("private module systems/private/drew_vault not present (gitignored)")
    return load_systems()


def make_analyzer(reg, systems, **kw):
    kw.setdefault("use_corpus", False)
    return Analyzer(systems, registry=reg, **kw)


@pytest.fixture
def analyzer_factory(pub_registry):
    def f(systems=None, **kw):
        return make_analyzer(pub_registry, systems or ["davis2013", "thomas2020", "duhoux1997"], **kw)
    return f


def words_by_key(analysis, branch=0):
    return {t.token.key: t for t in analysis.branches[branch].words if t.token.kind == "word"}
