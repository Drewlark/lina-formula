import json
import shutil
import subprocess
from pathlib import Path

import pytest

from lina.cli import main

from conftest import ROOT, PRIVATE
from test_systems_compat import write_system, CIT


def run_cli(capsys, *argv):
    rc = main(list(argv))
    out = capsys.readouterr()
    return rc, out.out, out.err


def test_cli_analyze_text_and_json(capsys):
    rc, out, _ = run_cli(capsys, "analyze", "A-TA-I-*301-WA-JA JA-DI-KI-TU", "--systems", "davis2013,thomas2020,duhoux1997", "--no-corpus")
    assert rc == 0 and "candidate 1" in out and "Thomas 2020" in out
    rc, out, _ = run_cli(capsys, "analyze", "a-ta-i-*301-wa-ja ja-di-ki-tu", "--systems", "davis2013,thomas2020", "--json", "--no-corpus")
    d = json.loads(out)
    assert d["tool"]["name"] == "lina-formula" and d["analyses"][0]["tokens"][0]["candidates"]
    seg = d["analyses"][0]["tokens"][0]["candidates"][0]["segments"][0]
    assert seg["values"][0]["system"] and seg["values"][0]["citation"]


def test_cli_systems_list_show_check(capsys):
    rc, out, _ = run_cli(capsys, "systems", "list")
    assert rc == 0 and "davis2013" in out and "thomas2020" in out
    rc, out, _ = run_cli(capsys, "systems", "show", "thomas2020")
    assert rc == 0 and "-si" in out and "Thomas 2020, pp." in out
    rc, out, _ = run_cli(capsys, "systems", "check")
    assert rc == 0 and "0 errors" in out


def test_cli_conflict_exit_code_and_branching(capsys, tmp_path):
    write_system(tmp_path, "s1", {"compatibility": {"excludes": [{"system": "s2", "reason": "rival", "basis": "author_stated", "citation": CIT}]}})
    write_system(tmp_path, "s2", {})
    rc, out, err = run_cli(capsys, "analyze", "ku-ro", "--systems", "s1,s2", "--systems-dir", str(tmp_path), "--no-corpus", "--on-conflict", "error")
    assert rc == 3 and "exclude each other" in err
    rc, out, _ = run_cli(capsys, "analyze", "ku-ro", "--systems", "s1,s2", "--systems-dir", str(tmp_path), "--no-corpus")
    assert rc == 0 and "SYSTEM CONFLICTS" in out and "ANALYSIS B1" in out and "ANALYSIS B2" in out


def test_cli_unknown_system_is_a_usage_error(capsys):
    rc, _, err = run_cli(capsys, "analyze", "ku-ro", "--systems", "nosuch", "--no-corpus")
    assert rc == 2 and "unknown system" in err


def test_cli_requires_text_or_doc(capsys):
    rc, _, err = run_cli(capsys, "analyze")
    assert rc == 2


# ------------------------------------------------------------------ repository hygiene
def _git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


@pytest.mark.skipif(shutil.which("git") is None or not (ROOT / ".git").exists(), reason="not a git checkout")
def test_private_module_and_db_are_gitignored_and_untracked():
    for p in ["systems/private/drew_vault/core/system.yaml", "systems/private/x/system.yaml",
              "lineara.db", "_data/lineara.db", "anything.sqlite", "lina.local.toml", "tests/test_private_local.py"]:
        assert _git("check-ignore", "-q", p).returncode == 0, f"{p} must be git-ignored"
    tracked = _git("ls-files").stdout.split("\n")
    for t in tracked:
        assert not t.startswith("systems/private/"), t
        assert not t.endswith((".db", ".sqlite", ".sqlite3")), t
        assert not t.startswith("tests/test_private_"), t
    res = subprocess.run([str(ROOT / "scripts" / "check_ignored.sh")], cwd=ROOT, capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
