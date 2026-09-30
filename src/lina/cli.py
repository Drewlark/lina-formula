"""Command line interface: ``lina analyze``, ``lina systems``, ``lina corpus``."""
from __future__ import annotations

import argparse
import json
import sys

from .analyzer import Analyzer, ConflictError
from .corpus import Corpus, resolve_db_path
from .systems import format_citation, load_systems


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--systems", "-s", help="comma-separated system ids (also: all | published | private). "
                                          "Default: all published systems")
    p.add_argument("--systems-dir", action="append", default=None, help="extra directory to scan for systems")
    p.add_argument("--db", help="path to the SQLite corpus (else $LINA_DB or lina.local.toml)")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="lina", description="Analyzer for Linear A libation-formula inscriptions: every word "
                                 "and morpheme tagged with the values proposed in the scholarship, each cited.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("analyze", help="analyze a formula text or a database document")
    a.add_argument("text", nargs="?", help="transliteration ('-' reads stdin)")
    a.add_argument("--doc", help="document id in the database, e.g. IOZa2 or 'IO Za 2'")
    _add_common(a)
    a.add_argument("--json", action="store_true", help="JSON output (for LLM consumption)")
    a.add_argument("--both", action="store_true", help="print text, then JSON")
    a.add_argument("--out", help="write output to this file instead of stdout")
    a.add_argument("--no-corpus", action="store_true", help="skip corpus attestation checks")
    a.add_argument("--max-candidates", type=int, default=3, help="candidates shown per word in text output (default 3)")
    a.add_argument("--all-candidates", action="store_true", help="show every candidate")
    a.add_argument("--on-conflict", choices=("branch", "error"), default="branch",
                   help="what to do if enabled systems exclude each other (default: analyze each conflict-free branch separately)")
    a.add_argument("--strict", action="store_true", help="do not auto-enable required systems")
    a.add_argument("--no-repair-linebreaks", action="store_true", help="do not rejoin words split at line breaks")

    s = sub.add_parser("systems", help="inspect systems")
    ss = s.add_subparsers(dest="scmd", required=True)
    l = ss.add_parser("list", help="list systems")
    _add_common(l)
    sh = ss.add_parser("show", help="print a system's inventory with citations")
    sh.add_argument("id")
    sh.add_argument("--json", action="store_true")
    _add_common(sh)
    ck = ss.add_parser("check", help="validate all system files; non-zero exit on errors")
    _add_common(ck)

    c = sub.add_parser("corpus", help="query the local corpus database")
    cs = c.add_subparsers(dest="ccmd", required=True)
    cd = cs.add_parser("doc", help="show a document's transcription and quirk warnings")
    cd.add_argument("id")
    cf = cs.add_parser("find", help="documents attesting a word (hyphenated sign key)")
    cf.add_argument("key")
    cs.add_parser("stats", help="corpus size")
    for x in (cd, cf, cs.choices["stats"]):
        x.add_argument("--db")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    try:
        if args.cmd == "analyze":
            return _analyze(args)
        if args.cmd == "systems":
            return _systems(args)
        if args.cmd == "corpus":
            return _corpus(args)
    except ConflictError as ex:
        print(f"lina: conflict: {ex}", file=sys.stderr)
        for c in ex.conflicts:
            print("  - " + json.dumps(c, ensure_ascii=False), file=sys.stderr)
        return 3
    except (KeyError, FileNotFoundError) as ex:
        print(f"lina: {ex}", file=sys.stderr)
        return 2
    return 0


def _analyze(args) -> int:
    text = args.text
    if text == "-":
        text = sys.stdin.read()
    if not text and not args.doc:
        print("lina analyze: give a TEXT or --doc ID", file=sys.stderr)
        return 2
    an = Analyzer(args.systems, db=args.db, use_corpus=not args.no_corpus, on_conflict=args.on_conflict,
                  strict=args.strict, repair_linebreaks=not args.no_repair_linebreaks,
                  extra_system_dirs=args.systems_dir)
    res = an.analyze_doc(args.doc) if args.doc else an.analyze(text)
    mc = None if args.all_candidates else args.max_candidates
    if args.json:
        out = res.to_json()
    else:
        out = res.to_text(max_candidates=(10**6 if args.all_candidates else args.max_candidates))
        if args.both:
            out += "\n" + res.to_json()
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(out)
    else:
        print(out)
    return 0


def _systems(args) -> int:
    reg = load_systems(getattr(args, "systems_dir", None))
    if args.scmd == "list":
        for sid in reg.ids():
            s = reg[sid]
            at = s.attribution
            who = "; ".join(at.get("authors", [])) if at.get("authors") else "?"
            ex = [e.get("system") or e.get("claim") for e in (s.compat.get("excludes") or [])]
            print(f"{sid:22s} {s.kind:9s} {who} ({at.get('year', '?')})  "
                  f"morph={sum(1 for e in s.entries if e.kind == 'morpheme')} lex={sum(1 for e in s.entries if e.kind == 'lexeme')}"
                  + (f"  excludes: {', '.join(x for x in ex if x)}" if ex else ""))
        for e in reg.errors:
            print("ERROR", e, file=sys.stderr)
        return 0
    if args.scmd == "show":
        s = reg[args.id]
        if args.json:
            print(json.dumps({"summary": s.summary(), "entries": [
                {"id": e.id, "kind": e.kind, "form": e.form, "position": e.position, "category": e.category,
                 "gloss": e.gloss, "status": e.status, "citation": e.citation} for e in s.entries]},
                ensure_ascii=False, indent=2, default=str))
            return 0
        print(f"{s.id}: {s.name}  [{s.kind}]")
        print("  attribution:", json.dumps(s.attribution, ensure_ascii=False))
        for e in s.entries:
            print(f"  - {e.kind:8s} {e.form:24s} {e.position:8s} {e.category:10s} {e.status:11s} {e.gloss[:70]}")
            print(f"      {format_citation(e.citation)}")
        return 0
    if args.scmd == "check":
        issues = reg.validate()
        errs = 0
        for i in issues:
            if i.level != "info":
                print(i)
            errs += i.level == "error"
        for e in reg.errors:
            print("[error]", e)
            errs += 1
        n_info = sum(1 for i in issues if i.level == "info")
        print(f"{len(reg.systems)} systems, {errs} errors, {sum(1 for i in issues if i.level == 'warn')} warnings, {n_info} notices")
        return 1 if errs else 0
    return 0


def _corpus(args) -> int:
    p = resolve_db_path(args.db)
    if p is None or not p.exists():
        print("lina corpus: no database (use --db, $LINA_DB or lina.local.toml)", file=sys.stderr)
        return 2
    c = Corpus(p)
    if args.ccmd == "doc":
        from .corpus import doc_warnings, repair_linebreaks
        from .parse import parse_text
        d = c.get_doc(args.id)
        print(d.id, d.site, d.category)
        print(d.text)
        toks, _ = parse_text(d.text)
        toks, w1 = repair_linebreaks(toks, d.id, set(), True)
        for w in w1 + doc_warnings(d, toks):
            print(f"[{w.level}] {w.code}: {w.message}")
    elif args.ccmd == "find":
        print(", ".join(c.attested(args.key.upper())) or "(not attested)")
    elif args.ccmd == "stats":
        print(f"{len(c.doc_ids())} documents, {c.word_types()} word types (clean)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
