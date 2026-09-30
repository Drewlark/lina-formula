# lina-formula

A modular analyzer for **Linear A libation-formula inscriptions**.

Plug in a formula text (or a document id from a local corpus database) and get **every word and every
morphological segment tagged with the values proposed in the scholarship, each value carrying its
system id and a citation** (author, year, work, page). Nobody has to remember every proposal up front,
and the tool never silently merges incompatible hypotheses.

```
$ lina analyze "A-TA-I-*301-WA-JA JA-DI-KI-TU JA-SA-SA-RA-ME U-NA-KA-NA-SI I-PI-NA-MA SI-RU-TE" \
      --systems davis2013,thomas2020,duhoux1997
[0] A-TA-I-*301-WA-JA
    slot* V (verb (seq. 1)) [davis2013:libation_formula] ... -- Davis 2013, pp. 38-39
    candidate 1: a/ja- + -ta- + i-*301 + -wa-/-u- + -ja   [score +1.08 ...; category verbal]
        A  <prefix>   [thomas2020] a/ja- (verbal): verbal prefix, function undetermined ... -- Thomas 2020, pp. 3, 14, 17  {tentative}
        TA <prefix>   [thomas2020] -ta- ... -- Thomas 2020, pp. 3, 14-15
        I-*301 <root> [davis2013] ... 'gives' (vel sim.) -- Davis 2013, pp. 38-39, 41
                      [duhoux1997] ... 'gift, give' -- Duhoux 1992, p. 80 [cited via Davis 2013, p. 38 n. 15]
                      [thomas2020] ... -- Thomas 2020, pp. 3-4
        ...
```

## Install and run

```
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'
lina analyze "a-ta-i-*301-wa-ja ja-di-ki-tu ..." --systems davis2013,thomas2020,duhoux1997
lina analyze --doc IOZa2                       # text from the local database (see below)
lina analyze --doc "IO Za 2" --json            # JSON for LLM consumption
lina analyze --doc PKZa11 --systems all        # every discovered system (conflicting ones run as separate branches)
lina systems list | show ID | check            # inspect / validate systems
lina corpus doc PKZa11 | find SA-SA-RA-ME | stats
pytest                                         # ~80 tests; tests needing the database or the private module skip when those are absent
```

Python API:

```python
from lina import Analyzer
an = Analyzer(["davis2013", "thomas2020", "duhoux1997"], db="/path/to/lineara.db")   # db optional
res = an.analyze("a-ta-i-*301-wa-ja ja-di-ki-tu ...")          # or an.analyze_doc("IOZa2")
res.to_text(); res.to_json(); res.words[0].seg.candidates[0].segments[2].values[0].entry.citation
```

## Input

Standard transliteration: signs joined by hyphens, words separated by spaces or `·` `•` `∙` `|` `𐄁`,
lines by a newline or a spaced `/`. Accepted: lower or upper case; subscripts (`PA₃` = `PA3`); numbered
signs `*301`; lacunae `[…]` `[...]` `[lac]` `[?]` `...]` `[c.8 signs]` (also inside words:
`ja-sa-[…]-me`); restored signs `[di]`; dotted/uncertain signs (`ṭạ`, `ḍụ-*3̣1̣4`); numerals and fractions
(`1`, `1/2`, `¼`); logograms and ligatures (`OLE`, `OLIV`, `VIN`, `GRA+PA`, `OLE+KI`, `VIR+[?]`), including
a logogram written without a divider after a word (`ja-su-ma-tu-OLIV`, split off and slotted as a
commodity phrase). `ZU` / `AB79` / `*79` are one **opaque** sign (see warnings).

## Architecture

```
src/lina/
  signs.py       sign names, C/V decomposition (Linear B values by convention), *NNN and AB79 as opaque
  parse.py       text -> tokens (words, logograms, numerals, lacunae); items for slot alignment
  spelling.py    spelling atoms, sign-internal boundaries (T* / ^I), equivalence expansion
  systems.py     system discovery, YAML/JSON/TOML loading, validation, citation normalisation
  conflicts.py   requires / extends / excludes at system, frame and claim level; branches
  segment.py     segmentation engine, candidate ranking, corpus attestation, atomic-lexeme conflicts
  slots.py       slot templates (e.g. Davis's VSO frame) and word-to-slot alignment (DP)
  reminders.py   declarative reminders, pattern tags, hooks
  corpus.py      read-only SQLite access, quirk handling (line-break splits, undivided strings)
  analyzer.py    orchestration, branches, JSON model      report.py   text rendering      cli.py
systems/
  published/<id>/system.yaml    published scholarship only (committed)
  private/...                   local research hypotheses (GITIGNORED, never committed)
  _template/system.yaml         annotated skeleton for a new system
tests/  scripts/check_ignored.sh (+ .git/hooks/pre-commit)
```

**Pipeline.** parse -> repair database quirks -> per word: enumerate `prefix* core suffix*` parses using
the enabled systems' inventories (boundaries may fall *inside* a CV sign) -> group compatible values on
each segment -> rank -> align words to slot templates -> re-rank by slot/category congruence -> attach
reminders, pattern tags, hook tags -> JSON / text.

**Ranking** (all components are printed in `score_parts`): *corpus* support (does the stem, or the word
without an affix, occur as an independent word elsewhere in the database, excluding the document being
analysed and known artefacts? stems of >= 3 signs count fully; 2-sign remainders collide by chance and
count almost nothing; 1-sign none; a word with a paradigm partner adds a little), *tier* (the author's own
status: established > proposed > tentative > speculative > withdrawn), *coverage* (share of signs
explained), a penalty for cuts with no support, and *slot congruence* (a nominal reading in a nominal
slot, etc.). The unsegmented word is always listed. Without a database only tier/coverage/slot count.

**Sign-internal boundaries.** Linear A segments need not fall on sign boundaries. A spelling atom `T*`
takes only the consonant of a CV sign and donates its vowel to the next morpheme, which spells it `^I`.
So `a-na-ti-*301-wa-ja` is analysed `a- + na- + t- + i-*301 ...` with TI split (`part: C` / `part: V` in
the JSON), and `KU-PA3-NU` / `KU-PA3-NA-TU` can be cut `kupan- + -u` / `kupan- + -atu`. A system's
*equivalences* add respellings to every enabled system's morphemes (e.g. word-final `ME` for `MA-I`
/mai/; `*301` for `MA-WA`; `ja/a`, `wa/u` glides), each reported as `via_equivalence`.

## Mixtures and conflicts: nothing incompatible is ever co-asserted

Every morpheme, lexeme, template, pattern tag and equivalence is a *claim* `system:id`. Systems declare
`requires` (auto-enabled), `extends` (soft dependency, notice if absent) and `excludes`, at three levels:

| level | declared as | what the analyzer does |
|---|---|---|
| **system** | `compatibility.excludes: [{system: X}]` | the systems are never in one analysis: one **branch** per maximal conflict-free subset of the enabled systems (`--on-conflict error` refuses instead, exit code 3) |
| **frame** | `{scope: candidate, system: X}` | the systems coexist, but their entries are never combined inside one candidate for a word (e.g. Finkelberg's cut before `*301` vs the root `i-*301` of Davis/Thomas) |
| **claim** | entry/claim/pattern-tag `excludes: [sys:claim ...]`, `alt_group` | the two claims land in **different candidates**; the word's `conflicts` list them, each with reason, basis (`author_stated` / `modelling_choice` / `alternative_group`) and citation |

An entry with `atomic: true` asserts "this word is ONE lexeme" and so excludes every segmentation that
cuts it (a West-Semitic reading of *ja-sa-sa-ra-me* as one lexeme vs a (j)a- + stem cut). Claims that
merely *gloss* a word (`atomic: false`) attach to any compatible candidate. Property tests check on every
formula document that no output candidate contains an excluded pair.

Segments show **all** compatible proposals side by side: e.g. the root `i-*301` carries a Davis, a Duhoux
and a Thomas value, each with its own page citation.

## Slots

`slot_templates` list slots with anchors (regexes over the hyphenated key, whole-word lexeme claims,
`commodity` phrases), and alternative orders (VSO, V-I-S-O, V-S-I-O, V-I-O-S, VOS, OVS ...). Alignment is
a small dynamic program; each word gets its candidate slot(s), the orders licensing them, evidence and the
template's citation (`slots` in the JSON; `*` marks membership in a best alignment). A template can extend
another (`extends` + `insert`). Words outside a frame are reported as `(outside template)`.

## Warnings and reminders

Tool warnings (`warnings`, source `lina-core`): `LINEBREAK_SPLIT_REPAIRED` / `LINEBREAK_SPLIT` (the
database splits words at line breaks: KN Za 10, IO Za 16, IO Za 12, PK Za 11 are known; fragments are
rejoined when the registry or a known word licenses it, and fragments at the line edges of those documents
are excluded from corpus evidence so they cannot create false bare stems), `UNDIVIDED` (undivided
inscriptions are stored as one "word": PO Zc 1, KN Zf 13, ...), `AB79_ZU` ("ZU" is AB79, value undetermined),
`LACUNA`, `NO_CORPUS`.
Systems can register **reminders** that fire on matching input (regex over the key, a sign, a slot, a
candidate claim, a document id, or always), e.g. *glides are optional (ja/a, wa/u)*, *the OLIV/RE
ambiguity on SY Za 2*, or a system's own cautions; each carries its citation.

## Systems shipped (published; all citations checked against the PDFs unless marked)

| id | encodes | notes |
|---|---|---|
| `davis2013` | VSO slot frame and orders (VOS, OVS), sequence 1 = verb with root i-*301, `(j)a-` on the proper noun (n. 29), i-da-a as object, dedicant/indirect-object readings, `*314` = PU2 | Kadmos 52, pp. 35-52; read on page images (pp. 40, 42-46) |
| `thomas2020` | verb: root i-*301, prefixes a/ja-, -ta-, -na-, -t-, suffixes -wa/-u, -ja, -si, -ti, -nu, -e, -de-ka, infix/prefix -ru-, root ra-te (p. 16); noun: plural -(V)na, -te/-ti "from/of" (after Valerio 2007), dative -e?, ku-pa3-na-tu + -na + -te (pp. 10-11); prefix i- discussed | Kadmos 59; printed pages; pp. 3 and 16 checked on page images |
| `duhoux1997` | prefix i- "to/in" (i-da-ma-te ~ da-ma-te), dedicant slot, sequence 1 "gift, give", -re in anthroponyms, i-da- = Mt Ida | **second-hand**: cited via Thomas/Davis, marked `cited_via` |
| `finkelberg2001` | split before *301, particle chain (conj. *301, wa/u, -ti, -nu, -ja), a-di "to make", ki-te-te, a-du/je-di/a-da/a-ra-u-da, phonological profile | JIES Monograph 38, pp. 81-105; pages checked in the volume; Melchert's objections cited from pp. 230-231 |
| `owens1999` | laryngeal behind ja-/a-; -ti ~ IE 3pl -nti | **second-hand** via Thomas; Owens's page numbers only as Thomas gives them |
| `steele_meissner2017` | ja/a and wa/u alternations as spelling equivalences (glides optional) | p. 103, via Thomas |
| `valerio2007` | (j)a-di-ki-te-te-du-pu2-re "to the master of Dikte"; -te "from/of" | via Thomas/Davis; later retreated (Thomas p. 7) |
| `younger_gorila` | transliteration/sign-numbering conventions, logogram list | web resource + GORILA; page numbers n/a |

Where a source does not give a page, the citation says `page: unverified`; nothing is guessed.

## Writing a system

A system is a directory holding `system.yaml` (or `.json` / `.toml`) and an optional `hooks.py`. Start from
`systems/_template/system.yaml` (annotated), put it in `systems/published/<id>/` (published scholarship
only) or `systems/private/<group>/<id>/` (local, gitignored), and run `lina systems check`.

1. **Attribution** - `attribution: {authors, year, work, venue, doi}`; `sources:` holds the bibliography keys
   that citations point at. `kind: published` requires full attribution; `kind: private` claims may cite a
   note instead: `citation: {vault_note: "path.md", section: "...", date: "YYYY-MM-DD", date_basis: in-text|mtime}`
   and `claude_tag: true` for AI-drafted notes (shown as `#claude`, "needs human verification").
2. **Citation on every claim** - `citation: {source: key, pages: "12-13"}`. No `pages` => recorded as
   `page: unverified`. Second-hand => `via: "Other 2019, p. 3", page_status: cited_via`.
3. **Morpheme inventory** - `morphemes:` with `position` (prefix, suffix, infix, root, stem, enclitic,
   proclitic), `category` (verbal, nominal, adjectival, particle, any), `spelling`/`spellings`, `gloss`,
   `function`, `status`, `examples`, `citation`. Categories keep a candidate coherent (a verbal prefix is
   not combined with a nominal suffix; `particle` and `any` combine with anything). Constraints: `after`
   (previous piece), `stem_regex`, `word_regex`, `alt_group`, `testable: false` (no bare-stem test),
   `stem_vowel_alternation`, `carry_to_stem`.
4. **Spelling atoms** - `TA` exact sign; `WA|U` alternatives; `(J)A` optional glide; `T*` consonant only
   (vowel donated onward); `J*A` the same, restricted to the vowel A; `^I` the vowel I (sign I or donated);
   `.` any sign. Dict form `{signs: [...], context: [initial|final|not_initial|not_final]}`.
5. **Whole words** - `lexemes:` (`position: word`); `atomic: true` for "one lexeme, not segmentable".
6. **Equivalences** - `conventions.equivalences` (`a`, `b`, `direction`, `context`, `kind`) for respellings
   and sign values; they apply to the spellings of every enabled system.
7. **Slots** - `slot_templates` (see above); anchors `regex`, `lexeme: "sys:id"`, `kind: commodity`.
8. **Pattern tags and reminders** - `pattern_tags` (regex over the key) and `reminders` (`when:` with
   `word_regex`, `sign_in`, `has_lacuna`, `slot_in`, `candidate_claim`, `doc_in`, `always`; `scope: word|text`).
9. **Compatibility** - `requires`, `extends`, `excludes` as in the table above; per-entry `excludes` with
   `reason`, `basis`, `citation` (mark whether the incompatibility is stated by an author or is your
   modelling choice).
10. **Hooks** - `hooks.py` may define `on_word(ctx, token, info)` (return tag dicts) and
    `reminders(ctx, tokens, infos)`; `ctx` has `.doc_id`, `.corpus` (may be `None`), `.systems`, `.doc`.

Minimal example:

```yaml
id: toy
name: "Toy 2000 - a suffix"
kind: published
attribution: {authors: ["Toy, T."], year: 2000, work: "A toy grammar"}
sources: {toy: {authors: ["Toy, T."], year: 2000, work: "A toy grammar"}}
morphemes:
  - {id: sfx_ti, position: suffix, category: verbal, spelling: ["TI"], gloss: "3pl", status: tentative,
     citation: {source: toy, pages: "5"}}
```

## Corpus database (never committed)

The analyzer can consult a local SQLite database (`tablets(id, site, findspot, category, doc_type,
transcription, transcription_marked, ...)`; `words(tablet_id, position, transliteration, ...)` as a
fallback). Its path is read from `--db`, `$LINA_DB`, or a `lina.local.toml` (`db = "..."`) in the working
directory or repo root. `.gitignore` excludes `*.db`, `*.sqlite*`, `_data/`, `lina.local.toml` and
`systems/private/`; `scripts/check_ignored.sh` (also installed as a git pre-commit hook and run by the test
suite) verifies this and fails if any such file is tracked or staged. Without a database everything except
corpus attestation still works (`--no-corpus`).

## Private module (structure only)

`systems/private/` is gitignored. A private group directory (the owner's is `systems/private/drew_vault/`)
holds one `system.yaml` per hypothesis family, `kind: private`, each claim tagged with its vault note and
date, mutually exclusive families declared as such (their exclusion makes the analyzer branch), and an
optional `hooks.py`. Nothing in the published systems refers to it; tests that need it skip when it is
absent.

## Tests

`pytest` runs: parsing (lacunae, dotted signs, logograms, ligatures); the spelling engine (sign-internal
boundaries, respellings); the six real formula texts (IO Za 2, PK Za 11, KO Za 1, TL Za 1, AP Za 2,
SY Za 2, from Thomas 2020 App. 1) including slot alignment and expected segmentations; system validation
and citation rules; separation of public and private material; conflict semantics with toy systems;
hooks and reminders; CLI; repository hygiene; and (when the database is available) the quirk handling
and corpus attestation on the real documents, plus a sweep of every libation-formula document.

## Known gaps

* The published systems were built from Davis 2013, Thomas 2020 and Finkelberg 2001 read directly; Duhoux,
  Owens, Steele & Meissner and Valerio are cited **only as reported** by those papers (pages of the reporting
  paper). Their own texts still need to be consulted. Further published proposals (Palmer, Gordon 1966,
  Facchetti, Valerio 2015 ...) are not encoded.
* The morpheme engine is a segmentation-enumerator, not a grammar: it has no phonology beyond spelling
  equivalences, no dual/long-vowel handling, one infix per word, and residue is never analysed. Discontinuous
  roots (Thomas's u-na-ka-na with infix -ru-) are shown as residue + infix + residue.
* Slot alignment is anchor-and-position based; words with no anchor fill slots only by position and can be
  mis-assigned in badly broken texts.
* Corpus attestation is a weak, transparent heuristic (bare stems, paradigm partners); the database is
  small, hapax-heavy, and its quirks are handled by registry + heuristics, not exhaustively (only the four
  line-break documents and five undivided inscriptions are known).
* Sign values are Linear B values by convention; `*NNN` signs and AB79 are opaque. Logogram recognition uses a
  fixed extensible list.
* Score weights are set by judgement (see `score_parts`), not fitted.
