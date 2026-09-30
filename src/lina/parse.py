"""Input parsing: transliteration text -> tokens (words, logograms, numerals, lacunae)."""
from __future__ import annotations

import re

from .model import Token, Warn
from .signs import DEFAULT_LOGOGRAMS, LAC_RE, is_numeral, lacuna_sign, make_sign, normalize_text

DIVIDERS = "·•∙|‧\U00010100\U00010101\U00010102"
_SPLIT_RE = re.compile(r"[\s" + re.escape(DIVIDERS) + r"]+")
_PROTECT = "\x00"

OTHER_RE = re.compile(r"^(?:[-–—]{3,}|≈|vacat|VAC)$")
_LINEAR_A_BLOCK = re.compile(r"[\U00010600-\U0001077F\U00010000-\U000100FF]")


def _protect_brackets(line: str) -> str:
    out, depth = [], 0
    for ch in line:
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth = max(0, depth - 1)
        out.append(_PROTECT if (depth > 0 and (ch.isspace() or ch in DIVIDERS)) else ch)
    return "".join(out)


def _split_depth0(tok: str, sep: str = "-") -> list[str]:
    parts, cur, depth = [], [], 0
    for ch in tok:
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth = max(0, depth - 1)
        if ch == sep and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return parts


def _lac_size(s: str) -> int | None:
    m = re.search(r"(\d+)", s)
    return int(m.group(1)) if m else None


def _is_lacuna_text(inner: str) -> bool:
    inner = inner.replace(_PROTECT, " ").strip()
    if inner == "":
        return True
    if LAC_RE.match(inner):
        return True
    if re.fullmatch(r"[.\s…?–—-]*(?:c\.?\s*\d+\s*signs?)?[.\s…?–—-]*", inner):
        return True
    return False


def _head(part: str) -> str:
    return part.split("+", 1)[0].strip().upper().strip("[]")


def classify_and_parse(tok: str, logograms: set[str]) -> list[Token]:
    """Parse one raw token into 1-2 Tokens (a glued logogram yields two)."""
    raw = tok.replace(_PROTECT, " ")
    t = tok.strip()

    # pure lacuna markers
    bare = t.strip("[]").replace(_PROTECT, " ").strip()
    if t and (set(t) <= set("[]") or (t.startswith("[") and t.endswith("]") and _is_lacuna_text(t[1:-1]))
              or re.fullmatch(r"\.{2,}\]?|\[?\.{2,}", t) or t == "?" or t.lower() == "lac"
              or (t.startswith("[") and t.count("[") == 1 and t.count("]") == 0 and _is_lacuna_text(t[1:]))
              or (t.endswith("]") and t.count("]") == 1 and t.count("[") == 0 and _is_lacuna_text(t[:-1]))):
        tk = Token(kind="lacuna", raw=raw, signs=[lacuna_sign(_lac_size(bare), raw)])
        tk.open_left = t.endswith("]") and not t.startswith("[")
        tk.open_right = t.startswith("[") and not t.endswith("]")
        return [tk]

    if OTHER_RE.match(t) or _LINEAR_A_BLOCK.search(t):
        return [Token(kind="other", raw=raw)]

    if is_numeral(t):
        return [Token(kind="numeral", raw=raw)]

    parts = _split_depth0(t, "-")

    # logogram tokens (whole token): OLE, OLE+KI, GRA+PA, VIR+[?], *304+PA is NOT a logogram (sign ligature)
    if len(parts) == 1:
        h = _head(parts[0])
        if h in logograms:
            return [Token(kind="logogram", raw=raw)]

    # glued logogram after a word:  JA-SU-MA-TU-OLIV
    glued: Token | None = None
    if len(parts) > 1 and _head(parts[-1]) in logograms and all(_head(p) not in logograms for p in parts[:-1]):
        glued = Token(kind="logogram", raw=parts[-1], glued=True)
        parts = parts[:-1]

    signs = []
    open_left = open_right = False
    for pi, p in enumerate(parts):
        p = p.replace(_PROTECT, " ").strip()
        if p == "":
            continue
        # bracketed group
        m = re.fullmatch(r"\[(.*)\]", p)
        if m:
            inner = m.group(1).strip()
            if _is_lacuna_text(inner):
                signs.append(lacuna_sign(_lac_size(inner), p))
            else:
                for sub in [x for x in re.split(r"-", inner) if x]:
                    signs.append(make_sign(sub.strip(), restored=True))
            continue
        # edge lacuna fragments: '...]' '[...' ']' '['
        if re.fullmatch(r"\.{2,}\]?|\[?\.{2,}|\]|\[", p):
            signs.append(lacuna_sign(None, p))
            if pi == 0 and p.endswith("]"):
                open_left = True
            if pi == len(parts) - 1 and p.startswith("["):
                open_right = True
            continue
        # leading ']' (lacuna before this sign) / trailing '['
        if p.startswith("...]") or p.startswith("]"):
            p = p.lstrip(".").lstrip("]")
            signs.append(lacuna_sign(None, "]"))
            if pi == 0:
                open_left = True
        if p.endswith("[...") or p.endswith("["):
            p = p.rstrip(".").rstrip("[")
            if p:
                signs.append(make_sign(p))
            signs.append(lacuna_sign(None, "["))
            if pi == len(parts) - 1:
                open_right = True
            continue
        unc = False
        if p.endswith("?") and len(p) > 1:
            p, unc = p[:-1], True
        if p == "":
            continue
        signs.append(make_sign(p, uncertain=unc))

    out: list[Token] = []
    if signs:
        # a token of only numbered/unknown... is still a word
        wt = Token(kind="word", raw=raw if glued is None else "-".join(parts), signs=signs,
                   open_left=open_left or (signs[0].is_lac), open_right=open_right or (signs[-1].is_lac))
        out.append(wt)
    if glued is not None:
        out.append(glued)
    return out


def parse_text(text: str, logograms: set[str] | None = None) -> tuple[list[Token], list[Warn]]:
    """Tokenize a transliterated inscription.

    Newlines (and a spaced '/') are treated as line breaks; the first token after a
    break gets ``line_start`` and the last before it ``line_end``.  Whether a line
    break splits a word is decided later (see analyzer / corpus quirks).
    """
    logograms = set(logograms or DEFAULT_LOGOGRAMS)
    text = normalize_text(text)
    warnings: list[Warn] = []
    text = re.sub(r"\s/\s", "\n", text)
    lines = [ln for ln in text.split("\n")]
    tokens: list[Token] = []
    for li, line in enumerate(lines):
        line = _protect_brackets(line.strip())
        if not line:
            continue
        raws = [r for r in _SPLIT_RE.split(line) if r]
        line_tokens: list[Token] = []
        for r in raws:
            for tk in classify_and_parse(r, logograms):
                tk.line = li
                line_tokens.append(tk)
        if line_tokens:
            line_tokens[0].line_start = li > 0 and bool(tokens)
            line_tokens[-1].line_end = True
            tokens.extend(line_tokens)
    # last line_end of the whole text is not a break
    if tokens:
        tokens[-1].line_end = False
    for i, tk in enumerate(tokens):
        tk.index = i
    return tokens, warnings


# ---------------------------------------------------------------------------
# items for slot alignment: words, commodity phrases (logogram + numerals), lacunae
# ---------------------------------------------------------------------------

def build_items(tokens: list[Token]) -> list[dict]:
    items: list[dict] = []
    i = 0
    while i < len(tokens):
        tk = tokens[i]
        if tk.kind == "word":
            items.append({"type": "word", "tokens": [tk]})
        elif tk.kind == "lacuna":
            items.append({"type": "lacuna", "tokens": [tk]})
        elif tk.kind in ("logogram", "numeral"):
            grp = [tk]
            j = i + 1
            while j < len(tokens) and tokens[j].kind == "numeral":
                grp.append(tokens[j]); j += 1
            # numerals alone (no logogram) are quantities: attach to previous item if any
            if tk.kind == "numeral" and items and items[-1]["type"] in ("commodity", "word"):
                items[-1]["tokens"].extend(grp)
            elif tk.kind == "numeral":
                items.append({"type": "other", "tokens": grp})      # bare numerals: no commodity, no slot
            else:
                items.append({"type": "commodity", "tokens": grp})
            i = j
            continue
        else:
            items.append({"type": "other", "tokens": [tk]})
        i += 1
    return items
