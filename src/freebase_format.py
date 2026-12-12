"""Deterministic lossless converter between Freebase S-expressions and T5-safe verbalized form.

Translates opaque Freebase MIDs (`m.02mjmr`) into disambiguated English names
(`[ Barack Obama : entity ]`), dotted Freebase relations/types into spaced
bracketed tokens (`[ people . person . nationality : fb ]`), typed literals
into readable `[ 2010 | xsd:gYear : lit ]`, and parentheses into `attr_open` /
`attr_close` (already in our T5 structural vocabulary).
"""

from __future__ import annotations

import re

from src.sparql_format import normalize_verbalized

_MID_RE = re.compile(r"^(?:m|g)\.[A-Za-z0-9_]+$")
_FB_ID_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)+$")
_XSD_PREFIX = "http://www.w3.org/2001/XMLSchema#"
_TERM_RE = re.compile(r"\[[^\[\]]+\]|attr_open|attr_close|[^\s\[\]]+")


def sanitize_label(text: str) -> str:
    """Clean brackets and ' : ' delimiters while preserving timestamps/colons inside tokens."""
    cleaned = text.replace("[", "(").replace("]", ")").replace(" : ", " - ")
    return " ".join(cleaned.split())


def tokenize_sexpr(sexpr: str) -> list[str]:
    """Tokenize a Freebase S-expression while preserving quoted strings and typed literals."""
    tokens: list[str] = []
    i, n = 0, len(sexpr)
    while i < n:
        ch = sexpr[i]
        if ch.isspace():
            i += 1
        elif ch in ("(", ")"):
            tokens.append(ch)
            i += 1
        elif ch == '"':
            j = i + 1
            while j < n:
                if sexpr[j] == "\\" and j + 1 < n:
                    j += 2
                elif sexpr[j] == '"':
                    j += 1
                    break
                else:
                    j += 1
            # Consume optional ^^datatype or @lang immediately after closing quote.
            while j < n and not sexpr[j].isspace() and sexpr[j] not in ("(", ")"):
                j += 1
            tokens.append(sexpr[i:j])
            i = j
        else:
            j = i
            while j < n and not sexpr[j].isspace() and sexpr[j] not in ("(", ")"):
                j += 1
            tokens.append(sexpr[i:j])
            i = j
    return tokens


def _literal_to_verbalized(tok: str) -> str:
    val, dtype = tok.split("^^", 1)
    if dtype.startswith(_XSD_PREFIX):
        short_dt = "xsd:" + dtype[len(_XSD_PREFIX) :]
    else:
        short_dt = dtype
    safe_val = sanitize_label(val).replace(" | ", " / ")
    return f"[ {safe_val} | {short_dt} : lit ]"


def _verbalized_to_literal(inner: str) -> str:
    if " | " not in inner:
        raise ValueError(f"Missing ' | ' separator in literal term: {inner!r}")
    val, short_dt = inner.rsplit(" | ", 1)
    dtype = (_XSD_PREFIX + short_dt[4:]) if short_dt.startswith("xsd:") else short_dt
    return f"{val}^^{dtype}"


def sexpr_to_verbalized(sexpr: str, mid_to_verbal: dict[str, str] | None = None) -> str:
    """Convert a Freebase S-expression string into SPARKLE-style verbalized form."""
    mid_map = mid_to_verbal or {}
    out: list[str] = []
    for tok in tokenize_sexpr(sexpr):
        if tok == "(":
            out.append("attr_open")
        elif tok == ")":
            out.append("attr_close")
        elif _MID_RE.match(tok):
            label = mid_map.get(tok, tok)
            out.append(f"[ {label} : entity ]")
        elif "^^" in tok:
            out.append(_literal_to_verbalized(tok))
        elif _FB_ID_RE.match(tok):
            out.append(f"[ {' . '.join(tok.split('.'))} : fb ]")
        else:
            out.append(tok)
    return " ".join(out)


def verbalized_to_sexpr(verbalized: str, verbal_to_mid: dict[str, str] | None = None) -> str:
    """Convert a verbalized Freebase string back into canonical parenthesized S-expression."""
    v2m = verbal_to_mid or {}
    s = normalize_verbalized(verbalized)
    tokens: list[str] = []

    for term in _TERM_RE.findall(s):
        if term == "attr_open":
            tokens.append("(")
        elif term == "attr_close":
            tokens.append(")")
        elif term.startswith("[") and term.endswith("]"):
            inner = term[1:-1].strip()
            if " : " not in inner:
                raise ValueError(f"Missing ' : ' delimiter in bracketed term: {term!r}")
            body, tag = inner.rsplit(" : ", 1)
            body = body.strip()
            tag = tag.strip()
            if tag == "entity":
                tokens.append(v2m.get(body, body))
            elif tag == "fb":
                tokens.append(".".join(part.strip() for part in body.split(".")))
            elif tag == "lit":
                tokens.append(_verbalized_to_literal(body))
            else:
                raise ValueError(f"Unknown Freebase verbalized tag {tag!r} in {term!r}")
        else:
            tokens.append(term)

    raw = " ".join(tokens)
    raw = re.sub(r"\(\s+", "(", raw)
    raw = re.sub(r"\s+\)", ")", raw)
    return raw


def canonicalize_sexpr(sexpr: str) -> str:
    """Normalize whitespace inside an S-expression for exact round-trip comparison."""
    raw = " ".join(tokenize_sexpr(sexpr))
    raw = re.sub(r"\(\s+", "(", raw)
    raw = re.sub(r"\s+\)", ")", raw)
    return raw
