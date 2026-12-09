"""Lossless conversion between canonical DBpedia SPARQL and SPARKLE-style verbalized form.

The verbalized format avoids curly braces (`{`, `}` map to `<unk>` in T5's default
SentencePiece vocabulary) and represents entities/predicates as readable bracketed
tokens (`[ Craig Van Tilbury : resource ]`, `[ university : ontology ]`) so both
forward (`NL -> SPARQL`) and reverse (`SPARQL -> NL`) T5 models generalize zero-shot.
"""

from __future__ import annotations

import re

PREFIX_TO_TAG: tuple[tuple[str, str], ...] = (
    ("http://dbpedia.org/resource/", "resource"),
    ("http://dbpedia.org/ontology/", "ontology"),
    ("http://dbpedia.org/property/", "property"),
)
TAG_TO_PREFIX: dict[str, str] = {tag: prefix for prefix, tag in PREFIX_TO_TAG}

RDF_TYPE_IRI = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
RDF_TYPE_VERBALIZED = "[ type : rdf ]"

STRUCTURAL_TOKENS: list[str] = [
    "brack_open",
    "brack_close",
    "attr_open",
    "attr_close",
    "var_uri",
    "var_x",
    "sep_dot",
]

_DOT_OUTSIDE_IRI = re.compile(r"\s*\.\s*(?![^<]*>)")
_STRUCTURAL_TOKEN_RE = re.compile(r"(" + "|".join(re.escape(t) for t in STRUCTURAL_TOKENS) + r")")
_TERM_RE = re.compile(r"\[[^\[\]]+\]|var_uri|var_x")
_HEAD_SELECT = re.compile(r"^SELECT\s+DISTINCT\s+\?uri\s+WHERE\s*\{", re.IGNORECASE)
_HEAD_COUNT = re.compile(r"^SELECT\s+DISTINCT\s+COUNT\(\s*\?uri\s*\)\s+WHERE\s*\{", re.IGNORECASE)
_HEAD_ASK = re.compile(r"^ASK\s+WHERE\s*\{", re.IGNORECASE)

_VHEAD_SELECT = re.compile(r"^SELECT\s+DISTINCT\s+var_uri\s+WHERE\s+brack_open\b", re.IGNORECASE)
_VHEAD_COUNT = re.compile(
    r"^SELECT\s+DISTINCT\s+COUNT\s+attr_open\s+var_uri\s+attr_close\s+WHERE\s+brack_open\b",
    re.IGNORECASE,
)
_VHEAD_ASK = re.compile(r"^ASK\s+WHERE\s+brack_open\b", re.IGNORECASE)


def fix_known_lcquad_typos(query: str) -> tuple[str, bool]:
    """Repair known malformed query prefixes in LC-QuAD 1.0 (e.g., train _id=2586)."""
    stripped = " ".join(query.split())
    if re.match(r"^uri\s+WHERE\s*\{", stripped, re.IGNORECASE):
        fixed = re.sub(r"^uri\s+WHERE\s*\{", "SELECT DISTINCT ?uri WHERE {", stripped, count=1, flags=re.IGNORECASE)
        return fixed, True
    return stripped, False


def canonicalize_sparql(query: str) -> str:
    """Normalize whitespace, COUNT syntax, braces, and triple separators."""
    q, _ = fix_known_lcquad_typos(query)
    q = re.sub(r"COUNT\s*\(\s*\?uri\s*\)", "COUNT(?uri)", q, flags=re.IGNORECASE)
    q = re.sub(r"\s*\{\s*", " { ", q)
    q = re.sub(r"\s*\}\s*", " } ", q)
    q = _DOT_OUTSIDE_IRI.sub(" . ", q)
    q = " ".join(q.split())
    if q.endswith(" . }"):
        q = q[:-4] + " }"
    return q


def query_kind(query: str) -> str:
    """Return 'ASK', 'COUNT', or 'SELECT' for a SPARQL query."""
    q = canonicalize_sparql(query)
    if _HEAD_ASK.match(q):
        return "ASK"
    if _HEAD_COUNT.match(q):
        return "COUNT"
    if _HEAD_SELECT.match(q):
        return "SELECT"
    raise ValueError(f"Unsupported SPARQL head: {q}")


def _split_sparql_triples(body: str) -> list[str]:
    """Split a WHERE body on '.' outside angle-bracketed IRIs."""
    parts: list[str] = []
    buf: list[str] = []
    in_iri = False
    for ch in body:
        if ch == "<":
            in_iri = True
            buf.append(ch)
        elif ch == ">":
            in_iri = False
            buf.append(ch)
        elif ch == "." and not in_iri:
            part = "".join(buf).strip()
            if part:
                parts.append(part)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _iri_to_verbalized(iri: str) -> str:
    """Convert a bare IRI (without angle brackets) to '[ local : tag ]'."""
    if iri == RDF_TYPE_IRI:
        return RDF_TYPE_VERBALIZED
    for prefix, tag in PREFIX_TO_TAG:
        if iri.startswith(prefix):
            local = iri[len(prefix):]
            if tag == "resource":
                local = re.sub(r"(?<!_)_(?!_)", " ", local)
            return f"[ {local} : {tag} ]"
    raise ValueError(f"Unsupported IRI namespace: <{iri}>")


def _verbalized_term_to_sparql(term: str) -> str:
    """Convert 'var_uri', 'var_x', or '[ local : tag ]' back to a SPARQL term."""
    t = term.strip()
    if t == "var_uri":
        return "?uri"
    if t == "var_x":
        return "?x"
    if t == RDF_TYPE_VERBALIZED:
        return f"<{RDF_TYPE_IRI}>"
    if not (t.startswith("[") and t.endswith("]")):
        raise ValueError(f"Invalid verbalized term: {term!r}")
    inner = t[1:-1].strip()
    if " : " not in inner:
        raise ValueError(f"Missing ' : ' delimiter in bracketed term: {term!r}")
    local, tag = inner.rsplit(" : ", 1)
    local = " ".join(local.split())
    tag = tag.strip()
    if tag == "rdf" and local == "type":
        return f"<{RDF_TYPE_IRI}>"
    prefix = TAG_TO_PREFIX.get(tag)
    if prefix is None:
        raise ValueError(f"Unknown verbalized tag {tag!r} in term {term!r}")
    if tag == "resource":
        local = local.replace(" ", "_")
    return f"<{prefix}{local}>"


def _term_to_verbalized(term: str) -> str:
    """Convert a SPARQL term ('?uri', '?x', '<iri>') to verbalized form."""
    if term == "?uri":
        return "var_uri"
    if term == "?x":
        return "var_x"
    if term.startswith("<") and term.endswith(">"):
        return _iri_to_verbalized(term[1:-1])
    raise ValueError(f"Unsupported SPARQL term: {term!r}")


def sparql_to_verbalized(query: str) -> str:
    """Convert canonical/raw LC-QuAD SPARQL to SPARKLE-style verbalized form."""
    q = canonicalize_sparql(query)
    if _HEAD_COUNT.match(q):
        v_head = "SELECT DISTINCT COUNT attr_open var_uri attr_close WHERE brack_open"
        body_start = q.index("{") + 1
    elif _HEAD_SELECT.match(q):
        v_head = "SELECT DISTINCT var_uri WHERE brack_open"
        body_start = q.index("{") + 1
    elif _HEAD_ASK.match(q):
        v_head = "ASK WHERE brack_open"
        body_start = q.index("{") + 1
    else:
        raise ValueError(f"Unsupported SPARQL head: {q}")

    if not q.endswith("}"):
        raise ValueError(f"Missing closing brace in SPARQL: {q}")
    body = q[body_start:-1].strip()
    triples = _split_sparql_triples(body)
    if not triples:
        raise ValueError(f"No triples found in SPARQL: {q}")

    v_triples: list[str] = []
    for triple in triples:
        parts = triple.split()
        if len(parts) != 3:
            raise ValueError(f"Expected 3 terms in triple {triple!r} of {q}")
        v_triples.append(" ".join(_term_to_verbalized(p) for p in parts))

    return f"{v_head} {' sep_dot '.join(v_triples)} brack_close"


def normalize_verbalized(text: str) -> str:
    """Restore spaces around added structural tokens stripped by SentencePiece decoding."""
    return " ".join(_STRUCTURAL_TOKEN_RE.sub(r" \1 ", text).split())


def verbalized_to_sparql(text: str, strict: bool = True) -> str:
    """Convert SPARKLE-style verbalized form back to canonical SPARQL."""
    s = normalize_verbalized(text)
    if _VHEAD_COUNT.match(s):
        head = "SELECT DISTINCT COUNT(?uri) WHERE {"
        rest = _VHEAD_COUNT.sub("", s, count=1).strip()
    elif _VHEAD_SELECT.match(s):
        head = "SELECT DISTINCT ?uri WHERE {"
        rest = _VHEAD_SELECT.sub("", s, count=1).strip()
    elif _VHEAD_ASK.match(s):
        head = "ASK WHERE {"
        rest = _VHEAD_ASK.sub("", s, count=1).strip()
    else:
        raise ValueError(f"Unsupported verbalized head: {s}")

    if rest.endswith("brack_close"):
        rest = rest[:-len("brack_close")].strip()
    elif strict:
        raise ValueError(f"Missing 'brack_close' in verbalized query: {s}")

    if not rest:
        raise ValueError(f"Empty WHERE body in verbalized query: {s}")

    raw_triples = [p.strip() for p in re.split(r"\bsep_dot\b", rest) if p.strip()]
    if not raw_triples:
        raise ValueError(f"No triples found in verbalized query: {s}")

    sparql_triples: list[str] = []
    for vt in raw_triples:
        terms = _TERM_RE.findall(vt)
        if len(terms) != 3:
            raise ValueError(f"Expected 3 terms in verbalized triple {vt!r}")
        if strict and " ".join(terms) != vt:
            raise ValueError(f"Unparsed tokens in verbalized triple {vt!r}")
        sparql_triples.append(" ".join(_verbalized_term_to_sparql(t) for t in terms))

    return canonicalize_sparql(f"{head} {' . '.join(sparql_triples)} }}")
