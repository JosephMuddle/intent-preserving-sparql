"""Download official QALD-9 and build Intact + Missing-Edge evaluation splits.

Creates under `data/qald9/`:
  - `qald-9-train-multilingual.json` (408 questions, official QALD-9 cache)
  - `qald-9-test-multilingual.json` (150 questions, official QALD-9 cache)
  - `qald9_train.jsonl` (`408` structured rows)
  - `qald9_test.jsonl` (`150` structured evaluation rows with official `gold_answers`)
  - `qald9_test_edge_deleted.jsonl` (`KG_INCOMPLETE` rows on all ABox-reachable simple
    triple-pattern QALD-9 test queries with `RuntimeMask` edge masks and intact gold SPARQL)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import urllib.request

from src.abox_index import ABoxIndex
from src.build_unanswerable import _is_abox_reachable, _namespace_twin, _parse_triples, _query_alias_predicates
from src.eval_fuseki import ping_fuseki, start_fuseki
from src.sparql_format import RDF_TYPE_IRI, RDF_TYPE_VERBALIZED, canonicalize_sparql, sparql_to_verbalized

QALD9_BASE_URL = "https://raw.githubusercontent.com/ag-sc/QALD/master/9/data"
DEFAULT_PREFIXES: dict[str, str] = {
    "res": "http://dbpedia.org/resource/",
    "dbr": "http://dbpedia.org/resource/",
    "dbo": "http://dbpedia.org/ontology/",
    "onto": "http://dbpedia.org/ontology/",
    "dbp": "http://dbpedia.org/property/",
    "dbpedia2": "http://dbpedia.org/property/",
    "prop": "http://dbpedia.org/property/",
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
}

_PREFIX_DECL_RE = re.compile(r"PREFIX\s+([A-Za-z0-9_-]*):\s*<([^>]+)>", re.IGNORECASE)
_COUNT_HEAD_RE = re.compile(
    r"^SELECT\s+(?:DISTINCT\s+)?\(?\s*COUNT\s*\(\s*(?:DISTINCT\s+)?(\?[A-Za-z0-9_]+)"
    r"(?:\s+AS\s+\?[A-Za-z0-9_]+)?\s*\)\s*(?:\s+AS\s+\?[A-Za-z0-9_]+)?\s*\)?\s+WHERE\s*\{",
    re.IGNORECASE,
)
_SELECT_HEAD_RE = re.compile(r"^SELECT\s+(?:DISTINCT\s+)?(\?[A-Za-z0-9_]+)\s+WHERE\s*\{", re.IGNORECASE)
_ASK_HEAD_RE = re.compile(r"^ASK\s+WHERE\s*\{", re.IGNORECASE)
_COMPLEX_KW_RE = re.compile(
    r"\b(?:ORDER\s+BY|FILTER|UNION|OPTIONAL|GROUP\s+BY|HAVING|OFFSET|LIMIT|MINUS|VALUES|GRAPH|BIND|SERVICE)\b",
    re.IGNORECASE,
)
_EXTRA_NS = ("dbc:", "category:", "yago:", "foaf:", "rdfs:", "dct:", "skos:")


def _download_if_missing(filename: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    if not path.exists():
        url = f"{QALD9_BASE_URL}/{filename}"
        print(f"Downloading {url} -> {path}...", flush=True)
        raw = urllib.request.urlopen(url, timeout=30).read()
        path.write_bytes(raw)
    return path


def _detect_complex_features(raw_sparql: str) -> list[str]:
    feats: list[str] = []
    up = raw_sparql.upper()
    for kw in ("ORDER BY", "FILTER", "UNION", "OPTIONAL", "GROUP BY", "HAVING", "OFFSET", "LIMIT", "MINUS", "VALUES"):
        if kw in up:
            feats.append(kw)
    low = raw_sparql.lower()
    for ns in _EXTRA_NS:
        if ns in low:
            feats.append(ns)
    return feats


def _extract_official_answers(q_obj: dict, raw_sparql: str) -> tuple[str, object, str]:
    """Return `(gold_kind, gold_answer, answer_type)` matching `execute_sparql` outputs."""
    head_part = raw_sparql.split("{", 1)[0].upper()
    ans_list = q_obj.get("answers") or []
    if not ans_list:
        return ("ASK" if "ASK" in head_part else "SELECT"), ([] if "ASK" not in head_part else False), "empty"

    a0 = ans_list[0]
    if "boolean" in a0:
        return "ASK", bool(a0["boolean"]), "boolean"

    bindings = a0.get("results", {}).get("bindings", []) or []
    if not bindings:
        if "COUNT" in head_part:
            return "COUNT", 0, "literal"
        return "SELECT", [], "empty"

    vals: list[str] = []
    ans_type = "uri"
    for b in bindings:
        entry = next(iter(b.values()))
        ans_type = str(entry.get("type", "uri"))
        vals.append(str(entry["value"]))

    if re.search(r"\bCOUNT\s*\(", head_part) and len(vals) == 1:
        try:
            return "COUNT", int(float(vals[0])), "literal"
        except ValueError:
            pass

    return "SELECT", sorted(set(vals)), ans_type


def _split_top_level_tokens(body: str) -> list[str] | None:
    """Split a Turtle-like WHERE body into tokens preserving `<iri>`, `;`, `,`, `.`."""
    if '"' in body or "'" in body:
        return None
    tokens: list[str] = []
    i, n = 0, len(body)
    while i < n:
        ch = body[i]
        if ch.isspace():
            i += 1
        elif ch == "<":
            end = body.find(">", i + 1)
            if end < 0:
                return None
            tokens.append(body[i : end + 1])
            i = end + 1
        elif ch in (".", ";", ","):
            tokens.append(ch)
            i += 1
        elif ch in ("{", "}"):
            return None
        else:
            j = i
            while j < n and not body[j].isspace() and body[j] not in (".", ";", ",", "<", "{", "}"):
                j += 1
            tokens.append(body[i:j])
            i = j
    return tokens


def _expand_token(tok: str, prefixes: dict[str, str], target_var: str | None, aux_map: dict[str, str]) -> str | None:
    if tok == "a":
        return f"<{RDF_TYPE_IRI}>"
    if tok.startswith("<") and tok.endswith(">"):
        return tok
    if tok.startswith("?"):
        if tok == target_var:
            return "?uri"
        if tok not in aux_map:
            if aux_map:
                return None
            aux_map[tok] = "?x"
        return aux_map[tok]
    if ":" in tok:
        p_name, local = tok.split(":", 1)
        base = prefixes.get(p_name) or DEFAULT_PREFIXES.get(p_name)
        if base is None:
            return None
        return f"<{base}{local}>"
    return None


def normalize_qald9_to_lcquad(raw_sparql: str) -> tuple[str, str] | None:
    """Try converting raw QALD-9 SPARQL into canonical LC-QuAD SPARQL + verbalized form."""
    if _COMPLEX_KW_RE.search(raw_sparql):
        return None

    prefixes = dict(DEFAULT_PREFIXES)
    for m in _PREFIX_DECL_RE.finditer(raw_sparql):
        prefixes[m.group(1)] = m.group(2)

    cleaned = _PREFIX_DECL_RE.sub(" ", raw_sparql)
    cleaned = " ".join(cleaned.split())
    if not cleaned.endswith("}"):
        return None

    m_cnt = _COUNT_HEAD_RE.match(cleaned)
    m_sel = _SELECT_HEAD_RE.match(cleaned) if not m_cnt else None
    m_ask = _ASK_HEAD_RE.match(cleaned) if not (m_cnt or m_sel) else None
    if m_cnt:
        target_var = m_cnt.group(1)
        head = "SELECT DISTINCT COUNT(?uri) WHERE {"
        body = cleaned[m_cnt.end() : -1].strip()
    elif m_sel:
        target_var = m_sel.group(1)
        head = "SELECT DISTINCT ?uri WHERE {"
        body = cleaned[m_sel.end() : -1].strip()
    elif m_ask:
        target_var = None
        head = "ASK WHERE {"
        body = cleaned[m_ask.end() : -1].strip()
    else:
        return None

    toks = _split_top_level_tokens(body)
    if not toks:
        return None

    # Desugar Turtle '.' / ';' / ',' statements into raw 3-term triples.
    triples_raw: list[tuple[str, str, str]] = []
    idx, n = 0, len(toks)
    while idx < n:
        if toks[idx] == ".":
            idx += 1
            continue
        if idx + 2 >= n:
            return None
        subj = toks[idx]
        idx += 1
        while idx < n and toks[idx] != ".":
            if toks[idx] == ";":
                idx += 1
                if idx >= n or toks[idx] == ".":
                    break
            if idx >= n:
                return None
            pred = toks[idx]
            idx += 1
            while idx < n and toks[idx] not in (";", "."):
                if toks[idx] == ",":
                    idx += 1
                    continue
                obj = toks[idx]
                triples_raw.append((subj, pred, obj))
                idx += 1
        if idx < n and toks[idx] == ".":
            idx += 1

    if not triples_raw or len(triples_raw) > 3:
        return None

    aux_map: dict[str, str] = {}
    exp_triples: list[str] = []
    for s, p, o in triples_raw:
        es = _expand_token(s, prefixes, target_var, aux_map)
        ep = _expand_token(p, prefixes, target_var, aux_map)
        eo = _expand_token(o, prefixes, target_var, aux_map)
        if not es or not ep or not eo:
            return None
        exp_triples.append(f"{es} {ep} {eo}")

    canon = canonicalize_sparql(f"{head} {' . '.join(exp_triples)} }}")
    try:
        verb = sparql_to_verbalized(canon)
    except ValueError:
        return None
    return canon, verb


def _convert_dataset(raw_path: Path, split_name: str, abox: ABoxIndex) -> tuple[list[dict], list[tuple[dict, list[tuple[str, str, str]]]]]:
    payload = json.loads(raw_path.read_text(encoding="utf-8"))
    rows: list[dict] = []
    reachable: list[tuple[dict, list[tuple[str, str, str]]]] = []

    for q_obj in payload["questions"]:
        q_id = str(q_obj["id"])
        en_q = next(item["string"] for item in q_obj["question"] if item.get("language") == "en")
        raw_sparql = str(q_obj.get("query", {}).get("sparql", ""))
        gold_kind, gold_ans, ans_type = _extract_official_answers(q_obj, raw_sparql)
        complex_feats = _detect_complex_features(raw_sparql)
        norm = normalize_qald9_to_lcquad(raw_sparql)

        abox_ok = False
        canon_sparql = ""
        canon_verb = ""
        parsed_triples: list[tuple[str, str, str]] = []
        if norm is not None:
            canon_sparql, canon_verb = norm
            triples = _parse_triples(canon_verb)
            if triples is not None and _is_abox_reachable(triples, abox):
                abox_ok = True
                parsed_triples = triples

        row = {
            "id": q_id,
            "source_id": q_id,
            "split": split_name,
            "category": "ANSWERABLE",
            "kind": gold_kind,
            "answer_type": ans_type,
            "question": " ".join(en_q.split()),
            "raw_sparql": " ".join(raw_sparql.split()),
            "sparql": canon_sparql,
            "verbalized": canon_verb,
            "is_simple_triple": norm is not None and not complex_feats,
            "is_abox_reachable": abox_ok,
            "complex_features": complex_feats,
            "gold_answers": gold_ans,
        }
        rows.append(row)
        if abox_ok:
            reachable.append((row, parsed_triples))

    return rows, reachable


def _build_qald9_edge_deleted(
    reachable: list[tuple[dict, list[tuple[str, str, str]]]],
    abox: ABoxIndex,
    endpoint: str | None = None,
) -> list[dict]:
    """Create Missing-Edge masks for every ABox-reachable QALD-9 test query."""
    out: list[dict] = []
    for row, triples in reachable:
        body_m = re.search(r"\{(.*)\}", row["sparql"])
        body = body_m.group(1).strip() if body_m else ""
        sp_triples = [tuple(p.strip().split()) for p in re.split(r"\s+\.\s+", body) if len(p.strip().split()) == 3]
        aligned = list(zip(triples, sp_triples)) if len(sp_triples) == len(triples) else [(t, None) for t in triples]
        non_type = [
            (t, sp_t)
            for t, sp_t in aligned
            if t[1] != RDF_TYPE_VERBALIZED and (not t[0].startswith("var_") or not t[2].startswith("var_"))
        ]
        chosen = non_type if non_type else aligned
        if not any(
            not s.startswith("var_") or (p != RDF_TYPE_VERBALIZED and not o.startswith("var_"))
            for (s, p, o), _ in chosen
        ):
            continue

        gold_hr_by_s: dict[str, set[str]] = defaultdict(set)
        all_hr_by_s: dict[str, set[str]] = defaultdict(set)
        rt_pairs: list[list[str]] = []
        rt_seen: set[tuple[str, str]] = set()

        for (s, p, o), sp_t in chosen:
            expanded = [p]
            twin = _namespace_twin(p)
            if twin and twin in abox.pred_to_id and twin not in expanded:
                expanded.append(twin)
            if endpoint and sp_t is not None and len(sp_t) == 3:
                for alias in _query_alias_predicates(body, (sp_t[0], sp_t[1], sp_t[2]), endpoint, abox):
                    if alias not in expanded:
                        expanded.append(alias)
                    a_twin = _namespace_twin(alias)
                    if a_twin and a_twin in abox.pred_to_id and a_twin not in expanded:
                        expanded.append(a_twin)

            if not s.startswith("var_") and s in abox.entity_to_id:
                sid = abox.entity_to_id[s]
                for ep in (p, twin):
                    if ep and ep in abox.pred_to_id and abox.has_outgoing(sid, abox.pred_to_id[ep]):
                        gold_hr_by_s[s].add(ep)
                for ep in expanded:
                    pid = abox.pred_to_id.get(ep)
                    if pid is not None and abox.has_outgoing(sid, pid):
                        all_hr_by_s[s].add(ep)

            if p != RDF_TYPE_VERBALIZED and not o.startswith("var_") and o in abox.entity_to_id:
                oid = abox.entity_to_id[o]
                for ep in expanded:
                    pid = abox.pred_to_id.get(ep)
                    if pid is not None and abox.has_tail(pid, oid) and (ep, o) not in rt_seen:
                        rt_seen.add((ep, o))
                        rt_pairs.append([ep, o])

        hr_pairs: list[list[str]] = []
        valid_entity_mask = True
        for s, cand_preds in all_hr_by_s.items():
            sid = abox.entity_to_id[s]
            all_out = set(abox.outgoing_preds(sid).tolist())
            cand_pids = {abox.pred_to_id[ep] for ep in cand_preds}
            if len(all_out - cand_pids) == 0:
                gold_pids = {abox.pred_to_id[ep] for ep in gold_hr_by_s[s]}
                if not gold_hr_by_s[s] or len(all_out - gold_pids) == 0:
                    valid_entity_mask = False
                    break
                chosen_preds = gold_hr_by_s[s]
            else:
                chosen_preds = cand_preds
            for ep in sorted(chosen_preds):
                hr_pairs.append([s, ep])

        if not valid_entity_mask or (not hr_pairs and not rt_pairs):
            continue

        out.append(
            {
                "id": f"{row['id']}_edge",
                "source_id": row["id"],
                "split": "qald9_test",
                "category": "KG_INCOMPLETE",
                "kind": row["kind"],
                "question": row["question"],
                "gold_verbalized": row["verbalized"],
                "gold_sparql": row["sparql"],
                "masked_head_rel": hr_pairs,
                "masked_rel_tail": rt_pairs,
                "masked_predicates": [],
                "masked_entities": [],
            }
        )
    return out


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=Path("data/qald9"))
    ap.add_argument("--abox-dir", type=Path, default=Path("abox_index"))
    ap.add_argument("--model-slug", type=str, default="t5-small")
    ap.add_argument("--endpoint", type=str, default="http://localhost:3030/dbpedia/sparql")
    ap.add_argument("--dbpedia-dir", type=Path, default=Path("dbpedia_endpoint"))
    ap.add_argument("--start-fuseki", action="store_true")
    args = ap.parse_args()

    train_raw = _download_if_missing("qald-9-train-multilingual.json", args.out_dir)
    test_raw = _download_if_missing("qald-9-test-multilingual.json", args.out_dir)

    abox = ABoxIndex.load(args.abox_dir, args.model_slug)
    train_rows, train_reach = _convert_dataset(train_raw, "qald9_train", abox)
    test_rows, test_reach = _convert_dataset(test_raw, "qald9_test", abox)

    proc = None
    endpoint = args.endpoint if ping_fuseki(args.endpoint) else None
    if endpoint is None and args.start_fuseki:
        import urllib.parse

        port = int(urllib.parse.urlparse(args.endpoint).port or 3030)
        print(f"Starting Fuseki at {args.endpoint} for alias predicate expansion...", flush=True)
        proc = start_fuseki(args.dbpedia_dir, port=port)
        endpoint = args.endpoint

    try:
        ed_rows = _build_qald9_edge_deleted(test_reach, abox, endpoint=endpoint)
    finally:
        if proc is not None:
            proc.terminate()
            proc.wait(timeout=10)

    _write_jsonl(args.out_dir / "qald9_train.jsonl", train_rows)
    _write_jsonl(args.out_dir / "qald9_test.jsonl", test_rows)
    _write_jsonl(args.out_dir / "qald9_test_edge_deleted.jsonl", ed_rows)

    n_simple = sum(1 for r in test_rows if r["is_simple_triple"])
    print(f"QALD-9 train : {len(train_rows)} total | {len(train_reach)} ABox-reachable simple", flush=True)
    print(
        f"QALD-9 test  : {len(test_rows)} total | {n_simple} simple triple-pattern "
        f"| {len(test_reach)} ABox-reachable | {len(ed_rows)} edge-deleted masks built",
        flush=True,
    )


if __name__ == "__main__":
    main()
