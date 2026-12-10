"""Local Apache Jena Fuseki runner and QALD-9 execution evaluator.

Supports:
  - Evaluating `train_t5.py` outputs (`test_predictions.json` / `dev_predictions.json`)
  - Evaluating `constrained_decode.py` outputs (top-1 or `--first-non-empty` across beams)
  - `--self-test` against `data/processed/test.jsonl` to verify Fuseki health
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.sparql_format import canonicalize_sparql, query_kind

DBO_PREFIX = "http://dbpedia.org/ontology/"
DBP_PREFIX = "http://dbpedia.org/property/"

_COUNT_RE = re.compile(r"SELECT\s+DISTINCT\s+COUNT\s*\(\s*([^)]+)\s*\)", re.IGNORECASE)


_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _urlopen(req: urllib.request.Request, timeout: float):
    parsed = urllib.parse.urlparse(req.full_url)
    if parsed.hostname in ("localhost", "127.0.0.1", "::1"):
        return _LOCAL_OPENER.open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)


def ping_fuseki(endpoint: str, timeout: float = 2.0) -> bool:
    """Return True if the SPARQL endpoint responds to a trivial ASK {} query."""
    try:
        body = urllib.parse.urlencode({"query": "ASK {}"}).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=body,
            headers={
                "Accept": "application/sparql-results+json",
                "Content-Type": "application/x-www-form-urlencoded",
            },
        )
        with _urlopen(req, timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def start_fuseki(dbpedia_dir: Path, port: int = 3030, wait_seconds: float = 60.0) -> subprocess.Popen:
    """Launch local Apache Jena Fuseki over `dbpedia_dir/tdb2` and wait until ready."""
    dbpedia_dir = dbpedia_dir.resolve()
    fuseki_jar = dbpedia_dir / "apache-jena-fuseki-5.5.0" / "fuseki-server.jar"
    tdb_dir = dbpedia_dir / "tdb2"
    if not fuseki_jar.exists():
        raise FileNotFoundError(f"Fuseki JAR not found: {fuseki_jar}")
    if not tdb_dir.exists():
        raise FileNotFoundError(f"TDB2 store not found: {tdb_dir}")

    endpoint = f"http://localhost:{port}/dbpedia/sparql"
    cmd = [
        "java",
        "-Xmx4g",
        "-jar",
        str(fuseki_jar),
        f"--loc={tdb_dir}",
        f"--port={port}",
        "/dbpedia",
    ]
    log_path = dbpedia_dir / "fuseki_eval.log"
    log_file = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=str(dbpedia_dir), stdout=log_file, stderr=subprocess.STDOUT)

    deadline = time.perf_counter() + wait_seconds
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            log_file.close()
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1000:]
            raise RuntimeError(f"Fuseki exited prematurely ({proc.returncode}):\n{tail}")
        if ping_fuseki(endpoint):
            return proc
        time.sleep(0.5)

    proc.terminate()
    log_file.close()
    raise TimeoutError(f"Fuseki did not become ready at {endpoint} within {wait_seconds}s")


def alias_count(query: str) -> str:
    """Rewrite LC-QuAD `SELECT DISTINCT COUNT(?uri)` into valid SPARQL 1.1 aggregate."""
    return _COUNT_RE.sub(
        lambda m: f"SELECT (COUNT(DISTINCT {m.group(1).strip()}) AS ?__count__)",
        query,
        count=1,
    )


def execute_sparql(query: str, endpoint: str, timeout: float = 30.0) -> tuple[str, object]:
    """Execute one SPARQL query; return ('ok', answer) or ('error', message)."""
    q = alias_count(query)
    kind = query_kind(query)
    body = urllib.parse.urlencode({"query": q}).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=body,
        headers={
            "Accept": "application/sparql-results+json",
            "Content-Type": "application/x-www-form-urlencoded",
        },
    )
    try:
        with _urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, json.JSONDecodeError) as e:
        return "error", str(e)

    if "boolean" in payload:
        return "ok", bool(payload["boolean"])

    rows = payload.get("results", {}).get("bindings", [])
    vars_ = payload.get("head", {}).get("vars", [])
    if not vars_:
        return "ok", [] if kind == "SELECT" else 0
    var = vars_[0]

    if kind == "COUNT":
        if not rows or var not in rows[0]:
            return "ok", 0
        return "ok", int(float(rows[0][var]["value"]))

    answers = sorted({b[var]["value"] for b in rows if var in b})
    return "ok", answers


def is_non_empty(answer: object, kind: str) -> bool:
    """Return True if an execution result is non-empty (SPARKLE selection criterion)."""
    if kind == "SELECT":
        return isinstance(answer, list) and len(answer) > 0
    if kind == "COUNT":
        return isinstance(answer, int) and answer > 0
    if kind == "ASK":
        return bool(answer)
    return False


def qald_prf(pred_ans: object, gold_ans: object, kind: str) -> tuple[float, float, float]:
    """Compute QALD-9 per-question (precision, recall, F1)."""
    if kind in ("ASK", "COUNT"):
        ok = 1.0 if pred_ans == gold_ans else 0.0
        return ok, ok, ok

    pred_set = set(pred_ans) if isinstance(pred_ans, list) else set()
    gold_set = set(gold_ans) if isinstance(gold_ans, list) else set()
    if not gold_set and not pred_set:
        return 1.0, 1.0, 1.0
    if not pred_set:
        return 1.0, 0.0, 0.0
    if not gold_set:
        return 0.0, 1.0, 0.0
    inter = len(pred_set & gold_set)
    if inter == 0:
        return 0.0, 0.0, 0.0
    p = inter / len(pred_set)
    r = inter / len(gold_set)
    return p, r, (2 * p * r) / (p + r)


def load_twin_locals(lcquad_dir: Path) -> set[str]:
    """Return local names present in BOTH dbo: and dbp: in lcquad_data/predicates.txt."""
    path = lcquad_dir / "predicates.txt"
    if not path.exists():
        return set()
    dbo, dbp = set(), set()
    for line in path.read_text(encoding="utf-8").splitlines():
        iri = line.strip().rstrip(",").strip()
        if iri.startswith(DBO_PREFIX):
            dbo.add(iri[len(DBO_PREFIX):])
        elif iri.startswith(DBP_PREFIX):
            dbp.add(iri[len(DBP_PREFIX):])
    return dbo & dbp


def neutralize_twins(query: str, twin_locals: set[str]) -> str:
    """Replace whitelisted dbo:/dbp: twin predicates with a shared placeholder."""
    q = canonicalize_sparql(query)
    for local in twin_locals:
        q = q.replace(f"<{DBO_PREFIX}{local}>", f"<http://dbpedia.org/TWIN/{local}>")
        q = q.replace(f"<{DBP_PREFIX}{local}>", f"<http://dbpedia.org/TWIN/{local}>")
    return q


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", type=Path, default=None, help="Prediction JSON file to evaluate.")
    ap.add_argument("--self-test", action="store_true", help="Evaluate gold vs gold on data/processed/test.jsonl.")
    ap.add_argument("--test-jsonl", type=Path, default=Path("data/processed/test.jsonl"))
    ap.add_argument("--lcquad-dir", type=Path, default=Path("lcquad_data"))
    ap.add_argument("--dbpedia-dir", type=Path, default=Path("dbpedia_endpoint"))
    ap.add_argument("--endpoint", type=str, default="http://localhost:3030/dbpedia/sparql")
    ap.add_argument("--start-fuseki", action="store_true", help="Start Fuseki locally if not already running.")
    ap.add_argument("--first-non-empty", action="store_true", help="SPARKLE-style: pick first beam with non-empty execution.")
    ap.add_argument("--gold-cache", type=Path, default=Path("cache/fuseki_gold_cache.json"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None, help="Output metrics JSON path.")
    args = ap.parse_args()

    if not args.self_test and args.predictions is None:
        ap.error("Specify either --predictions <file.json> or --self-test")

    if args.self_test:
        records = []
        with args.test_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    records.append(
                        {
                            "id": row["id"],
                            "kind": row["kind"],
                            "question": row["question"],
                            "gold_sparql": row["sparql"],
                            "pred_sparql": row["sparql"],
                        }
                    )
    else:
        records = json.loads(args.predictions.read_text(encoding="utf-8"))

    if args.limit is not None:
        records = records[: args.limit]

    proc = None
    if not ping_fuseki(args.endpoint):
        if not args.start_fuseki:
            raise SystemExit(f"Endpoint not reachable at {args.endpoint} (pass --start-fuseki to launch it).")
        port = int(urllib.parse.urlparse(args.endpoint).port or 3030)
        print(f"Starting local Fuseki at {args.endpoint}...", flush=True)
        proc = start_fuseki(args.dbpedia_dir, port=port)
        print("Fuseki is ready.", flush=True)

    try:
        # 1. Execute / load cached gold answers.
        gold_cache: dict[str, dict] = (
            json.loads(args.gold_cache.read_text(encoding="utf-8"))
            if args.gold_cache.exists()
            else {}
        )
        missing_gold = sorted({canonicalize_sparql(r["gold_sparql"]) for r in records} - set(gold_cache))
        if missing_gold:
            print(f"Executing {len(missing_gold)} gold queries against Fuseki...", flush=True)
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                results = list(pool.map(lambda q: execute_sparql(q, args.endpoint, args.timeout), missing_gold))
            for q, (status, ans) in zip(missing_gold, results):
                if status == "ok":
                    gold_cache[q] = {"status": status, "answer": ans}
            args.gold_cache.parent.mkdir(parents=True, exist_ok=True)
            args.gold_cache.write_text(json.dumps(gold_cache, ensure_ascii=False), encoding="utf-8")

        # 2. Execute predicted queries (or beams if --first-non-empty).
        twin_locals = load_twin_locals(args.lcquad_dir)
        pred_cache: dict[str, tuple[str, object]] = {}

        def run_cached(q: str) -> tuple[str, object]:
            if q not in pred_cache:
                pred_cache[q] = execute_sparql(q, args.endpoint, args.timeout)
            return pred_cache[q]

        t0 = time.perf_counter()
        to_exec: list[str] = []
        for r in records:
            if args.first_non_empty and r.get("beams"):
                for b in r["beams"]:
                    if b.get("sparql"):
                        to_exec.append(b["sparql"])
            elif r.get("pred_sparql"):
                to_exec.append(r["pred_sparql"])
        unique_preds = list(dict.fromkeys(to_exec))
        if unique_preds:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                res_list = list(pool.map(lambda q: execute_sparql(q, args.endpoint, args.timeout), unique_preds))
            pred_cache = dict(zip(unique_preds, res_list))

        # 3. Compute QALD-9 Macro F1 and query-level metrics.
        f1_sum = 0.0
        exact_ans = 0
        exact_q = 0
        twin_q = 0
        exec_errors = 0
        parse_errors = 0
        gold_errors = 0
        by_kind: dict[str, list[float]] = {"SELECT": [], "COUNT": [], "ASK": []}

        for r in records:
            gold_q = canonicalize_sparql(r["gold_sparql"])
            kind = r.get("kind") or query_kind(gold_q)
            gold_entry = gold_cache.get(gold_q)
            if not gold_entry or gold_entry["status"] != "ok":
                gold_errors += 1
                continue
            gold_ans = gold_entry["answer"]

            chosen_q = r.get("pred_sparql")
            if args.first_non_empty and r.get("beams"):
                first_valid = None
                chosen_non_empty = None
                for b in r["beams"]:
                    bq = b.get("sparql")
                    if not bq:
                        continue
                    if first_valid is None:
                        first_valid = bq
                    st, ans = run_cached(bq)
                    if st == "ok" and is_non_empty(ans, query_kind(bq)):
                        chosen_non_empty = bq
                        break
                chosen_q = chosen_non_empty or first_valid

            if not chosen_q:
                parse_errors += 1
                by_kind[kind].append(0.0)
                continue

            st, pred_ans = run_cached(chosen_q)
            if st != "ok":
                exec_errors += 1
                by_kind[kind].append(0.0)
                continue

            _, _, f1 = qald_prf(pred_ans, gold_ans, query_kind(gold_q))
            f1_sum += f1
            by_kind[kind].append(f1)
            exact_ans += int(pred_ans == gold_ans)
            exact_q += int(canonicalize_sparql(chosen_q) == gold_q)
            twin_q += int(neutralize_twins(chosen_q, twin_locals) == neutralize_twins(gold_q, twin_locals))

        n = len(records) - gold_errors
        summary = {
            "total_evaluated": n,
            "gold_errors": gold_errors,
            "parse_errors": parse_errors,
            "execution_errors": exec_errors,
            "first_non_empty": args.first_non_empty,
            "qald_macro_f1": round(f1_sum / max(n, 1), 4),
            "exact_answer_match": round(exact_ans / max(n, 1), 4),
            "exact_query_match": round(exact_q / max(n, 1), 4),
            "mod_twins_query_match": round(twin_q / max(n, 1), 4),
            "by_kind_macro_f1": {
                k: round(sum(v) / len(v), 4) if v else None for k, v in by_kind.items()
            },
            "eval_seconds": round(time.perf_counter() - t0, 2),
        }
        print(json.dumps(summary, indent=2))
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    finally:
        if proc is not None:
            proc.terminate()
            proc.wait(timeout=10)


if __name__ == "__main__":
    main()
