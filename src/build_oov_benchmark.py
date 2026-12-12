"""Build zero-leakage Post-2016 Mintaka OOV and Unseen LC-QuAD Entity OOV benchmarks.

Generates under `data/unanswerable/`:
  1. `dev_oov_post2016.jsonl`, `test_oov_post2016.jsonl` (`OOV_VOCAB`):
     Human-written Wikipedia/Wikidata questions from Mintaka filtered strictly to entities
     absent from DBpedia 2016-04 and LC-QuAD train, whose canonical English Wikipedia pages
     have `pageid >= 50_200_000` and verified first-revision timestamp >= `2016-05-01`.
     Split is entity-disjoint by qualifying post-2016 QIDs (`seed=42`).
  2. `dev_oov_unseen_entity.jsonl`, `test_oov_unseen_entity.jsonl` (`OOV_VOCAB`):
     Natural LC-QuAD dev/test queries whose grounded DBpedia entity never appears anywhere
     in `data/processed/train.jsonl`, masked from the entity tries via `RuntimeMask`.
  3. `oov_benchmark_summary.json`: Counts, distributions, year histogram, and leak checks.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

MINTAKA_BASE_URL = "https://raw.githubusercontent.com/amazon-science/mintaka/main/data"
USER_AGENT = "IntentPreservingSPARQLResearch/1.0 (https://github.com/JosephMuddle/intent-preserving-sparql)"

ALLOWED_COMPLEXITY = {"generic", "count", "yesno", "multihop", "intersection"}
KIND_BY_COMPLEXITY = {
    "count": "COUNT",
    "yesno": "ASK",
    "generic": "SELECT",
    "multihop": "SELECT",
    "intersection": "SELECT",
}

_RESOURCE_SPAN_RE = re.compile(r"\[\s*([^:\[\]]+?)\s*:\s*resource\s*\]")
_WS_RE = re.compile(r"\s+")


def _load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _load_json_cache(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _save_json_cache(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _fetch_json(url: str, max_retries: int = 6, timeout: float = 30.0) -> object:
    """Fetch JSON with polite User-Agent and exponential/Retry-After HTTP 429 backoff."""
    delay = 1.5
    for attempt in range(max_retries):
        req = urllib.request.Request(
            url,
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in (429, 502, 503, 504) and attempt + 1 < max_retries:
                retry_after = e.headers.get("Retry-After") if e.headers else None
                wait = float(retry_after) if (retry_after and retry_after.isdigit()) else delay
                time.sleep(max(wait, 1.0))
                delay *= 2.0
                continue
            raise
        except (urllib.error.URLError, TimeoutError, OSError):
            if attempt + 1 < max_retries:
                time.sleep(delay)
                delay *= 2.0
                continue
            raise
    raise RuntimeError(f"Failed to fetch JSON after {max_retries} attempts: {url}")


def _load_abox_entities_lower(entities_path: Path) -> set[str]:
    """Load DBpedia 2016-04 `[ Label : resource ]` entries lowercased as `label` strings."""
    abox_lower: set[str] = set()
    with entities_path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s.startswith("[ ") and " : " in s and s.endswith(" ]"):
                abox_lower.add(s[2 : s.rfind(" : ")].lower())
    return abox_lower


def _extract_resource_spans(verbalized: str) -> list[str]:
    """Return full `[ Label : resource ]` bracket strings found in a verbalized query."""
    return [f"[ {m.group(1).strip()} : resource ]" for m in _RESOURCE_SPAN_RE.finditer(verbalized or "")]


def _load_train_entity_data(train_path: Path) -> tuple[set[str], set[str], str]:
    """Return `(train_spans_exact, train_labels_lower, train_text_lower)` from `train.jsonl`."""
    train_spans: set[str] = set()
    train_labels_lower: set[str] = set()
    chunks: list[str] = []
    for row in _load_jsonl(train_path):
        verb = row.get("verbalized") or ""
        q = row.get("question") or ""
        chunks.append(verb.lower())
        chunks.append(q.lower())
        for span in _extract_resource_spans(verb):
            train_spans.add(span)
            train_labels_lower.add(span[2 : span.rfind(" : ")].lower())
    return train_spans, train_labels_lower, "\n".join(chunks)


def _download_mintaka_splits(cache_dir: Path) -> list[tuple[str, dict]]:
    """Download and cache Mintaka train/dev/test JSON files from GitHub."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[tuple[str, dict]] = []
    for split in ("dev", "test", "train"):
        p = cache_dir / f"mintaka_{split}.json"
        if not p.exists():
            print(f"Downloading Mintaka {split}...", flush=True)
            data = _fetch_json(f"{MINTAKA_BASE_URL}/mintaka_{split}.json")
            p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        else:
            data = json.loads(p.read_text(encoding="utf-8"))
        for row in data:
            all_rows.append((split, row))
    return all_rows


def _resolve_qids_to_enwiki(qids: list[str], cache_path: Path) -> dict[str, str | None]:
    """Batch-resolve Wikidata QIDs -> English Wikipedia titles (cached)."""
    cache: dict[str, str | None] = _load_json_cache(cache_path)
    missing = [q for q in qids if q not in cache]
    if missing:
        print(f"Resolving {len(missing)} Wikidata QIDs -> enwiki sitelinks...", flush=True)
    for i in range(0, len(missing), 50):
        batch = missing[i : i + 50]
        url = (
            "https://www.wikidata.org/w/api.php?action=wbgetentities"
            f"&ids={'|'.join(batch)}&props=sitelinks&sitefilter=enwiki&format=json"
        )
        data = _fetch_json(url)
        entities = data.get("entities", {})
        for qid in batch:
            sl = entities.get(qid, {}).get("sitelinks", {}).get("enwiki", {})
            cache[qid] = sl.get("title") or None
        if (i // 50 + 1) % 5 == 0 or i + 50 >= len(missing):
            _save_json_cache(cache_path, cache)
        time.sleep(0.35)
    return cache


def _resolve_enwiki_pageids(titles: list[str], cache_path: Path) -> dict[str, dict]:
    """Batch-resolve English Wikipedia titles -> `{title, pageid}` following redirects (cached)."""
    cache: dict[str, dict] = _load_json_cache(cache_path)
    missing = [t for t in titles if t not in cache]
    if missing:
        print(f"Resolving {len(missing)} English Wikipedia titles -> pageids...", flush=True)
    for i in range(0, len(missing), 50):
        batch = missing[i : i + 50]
        encoded = urllib.parse.quote("|".join(batch))
        url = f"https://en.wikipedia.org/w/api.php?action=query&titles={encoded}&redirects=1&format=json"
        data = _fetch_json(url)
        qobj = data.get("query", {})
        norm_map = {x["from"]: x["to"] for x in qobj.get("normalized", [])}
        redir_map = {x["from"]: x["to"] for x in qobj.get("redirects", [])}
        pages = qobj.get("pages", {})
        by_title = {
            p["title"]: int(p.get("pageid", -1))
            for p in pages.values()
            if p.get("title") and not p.get("missing")
        }
        for orig in batch:
            cur = norm_map.get(orig, orig)
            cur = redir_map.get(cur, cur)
            pid = by_title.get(cur, -1)
            cache[orig] = {"title": cur, "pageid": pid}
        if (i // 50 + 1) % 5 == 0 or i + 50 >= len(missing):
            _save_json_cache(cache_path, cache)
        time.sleep(0.35)
    return cache


def _resolve_wiki_creation_dates(pageids: list[int], cache_path: Path) -> dict[str, str | None]:
    """Fetch first-revision ISO timestamp for each English Wikipedia `pageid` (cached)."""
    cache: dict[str, str | None] = _load_json_cache(cache_path)
    missing = [str(pid) for pid in pageids if str(pid) not in cache]
    if missing:
        print(f"Verifying first-revision creation timestamps for {len(missing)} Wikipedia pages...", flush=True)
    for idx, pid_str in enumerate(missing, start=1):
        url = (
            "https://en.wikipedia.org/w/api.php?action=query"
            f"&pageids={pid_str}&prop=revisions&rvlimit=1&rvdir=newer&rvprop=timestamp&format=json"
        )
        data = _fetch_json(url)
        page_info = data.get("query", {}).get("pages", {}).get(pid_str, {})
        revs = page_info.get("revisions", [])
        cache[pid_str] = revs[0]["timestamp"] if revs else None
        if idx % 25 == 0 or idx == len(missing):
            _save_json_cache(cache_path, cache)
        time.sleep(0.12)
    return cache


def _split_entity_disjoint(
    records: list[dict],
    dev_target: int,
    test_target: int,
    seed: int,
) -> tuple[list[dict], list[dict]]:
    """Split Mintaka records into entity-disjoint `dev` and `test` by post-2016 QIDs."""
    parent = list(range(len(records)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    qid_owner: dict[str, int] = {}
    for idx, rec in enumerate(records):
        for ent in rec["post2016_entities"]:
            qid = ent["qid"]
            if qid in qid_owner:
                union(idx, qid_owner[qid])
            else:
                qid_owner[qid] = idx

    comp_map: dict[int, list[dict]] = defaultdict(list)
    for idx, rec in enumerate(records):
        comp_map[find(idx)].append(rec)

    components = list(comp_map.values())
    rng = random.Random(seed)
    rng.shuffle(components)
    # Place larger multi-question entity groups evenly while targeting 100 dev / 300 test.
    total_avail = len(records)
    if total_avail < dev_target + test_target:
        eff_dev_target = max(1, round(total_avail * 0.25))
        eff_test_target = total_avail - eff_dev_target
    else:
        eff_dev_target = dev_target
        eff_test_target = test_target

    dev_rows: list[dict] = []
    test_rows: list[dict] = []
    # Greedily assign components to whichever split still needs rows, prioritizing dev up to target.
    for comp in components:
        dev_deficit = eff_dev_target - len(dev_rows)
        test_deficit = eff_test_target - len(test_rows)
        if dev_deficit <= 0 and test_deficit <= 0:
            break
        if dev_deficit > 0 and (len(dev_rows) / max(eff_dev_target, 1)) <= (len(test_rows) / max(eff_test_target, 1)):
            if len(dev_rows) + len(comp) <= eff_dev_target + 5 or test_deficit <= 0:
                dev_rows.extend(comp)
            else:
                test_rows.extend(comp)
        elif test_deficit > 0:
            test_rows.extend(comp)
        else:
            dev_rows.extend(comp)

    dev_rows = dev_rows[:eff_dev_target]
    test_rows = test_rows[:eff_test_target]
    return dev_rows, test_rows


def build_post2016_mintaka(
    abox_lower: set[str],
    train_labels_lower: set[str],
    train_text_lower: str,
    cache_dir: Path,
    dev_target: int,
    test_target: int,
    min_created_at: str,
    seed: int,
) -> tuple[list[dict], list[dict], dict]:
    """Build strictly verified post-2016 Mintaka OOV dev/test splits."""
    all_mintaka = _download_mintaka_splits(cache_dir)

    candidates: list[tuple[str, dict, list[dict]]] = []
    cand_qids: dict[str, None] = {}
    for orig_split, row in all_mintaka:
        comp = row.get("complexityType", "")
        if comp not in ALLOWED_COMPLEXITY:
            continue
        ents = [
            e
            for e in row.get("questionEntity", [])
            if e.get("entityType") == "entity"
            and isinstance(e.get("name"), str)
            and e["name"].startswith("Q")
            and isinstance(e.get("label"), str)
            and len(e["label"].strip()) >= 3
        ]
        if not ents:
            continue

        qualifying_ents: list[dict] = []
        for e in ents:
            lbl = e["label"].strip()
            lbl_l = lbl.lower()
            mention = (e.get("mention") or "").strip()
            mention_l = mention.lower()
            if lbl_l in abox_lower or lbl_l in train_labels_lower or lbl_l in train_text_lower:
                continue
            if mention_l and (mention_l in abox_lower or mention_l in train_labels_lower):
                continue
            qualifying_ents.append(e)
            cand_qids[e["name"]] = None

        if qualifying_ents:
            candidates.append((orig_split, row, qualifying_ents))

    qid_to_enwiki = _resolve_qids_to_enwiki(list(cand_qids.keys()), cache_dir / "qid_enwiki.json")

    candidate_titles = sorted(
        {
            t
            for t in qid_to_enwiki.values()
            if t and t.lower() not in abox_lower and t.lower() not in train_labels_lower
        }
    )
    title_to_page = _resolve_enwiki_pageids(candidate_titles, cache_dir / "enwiki_pageids.json")

    post2016_pageids = sorted(
        {
            info["pageid"]
            for info in title_to_page.values()
            if info["pageid"] >= 50_200_000
            and info["title"].lower() not in abox_lower
            and info["title"].lower() not in train_labels_lower
            and info["title"].lower() not in train_text_lower
        }
    )
    pageid_to_created = _resolve_wiki_creation_dates(post2016_pageids, cache_dir / "wiki_created.json")

    verified_by_qid: dict[str, dict] = {}
    for qid, orig_title in qid_to_enwiki.items():
        if not orig_title or orig_title not in title_to_page:
            continue
        pinfo = title_to_page[orig_title]
        pid = pinfo["pageid"]
        canon = pinfo["title"]
        canon_l = canon.lower()
        if pid < 50_200_000:
            continue
        if canon_l in abox_lower or canon_l in train_labels_lower or canon_l in train_text_lower:
            continue
        created = pageid_to_created.get(str(pid))
        if not created or created < min_created_at:
            continue
        verified_by_qid[qid] = {
            "qid": qid,
            "wiki_title": canon,
            "pageid": pid,
            "wiki_created_at": created,
            "wiki_year": int(created[:4]),
        }

    seen_questions: set[str] = set()
    verified_records: list[dict] = []
    for orig_split, row, q_ents in candidates:
        matched_entities: list[dict] = []
        seen_row_qids: set[str] = set()
        for e in q_ents:
            qid = e["name"]
            if qid not in verified_by_qid or qid in seen_row_qids:
                continue
            seen_row_qids.add(qid)
            info = dict(verified_by_qid[qid])
            info["mintaka_label"] = e["label"].strip()
            info["mention"] = (e.get("mention") or "").strip()
            matched_entities.append(info)
        if not matched_entities:
            continue

        q_text = row["question"].strip()
        q_norm = _WS_RE.sub(" ", q_text.lower())
        if q_norm in seen_questions:
            continue
        seen_questions.add(q_norm)

        comp = row["complexityType"]
        verified_records.append(
            {
                "id": f"mintaka_{row['id']}",
                "source_id": str(row["id"]),
                "orig_mintaka_split": orig_split,
                "split": "",
                "category": "OOV_VOCAB",
                "oov_target": "post2016",
                "oov_source": "mintaka_post2016",
                "kind": KIND_BY_COMPLEXITY[comp],
                "mintaka_complexity": comp,
                "mintaka_category": row.get("category", ""),
                "question": q_text,
                "post2016_entities": matched_entities,
                "gold_sparql": "",
                "gold_verbalized": "",
                "sparql": "",
                "verbalized": "",
                "masked_head_rel": [],
                "masked_rel_tail": [],
                "masked_predicates": [],
                "masked_entities": [],
            }
        )

    dev_rows, test_rows = _split_entity_disjoint(verified_records, dev_target=dev_target, test_target=test_target, seed=seed)
    for r in dev_rows:
        r["split"] = "dev_oov_post2016"
    for r in test_rows:
        r["split"] = "test_oov_post2016"

    # Strict leakage and disjointness assertions.
    dev_qids = {e["qid"] for r in dev_rows for e in r["post2016_entities"]}
    test_qids = {e["qid"] for r in test_rows for e in r["post2016_entities"]}
    assert not (dev_qids & test_qids), f"Entity QID leakage between dev and test: {dev_qids & test_qids}"
    for r in dev_rows + test_rows:
        for e in r["post2016_entities"]:
            assert e["wiki_title"].lower() not in abox_lower, f"ABox leak: {e['wiki_title']}"
            assert e["mintaka_label"].lower() not in abox_lower, f"Label ABox leak: {e['mintaka_label']}"
            assert e["wiki_created_at"] >= min_created_at, f"Pre-cutoff page leaked: {e}"

    year_hist_all = Counter(e["wiki_year"] for r in verified_records for e in r["post2016_entities"])
    year_hist_used = Counter(e["wiki_year"] for r in (dev_rows + test_rows) for e in r["post2016_entities"])
    summary = {
        "total_mintaka_candidates": len(candidates),
        "unique_verified_post2016_qids": len(verified_by_qid),
        "total_verified_questions": len(verified_records),
        "dev_count": len(dev_rows),
        "test_count": len(test_rows),
        "dev_unique_qids": len(dev_qids),
        "test_unique_qids": len(test_qids),
        "dev_test_qid_overlap": len(dev_qids & test_qids),
        "dev_kinds": dict(Counter(r["kind"] for r in dev_rows)),
        "test_kinds": dict(Counter(r["kind"] for r in test_rows)),
        "dev_complexity": dict(Counter(r["mintaka_complexity"] for r in dev_rows)),
        "test_complexity": dict(Counter(r["mintaka_complexity"] for r in test_rows)),
        "dev_domains": dict(Counter(r["mintaka_category"] for r in dev_rows)),
        "test_domains": dict(Counter(r["mintaka_category"] for r in test_rows)),
        "wiki_creation_years_all": dict(sorted(year_hist_all.items())),
        "wiki_creation_years_used": dict(sorted(year_hist_used.items())),
    }
    return dev_rows, test_rows, summary


def build_unseen_lcquad_oov(
    split_name: str,
    src_path: Path,
    abox_lower: set[str],
    train_spans: set[str],
    train_labels_lower: set[str],
    train_text_lower: str,
    target_count: int,
    seed: int,
) -> tuple[list[dict], dict]:
    """Select LC-QuAD queries whose grounded entities never appear in train.jsonl."""
    rows = _load_jsonl(src_path)
    eligible: list[dict] = []
    for r in rows:
        spans = _extract_resource_spans(r.get("verbalized") or "")
        unseen_spans: list[str] = []
        for span in dict.fromkeys(spans):
            lbl_l = span[2 : span.rfind(" : ")].lower()
            if lbl_l not in abox_lower:
                continue
            if span in train_spans or lbl_l in train_labels_lower or lbl_l in train_text_lower:
                continue
            unseen_spans.append(span)
        if not unseen_spans:
            continue
        rec = dict(r)
        rec["split"] = f"{split_name}_oov_unseen_entity"
        rec["source_id"] = str(r["id"])
        rec["category"] = "OOV_VOCAB"
        rec["oov_target"] = "entity"
        rec["oov_source"] = "unseen_lcquad_entity"
        rec["gold_sparql"] = r.get("sparql", "")
        rec["gold_verbalized"] = r.get("verbalized", "")
        rec["masked_head_rel"] = []
        rec["masked_rel_tail"] = []
        rec["masked_predicates"] = []
        rec["masked_entities"] = unseen_spans
        eligible.append(rec)

    # Stratified sample by query kind.
    rng = random.Random(seed)
    by_kind: dict[str, list[dict]] = defaultdict(list)
    for r in eligible:
        by_kind[r.get("kind", "SELECT")].append(r)
    for bucket in by_kind.values():
        rng.shuffle(bucket)

    if len(eligible) <= target_count:
        selected = list(eligible)
    else:
        selected = []
        total = len(eligible)
        for kind in sorted(by_kind):
            bucket = by_kind[kind]
            take = round(target_count * len(bucket) / total)
            selected.extend(bucket[:take])
        # Adjust rounding difference cleanly.
        used_ids = {r["id"] for r in selected}
        leftovers = [r for r in eligible if r["id"] not in used_ids]
        rng.shuffle(leftovers)
        while len(selected) < target_count and leftovers:
            selected.append(leftovers.pop())
        selected = selected[:target_count]

    for rec in selected:
        for ent in rec["masked_entities"]:
            assert ent not in train_spans, f"Train entity leaked: {ent}"
            assert ent[2 : ent.rfind(" : ")].lower() not in train_labels_lower

    info = {
        "eligible_count": len(eligible),
        "selected_count": len(selected),
        "kinds": dict(Counter(r.get("kind", "") for r in selected)),
    }
    return selected, info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--abox-entities", type=Path, default=Path("abox_index/entities.txt"))
    ap.add_argument("--train-jsonl", type=Path, default=Path("data/processed/train.jsonl"))
    ap.add_argument("--dev-jsonl", type=Path, default=Path("data/processed/dev.jsonl"))
    ap.add_argument("--test-jsonl", type=Path, default=Path("data/processed/test.jsonl"))
    ap.add_argument("--cache-dir", type=Path, default=Path("cache/mintaka"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/unanswerable"))
    ap.add_argument("--dev-target", type=int, default=100)
    ap.add_argument("--test-target", type=int, default=300)
    ap.add_argument("--min-created-at", type=str, default="2016-05-01")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.perf_counter()
    abox_lower = _load_abox_entities_lower(args.abox_entities)
    train_spans, train_labels_lower, train_text_lower = _load_train_entity_data(args.train_jsonl)
    print(f"Loaded {len(abox_lower)} ABox entities and {len(train_labels_lower)} train entities.", flush=True)

    dev_post, test_post, mintaka_summary = build_post2016_mintaka(
        abox_lower=abox_lower,
        train_labels_lower=train_labels_lower,
        train_text_lower=train_text_lower,
        cache_dir=args.cache_dir,
        dev_target=args.dev_target,
        test_target=args.test_target,
        min_created_at=args.min_created_at,
        seed=args.seed,
    )
    _write_jsonl(args.out_dir / "dev_oov_post2016.jsonl", dev_post)
    _write_jsonl(args.out_dir / "test_oov_post2016.jsonl", test_post)

    dev_unseen, dev_unseen_info = build_unseen_lcquad_oov(
        "dev", args.dev_jsonl, abox_lower, train_spans, train_labels_lower, train_text_lower, args.dev_target, args.seed
    )
    test_unseen, test_unseen_info = build_unseen_lcquad_oov(
        "test", args.test_jsonl, abox_lower, train_spans, train_labels_lower, train_text_lower, args.test_target, args.seed
    )
    _write_jsonl(args.out_dir / "dev_oov_unseen_entity.jsonl", dev_unseen)
    _write_jsonl(args.out_dir / "test_oov_unseen_entity.jsonl", test_unseen)

    summary = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "min_created_at": args.min_created_at,
        "seed": args.seed,
        "mintaka_post2016": mintaka_summary,
        "unseen_lcquad_entity": {
            "dev": dev_unseen_info,
            "test": test_unseen_info,
        },
    }
    sum_path = args.out_dir / "oov_benchmark_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== OOV Benchmark Summary ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("\n=== 5 Sample Post-2016 Mintaka Questions (test) ===", flush=True)
    for r in test_post[:5]:
        ents = [(e["wiki_title"], e["wiki_created_at"][:10]) for e in r["post2016_entities"]]
        print(f"  [{r['id']}] ({r['kind']}/{r['mintaka_complexity']}) {r['question']} | {ents}", flush=True)


if __name__ == "__main__":
    main()
