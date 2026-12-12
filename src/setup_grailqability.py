"""Download GrailQAbility, build collision-free Freebase MID<->name mapping, and audit round-trip.

Downloads official GrailQAbility (`GrailQAbility_dataset.zip`), ontology files, and
evaluator into `data/grailqability/`, constructs deterministic collision-free
`mid_vocab.json` (`MID <-> verbal_name`), verifies 100% lossless S-expression
round-trip conversion, audits `<unk>` tokens under `google/flan-t5-large`, and
exports processed JSONL splits.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import urllib.request
import zipfile

from transformers import AutoTokenizer

from src.freebase_format import canonicalize_sexpr, sanitize_label, sexpr_to_verbalized, tokenize_sexpr, verbalized_to_sexpr
from src.sparql_format import STRUCTURAL_TOKENS

BASE_RAW_URL = "https://raw.githubusercontent.com/dair-iitd/GrailQAbility/master"
ONTOLOGY_FILES = (
    "domain_dict",
    "domain_info",
    "fb_roles",
    "fb_types",
    "full_reverse_properties.json",
    "reverse_properties",
)
_MID_RE = re.compile(r"^(?:m|g)\.[A-Za-z0-9_]+$")


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"Downloading {url} -> {dest}...", flush=True)
        dest.write_bytes(urllib.request.urlopen(url, timeout=60).read())
    return dest


def _extract_datasets(raw_dir: Path, zip_path: Path) -> dict[str, Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            target = raw_dir / Path(member).name
            if member.endswith(".json") and not target.exists():
                target.write_bytes(zf.read(member))

    splits: dict[str, Path] = {}
    for p in sorted(raw_dir.glob("*.json")):
        low = p.name.lower()
        if "train" in low:
            splits["train"] = p
        elif "dev" in low:
            splits["dev"] = p
        elif "test" in low:
            splits["test"] = p
    if set(splits) != {"train", "dev", "test"}:
        raise RuntimeError(f"Expected train/dev/test JSONs in {raw_dir}, found: {[p.name for p in raw_dir.glob('*.json')]}")
    return splits


def _build_mid_vocab(split_records: dict[str, list[dict]]) -> tuple[dict[str, str], dict[str, str], dict]:
    """Build deterministic 1-to-1 `mid <-> verbal_name` dictionary across all splits."""
    mid_meta: dict[str, tuple[str, str]] = {}
    all_sexpr_mids: set[str] = set()

    for rows in split_records.values():
        for rec in rows:
            gq = rec.get("graph_query") or {}
            for node in gq.get("nodes") or []:
                nid = str(node.get("id") or "")
                if _MID_RE.match(nid):
                    fname = sanitize_label(str(node.get("friendly_name") or ""))
                    ncls = str(node.get("class") or "")
                    if nid not in mid_meta or (not mid_meta[nid][0] and fname):
                        mid_meta[nid] = (fname, ncls)

            for ans in rec.get("answer") or []:
                if isinstance(ans, dict) and ans.get("answer_type") == "Entity":
                    aid = str(ans.get("answer_argument") or "")
                    ename = sanitize_label(str(ans.get("entity_name") or ""))
                    if _MID_RE.match(aid) and aid not in mid_meta and ename:
                        mid_meta[aid] = (ename, "")

            for key in ("s_expression", "Orgs_expression"):
                expr = str(rec.get(key) or "")
                if expr and expr != "NK":
                    for tok in tokenize_sexpr(expr):
                        if _MID_RE.match(tok):
                            all_sexpr_mids.add(tok)

    all_mids = sorted(set(mid_meta) | all_sexpr_mids)
    by_name: dict[str, list[str]] = defaultdict(list)
    fallback_mids = 0
    for mid in all_mids:
        fname, _ = mid_meta.get(mid, ("", ""))
        if not fname:
            fallback_mids += 1
            by_name[mid].append(mid)
        else:
            by_name[fname].append(mid)

    mid_to_verbal: dict[str, str] = {}
    verbal_to_mid: dict[str, str] = {}
    raw_collisions = 0

    for base_name, mids in sorted(by_name.items()):
        if len(mids) == 1:
            mid = mids[0]
            cand = base_name
            while cand in verbal_to_mid:
                cand = f"{base_name} ({mid})"
            mid_to_verbal[mid] = cand
            verbal_to_mid[cand] = mid
            continue

        raw_collisions += len(mids)
        for mid in sorted(mids):
            _, ncls = mid_meta.get(mid, ("", ""))
            cls_tail = ncls.split(".")[-1].replace("_", " ") if ncls else ""
            cand = f"{base_name} ({cls_tail})" if cls_tail else base_name
            if cand in verbal_to_mid:
                idx = 1
                while f"{cand} #{idx}" in verbal_to_mid:
                    idx += 1
                cand = f"{cand} #{idx}"
            mid_to_verbal[mid] = cand
            verbal_to_mid[cand] = mid

    assert len(mid_to_verbal) == len(verbal_to_mid) == len(all_mids), "Bijection check failed"
    stats = {
        "total_unique_mids": len(all_mids),
        "sexpr_mids": len(all_sexpr_mids),
        "fallback_mids_without_name": fallback_mids,
        "name_collisions_disambiguated": raw_collisions,
    }
    return mid_to_verbal, verbal_to_mid, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=Path("data/grailqability"))
    ap.add_argument("--tokenizer-model", type=str, default="google/flan-t5-large")
    args = ap.parse_args()

    zip_path = _download(f"{BASE_RAW_URL}/GrailQAbility/GrailQAbility_dataset.zip", args.out_dir / "GrailQAbility_dataset.zip")
    _download(f"{BASE_RAW_URL}/Code/Evaluation/final_evaluation.py", args.out_dir / "eval" / "final_evaluation.py")
    for fn in ONTOLOGY_FILES:
        _download(f"{BASE_RAW_URL}/Code/Evaluation/ontology/{fn}", args.out_dir / "ontology" / fn)

    split_paths = _extract_datasets(args.out_dir / "raw", zip_path)
    split_records = {k: json.loads(p.read_text(encoding="utf-8")) for k, p in split_paths.items()}

    mid_to_verbal, verbal_to_mid, mid_stats = _build_mid_vocab(split_records)
    (args.out_dir / "mid_vocab.json").write_text(
        json.dumps({"stats": mid_stats, "mid_to_verbal": mid_to_verbal}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_model, use_fast=True)
    tokenizer.add_tokens(STRUCTURAL_TOKENS)
    unk_id = int(tokenizer.unk_token_id)

    proc_dir = args.out_dir / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict] = {}
    samples: list[dict] = []

    for split_name in ("train", "dev", "test"):
        rows = split_records[split_name]
        qtype_counts = Counter()
        miss_counts = Counter()
        level_counts = Counter()
        sexpr_checked = 0
        q_unks = 0
        v_unks = 0
        max_q_tok = 0
        max_v_tok = 0

        out_path = proc_dir / f"{split_name}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for rec in rows:
                qtype = str(rec.get("qType", ""))
                miss = tuple(sorted(rec.get("Missing_KB_elements") or []))
                level = str(rec.get("level", ""))
                qtype_counts[qtype] += 1
                miss_counts["+".join(miss) if miss else "none"] += 1
                level_counts[level] += 1

                s_expr = str(rec.get("s_expression") or "")
                org_expr = str(rec.get("Orgs_expression") or "")

                v_main = ""
                if s_expr and s_expr != "NK":
                    v_main = sexpr_to_verbalized(s_expr, mid_to_verbal)
                    rt = verbalized_to_sexpr(v_main, verbal_to_mid)
                    can = canonicalize_sexpr(s_expr)
                    assert rt == can, f"Round-trip mismatch in {split_name} qid={rec.get('qid')}: {rt!r} != {can!r}"
                    sexpr_checked += 1

                v_org = ""
                if org_expr and org_expr != "NK":
                    v_org = sexpr_to_verbalized(org_expr, mid_to_verbal)
                    rt_org = verbalized_to_sexpr(v_org, verbal_to_mid)
                    can_org = canonicalize_sexpr(org_expr)
                    assert rt_org == can_org, f"Org round-trip mismatch in {split_name} qid={rec.get('qid')}"
                    sexpr_checked += 1

                q_ids = tokenizer.encode(rec["question"], add_special_tokens=False)
                q_unks += sum(1 for tid in q_ids if tid == unk_id)
                max_q_tok = max(max_q_tok, len(q_ids))
                v_for_audit = v_main or v_org
                if v_for_audit:
                    v_ids = tokenizer.encode(v_for_audit, add_special_tokens=False)
                    v_unks += sum(1 for tid in v_ids if tid == unk_id)
                    max_v_tok = max(max_v_tok, len(v_ids))

                out_row = {
                    "id": str(rec["qid"]),
                    "question": rec["question"],
                    "qType": qtype,
                    "Missing_KB_elements": list(rec.get("Missing_KB_elements") or []),
                    "level": level,
                    "s_expression": s_expr,
                    "Orgs_expression": org_expr,
                    "verbalized": v_main,
                    "org_verbalized": v_org,
                    "answer": rec.get("answer"),
                    "Organswer": rec.get("Organswer"),
                    "graph_query": rec.get("graph_query"),
                }
                f.write(json.dumps(out_row, ensure_ascii=False) + "\n")
                if split_name == "dev" and len(samples) < 3 and v_org and rec.get("qType") == "U":
                    samples.append(out_row)

        summary[split_name] = {
            "total": len(rows),
            "qType": dict(qtype_counts),
            "Missing_KB_elements": dict(miss_counts),
            "level": dict(level_counts),
            "sexprs_roundtrip_verified": sexpr_checked,
            "question_unk_tokens": q_unks,
            "verbalized_unk_tokens": v_unks,
            "max_question_tokens": max_q_tok,
            "max_verbalized_tokens": max_v_tok,
        }

    (args.out_dir / "setup_audit.json").write_text(
        json.dumps({"mid_stats": mid_stats, "splits": summary}, indent=2),
        encoding="utf-8",
    )
    print("Verified 100% lossless S-expression round-trip across all splits.")
    print("MID vocab stats:", json.dumps(mid_stats))
    for k, v in summary.items():
        print(f"  {k}: {json.dumps(v)}")
    print("\nSample unanswerable GrailQAbility verbalized queries:")
    for s in samples:
        print(f"  [{s['Missing_KB_elements']}] Q: {s['question']}")
        print(f"    org_expr : {s['Orgs_expression']}")
        print(f"    verbal   : {s['org_verbalized']}")


if __name__ == "__main__":
    main()
