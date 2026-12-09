"""Preprocess LC-QuAD 1.0 into deterministic train/dev/test JSONL splits.

Verifies 100% lossless round-trip conversion between canonical SPARQL and
SPARKLE-style verbalized SPARQL across all 5,000 LC-QuAD 1.0 records.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from src.sparql_format import (
    STRUCTURAL_TOKENS,
    canonicalize_sparql,
    fix_known_lcquad_typos,
    query_kind,
    sparql_to_verbalized,
    verbalized_to_sparql,
)


def _convert_records(raw_records: list[dict], split_name: str) -> tuple[list[dict], int]:
    """Convert raw LC-QuAD records and assert 100% lossless SPARQL round-trip."""
    converted: list[dict] = []
    typos_fixed = 0
    for rec in raw_records:
        question = " ".join(rec["corrected_question"].split())
        if not question:
            raise ValueError(f"{split_name} _id={rec['_id']} has empty corrected_question")

        _, fixed = fix_known_lcquad_typos(rec["sparql_query"])
        if fixed:
            typos_fixed += 1

        canonical = canonicalize_sparql(rec["sparql_query"])
        verbalized = sparql_to_verbalized(canonical)
        round_trip = verbalized_to_sparql(verbalized, strict=True)
        if round_trip != canonical:
            raise AssertionError(
                f"Round-trip mismatch on {split_name} _id={rec['_id']}:\n"
                f"  canonical:  {canonical}\n"
                f"  verbalized: {verbalized}\n"
                f"  round_trip: {round_trip}"
            )

        converted.append(
            {
                "id": str(rec["_id"]),
                "question": question,
                "sparql": canonical,
                "verbalized": verbalized,
                "kind": query_kind(canonical),
                "template_id": rec.get("sparql_template_id"),
            }
        )
    return converted, typos_fixed


def _stratified_split(
    records: list[dict], dev_ratio: float, seed: int
) -> tuple[list[dict], list[dict]]:
    """Split records into (train, dev) stratified by query kind."""
    rng = random.Random(seed)
    by_kind: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        by_kind[rec["kind"]].append(rec)

    train_out: list[dict] = []
    dev_out: list[dict] = []
    for kind in sorted(by_kind):
        bucket = list(by_kind[kind])
        rng.shuffle(bucket)
        n_dev = int(round(len(bucket) * dev_ratio))
        dev_out.extend(bucket[:n_dev])
        train_out.extend(bucket[n_dev:])

    rng.shuffle(train_out)
    rng.shuffle(dev_out)
    return train_out, dev_out


def _write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _audit_tokenizer(model_id: str, splits: dict[str, list[dict]]) -> dict:
    """Audit <unk> token counts and max lengths under a HuggingFace tokenizer."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.add_tokens(STRUCTURAL_TOKENS)
    unk_id = tokenizer.unk_token_id

    audit: dict[str, dict] = {"model": model_id, "vocab_size": len(tokenizer), "splits": {}}
    for name, rows in splits.items():
        q_unk = 0
        v_unk = 0
        max_q = 0
        max_v = 0
        for row in rows:
            q_ids = tokenizer(row["question"], add_special_tokens=True).input_ids
            v_ids = tokenizer(row["verbalized"], add_special_tokens=True).input_ids
            q_unk += sum(1 for t in q_ids if t == unk_id)
            v_unk += sum(1 for t in v_ids if t == unk_id)
            max_q = max(max_q, len(q_ids))
            max_v = max(max_v, len(v_ids))
        audit["splits"][name] = {
            "question_unk_tokens": q_unk,
            "verbalized_unk_tokens": v_unk,
            "max_question_tokens": max_q,
            "max_verbalized_tokens": max_v,
        }
    return audit


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", type=Path, default=Path("lcquad_data"))
    ap.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--dev-ratio", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--check-tokenizer",
        type=str,
        default=None,
        help="Optional HuggingFace tokenizer ID (e.g., t5-small or google/flan-t5-small) to audit <unk> tokens.",
    )
    args = ap.parse_args()

    raw_train = json.loads((args.input_dir / "train-data.json").read_text(encoding="utf-8"))
    raw_test = json.loads((args.input_dir / "test-data.json").read_text(encoding="utf-8"))

    all_train, train_typos = _convert_records(raw_train, "train")
    test_rows, test_typos = _convert_records(raw_test, "test")
    train_rows, dev_rows = _stratified_split(all_train, args.dev_ratio, args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    splits = {"train": train_rows, "dev": dev_rows, "test": test_rows}
    for name, rows in splits.items():
        _write_jsonl(args.output_dir / f"{name}.jsonl", rows)

    stats = {
        "seed": args.seed,
        "dev_ratio": args.dev_ratio,
        "round_trip_verified": True,
        "typos_fixed": {"train": train_typos, "test": test_typos},
        "counts": {name: len(rows) for name, rows in splits.items()},
        "kinds": {name: dict(Counter(r["kind"] for r in rows)) for name, rows in splits.items()},
        "samples": test_rows[:2],
    }

    if args.check_tokenizer:
        stats["tokenizer_audit"] = _audit_tokenizer(args.check_tokenizer, splits)

    (args.output_dir / "stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(
        f"Verified 100% lossless round-trip across {len(all_train) + len(test_rows)} queries "
        f"(typos fixed: train={train_typos}, test={test_typos})."
    )
    for name, rows in splits.items():
        print(f"  {name:5s}: {len(rows):4d} rows  kinds={stats['kinds'][name]}")
    if "tokenizer_audit" in stats:
        print("Tokenizer audit:", json.dumps(stats["tokenizer_audit"], indent=2))
    print("\nSample verbalized pairs:")
    for s in stats["samples"]:
        print(f"  Q: {s['question']}")
        print(f"  V: {s['verbalized']}\n")


if __name__ == "__main__":
    main()
