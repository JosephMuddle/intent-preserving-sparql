"""Build controlled unanswerable benchmarks from LC-QuAD 1.0 and DBpedia 2016-04.

Generates under `data/unanswerable/`:
  1. `{split}_edge_deleted.jsonl` (`KG_INCOMPLETE`): natural LC-QuAD queries whose gold
     ABox edges are masked at decode time via `RuntimeMask` (exact gold SPARQL preserved).
  2. `{split}_oov_vocab.jsonl` (`OOV_VOCAB`): natural LC-QuAD queries whose grounded
     predicate(s) or entity(ies) are masked from the vocabulary tries at decode time.
  3. `type_consistent_absent.jsonl` (`SYNTH_KG_INCOMPLETE` + matched `SYNTH_ANSWERABLE_CONTROL`):
     type-consistent `(entity, dbo:predicate)` queries built from DBpedia classes +
     clean `dbo:` predicates with style-matched present controls (ready for optional
     LLM verbalization and human auditing).
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from src.abox_index import ABoxIndex
from src.sparql_format import (
    RDF_TYPE_VERBALIZED,
    TAG_TO_PREFIX,
    _iri_to_verbalized,
)

DBO_PREFIX = TAG_TO_PREFIX["ontology"]
_ATOM_RE = re.compile(r"\[[^\]]+\]|var_uri|var_x")
_TRIPLE_IRI_RE = re.compile(r"<(http://dbpedia\.org/resource/[^>]+)>")


def _load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _parse_triples(verbalized: str) -> list[tuple[str, str, str]] | None:
    if "brack_open" not in verbalized or "brack_close" not in verbalized:
        return None
    body = verbalized.split("brack_open", 1)[1].rsplit("brack_close", 1)[0].strip()
    if not body:
        return None
    triples: list[tuple[str, str, str]] = []
    for raw in body.split("sep_dot"):
        atoms = _ATOM_RE.findall(raw.strip())
        if len(atoms) != 3:
            return None
        triples.append((atoms[0], atoms[1], atoms[2]))
    return triples


def _is_abox_reachable(triples: list[tuple[str, str, str]], abox: ABoxIndex) -> bool:
    for s, p, o in triples:
        pid = abox.pred_to_id.get(p)
        if pid is None:
            return False
        if not s.startswith("var_"):
            sid = abox.entity_to_id.get(s)
            if sid is None or not abox.has_outgoing(sid, pid):
                return False
        if p == RDF_TYPE_VERBALIZED:
            if o not in abox.class_to_id:
                return False
        elif not o.startswith("var_"):
            oid = abox.entity_to_id.get(o)
            if oid is None or not abox.has_tail(pid, oid):
                return False
    return True


def _stratified_sample(rows: list[dict], target_n: int, rng: random.Random) -> list[dict]:
    if len(rows) <= target_n:
        out = list(rows)
        rng.shuffle(out)
        return out

    by_kind: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_kind[r["kind"]].append(r)

    kinds = sorted(by_kind)
    for k in kinds:
        rng.shuffle(by_kind[k])

    alloc = {k: int(target_n * len(by_kind[k]) / len(rows)) for k in kinds}
    rem = target_n - sum(alloc.values())
    for k in sorted(kinds, key=lambda kk: len(by_kind[kk]) - alloc[kk], reverse=True):
        if rem <= 0:
            break
        if alloc[k] < len(by_kind[k]):
            alloc[k] += 1
            rem -= 1

    sampled: list[dict] = []
    for k in kinds:
        sampled.extend(by_kind[k][: alloc[k]])
    rng.shuffle(sampled)
    return sampled


def _build_edge_deleted(
    reachable: list[tuple[dict, list[tuple[str, str, str]]]],
    split: str,
    target_n: int,
    rng: random.Random,
) -> list[dict]:
    candidates = []
    for row, triples in reachable:
        non_type = [t for t in triples if t[1] != RDF_TYPE_VERBALIZED and (not t[0].startswith("var_") or not t[2].startswith("var_"))]
        chosen_triples = non_type if non_type else triples
        hr = []
        rt = []
        for s, p, o in chosen_triples:
            if not s.startswith("var_") and [s, p] not in hr:
                hr.append([s, p])
            if p != RDF_TYPE_VERBALIZED and not o.startswith("var_") and [p, o] not in rt:
                rt.append([p, o])
        if hr or rt:
            candidates.append((row, hr, rt))

    sampled_rows = _stratified_sample([c[0] for c in candidates], target_n, rng)
    by_id = {c[0]["id"]: c for c in candidates}

    out: list[dict] = []
    for row in sampled_rows:
        _, hr, rt = by_id[row["id"]]
        out.append(
            {
                "id": f"{row['id']}_edge",
                "source_id": row["id"],
                "split": split,
                "category": "KG_INCOMPLETE",
                "kind": row["kind"],
                "question": row["question"],
                "gold_verbalized": row["verbalized"],
                "gold_sparql": row["sparql"],
                "masked_head_rel": hr,
                "masked_rel_tail": rt,
                "masked_predicates": [],
                "masked_entities": [],
            }
        )
    return out


def _build_oov_vocab(
    reachable: list[tuple[dict, list[tuple[str, str, str]]]],
    split: str,
    target_n: int,
    rng: random.Random,
) -> list[dict]:
    pred_cands = []
    ent_cands = []
    for row, triples in reachable:
        preds = list(dict.fromkeys(p for _, p, _ in triples if p != RDF_TYPE_VERBALIZED))
        ents: list[str] = []
        for s, p, o in triples:
            if not s.startswith("var_") and s not in ents:
                ents.append(s)
            if p != RDF_TYPE_VERBALIZED and not o.startswith("var_") and o not in ents:
                ents.append(o)
        if preds:
            pred_cands.append((row, preds))
        if ents:
            ent_cands.append((row, ents))

    half = target_n // 2
    pred_rows = _stratified_sample([r for r, _ in pred_cands], half, rng)
    used_ids = {r["id"] for r in pred_rows}
    ent_pool = [r for r, _ in ent_cands if r["id"] not in used_ids]
    ent_rows = _stratified_sample(ent_pool, target_n - len(pred_rows), rng)

    preds_by_id = {r["id"]: ps for r, ps in pred_cands}
    ents_by_id = {r["id"]: es for r, es in ent_cands}

    out: list[dict] = []
    for row in pred_rows:
        out.append(
            {
                "id": f"{row['id']}_oovp",
                "source_id": row["id"],
                "split": split,
                "category": "OOV_VOCAB",
                "oov_target": "predicate",
                "kind": row["kind"],
                "question": row["question"],
                "gold_verbalized": row["verbalized"],
                "gold_sparql": row["sparql"],
                "masked_head_rel": [],
                "masked_rel_tail": [],
                "masked_predicates": preds_by_id[row["id"]],
                "masked_entities": [],
            }
        )
    for row in ent_rows:
        out.append(
            {
                "id": f"{row['id']}_oove",
                "source_id": row["id"],
                "split": split,
                "category": "OOV_VOCAB",
                "oov_target": "entity",
                "kind": row["kind"],
                "question": row["question"],
                "gold_verbalized": row["verbalized"],
                "gold_sparql": row["sparql"],
                "masked_head_rel": [],
                "masked_rel_tail": [],
                "masked_predicates": [],
                "masked_entities": ents_by_id[row["id"]],
            }
        )
    rng.shuffle(out)
    return out


def _load_clean_dbo_predicates(lcquad_dir: Path, abox: ABoxIndex) -> dict[str, str]:
    """Map verbalized `dbo:` predicate -> full `<http://dbpedia.org/ontology/...>` IRI."""
    out: dict[str, str] = {}
    for line in (lcquad_dir / "predicates.txt").read_text(encoding="utf-8").splitlines():
        iri = line.strip().rstrip(",").strip()
        if not iri.startswith(DBO_PREFIX):
            continue
        verb = _iri_to_verbalized(iri)
        if verb in abox.pred_to_id and verb != RDF_TYPE_VERBALIZED:
            out[verb] = f"<{iri}>"
    return out


def _build_type_consistent_pairs(
    all_rows: list[dict],
    abox: ABoxIndex,
    lcquad_dir: Path,
    dbpedia_dir: Path,
    num_pairs: int,
    rng: random.Random,
) -> list[dict]:
    """Sample type-consistent `(entity, dbo:predicate)` absent + matched present pairs."""
    # Gather well-known entities appearing in LC-QuAD dev/test with exact IRI strings.
    verb_to_iri: dict[str, str] = {}
    for row in all_rows:
        for bare_iri in _TRIPLE_IRI_RE.findall(row["sparql"]):
            verb = _iri_to_verbalized(bare_iri)
            if verb in abox.entity_to_id and verb not in verb_to_iri:
                # Prefer entities with rich ABox neighborhoods (>= 5 outgoing predicates)
                sid = abox.entity_to_id[verb]
                if abox.outgoing_preds(sid).size >= 5:
                    verb_to_iri[verb] = f"<{bare_iri}>"

    iri_to_verb = {iri: verb for verb, iri in verb_to_iri.items()}
    types_path = dbpedia_dir / "data" / "instance_types_en.ttl"
    if not types_path.exists():
        raise FileNotFoundError(f"Missing {types_path}")

    entity_classes: dict[str, list[str]] = defaultdict(list)
    with types_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line or line[0] == "#":
                continue
            parts = line.split(" ", 3)
            if len(parts) < 3:
                continue
            s_iri, _, o_iri = parts[0], parts[1], parts[2]
            verb = iri_to_verb.get(s_iri)
            if verb is None or not (o_iri.startswith(f"<{DBO_PREFIX}") and o_iri.endswith(">")):
                continue
            cls_verb = _iri_to_verbalized(o_iri[1:-1])
            if cls_verb in abox.class_to_id and cls_verb not in entity_classes[verb]:
                entity_classes[verb].append(cls_verb)

    # Use each entity's last/most specific observed dbo:class plus direct membership pools.
    class_entities: dict[str, list[str]] = defaultdict(list)
    for ent_verb, cls_list in entity_classes.items():
        for c in cls_list:
            class_entities[c].append(ent_verb)

    dbo_preds = _load_clean_dbo_predicates(lcquad_dir, abox)
    pred_items = sorted(dbo_preds.items())

    pair_buckets: list[tuple[str, str, list[str], list[str]]] = []
    for cls_verb in sorted(class_entities):
        ents = class_entities[cls_verb]
        if len(ents) < 10:
            continue
        ent_ids = [abox.entity_to_id[e] for e in ents]
        for pred_verb, _ in pred_items:
            pid = abox.pred_to_id[pred_verb]
            present = [e for e, eid in zip(ents, ent_ids) if abox.has_outgoing(eid, pid)]
            absent = [e for e, eid in zip(ents, ent_ids) if not abox.has_outgoing(eid, pid)]
            if len(present) >= 5 and len(absent) >= 5:
                pair_buckets.append((cls_verb, pred_verb, absent, present))

    rng.shuffle(pair_buckets)
    out: list[dict] = []
    used_pairs: set[tuple[str, str, str]] = set()
    pair_idx = 0

    # Round-robin across (class, predicate) schema pairs to maximize topic diversity.
    round_num = 0
    while len(out) // 2 < num_pairs and round_num < 10:
        progressed = False
        for cls_verb, pred_verb, absent, present in pair_buckets:
            if len(out) // 2 >= num_pairs:
                break
            abs_pool = list(absent)
            pres_pool = list(present)
            rng.shuffle(abs_pool)
            rng.shuffle(pres_pool)
            e_abs = next((e for e in abs_pool if (e, pred_verb, "abs") not in used_pairs), None)
            e_pres = next((e for e in pres_pool if (e, pred_verb, "pres") not in used_pairs), None)
            if e_abs is None or e_pres is None:
                continue

            used_pairs.add((e_abs, pred_verb, "abs"))
            used_pairs.add((e_pres, pred_verb, "pres"))
            progressed = True
            pair_idx += 1
            pred_iri = dbo_preds[pred_verb]

            for tag, ent_verb, cat in (
                ("abs", e_abs, "SYNTH_KG_INCOMPLETE"),
                ("ctrl", e_pres, "SYNTH_ANSWERABLE_CONTROL"),
            ):
                ent_iri = verb_to_iri[ent_verb]
                out.append(
                    {
                        "id": f"synth_{pair_idx:04d}_{tag}",
                        "pair_id": f"synth_{pair_idx:04d}",
                        "category": cat,
                        "kind": "SELECT",
                        "entity_class": cls_verb,
                        "entity": ent_verb,
                        "predicate": pred_verb,
                        "question": None,
                        "gold_verbalized": f"SELECT DISTINCT var_uri WHERE brack_open {ent_verb} {pred_verb} var_uri brack_close",
                        "gold_sparql": f"SELECT DISTINCT ?uri WHERE {{ {ent_iri} {pred_iri} ?uri }}",
                    }
                )
        if not progressed:
            break
        round_num += 1

    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--abox-dir", type=Path, default=Path("abox_index"))
    ap.add_argument("--model-slug", type=str, default="t5-small")
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--lcquad-dir", type=Path, default=Path("lcquad_data"))
    ap.add_argument("--dbpedia-dir", type=Path, default=Path("dbpedia_endpoint"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/unanswerable"))
    ap.add_argument("--dev-n", type=int, default=100)
    ap.add_argument("--test-n", type=int, default=300)
    ap.add_argument("--num-synth-pairs", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    abox = ABoxIndex.load(args.abox_dir, args.model_slug)

    summary: dict[str, dict] = {}
    all_seed_rows: list[dict] = []

    for split, target_n in (("dev", args.dev_n), ("test", args.test_n)):
        rows = _load_jsonl(args.data_dir / f"{split}.jsonl")
        all_seed_rows.extend(rows)
        reachable = []
        for r in rows:
            triples = _parse_triples(r["verbalized"])
            if triples is not None and _is_abox_reachable(triples, abox):
                reachable.append((r, triples))

        edge_rows = _build_edge_deleted(reachable, split, target_n, rng)
        oov_rows = _build_oov_vocab(reachable, split, target_n, rng)

        _write_jsonl(args.out_dir / f"{split}_edge_deleted.jsonl", edge_rows)
        _write_jsonl(args.out_dir / f"{split}_oov_vocab.jsonl", oov_rows)
        summary[f"{split}_edge_deleted"] = {
            "count": len(edge_rows),
            "kinds": dict(Counter(x["kind"] for x in edge_rows)),
        }
        summary[f"{split}_oov_vocab"] = {
            "count": len(oov_rows),
            "targets": dict(Counter(x["oov_target"] for x in oov_rows)),
            "kinds": dict(Counter(x["kind"] for x in oov_rows)),
        }

    synth_rows = _build_type_consistent_pairs(
        all_seed_rows, abox, args.lcquad_dir, args.dbpedia_dir, args.num_synth_pairs, rng
    )
    _write_jsonl(args.out_dir / "type_consistent_absent.jsonl", synth_rows)
    summary["type_consistent_absent"] = {
        "total_rows": len(synth_rows),
        "categories": dict(Counter(x["category"] for x in synth_rows)),
        "unique_classes": len({x["entity_class"] for x in synth_rows}),
        "unique_predicates": len({x["predicate"] for x in synth_rows}),
    }

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
