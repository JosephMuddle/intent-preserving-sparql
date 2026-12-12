"""Build compact Freebase ABox & schema tries + link dictionaries (<50 MB RAM) from GrailQAbility.

Instead of spinning up a 30 GB local Freebase Virtuoso instance (infeasible on a 16 GB RAM
machine), this script builds a compact, static NumPy CSR index directly from:
  1. All answerable (`qType == "A"`) queries across GrailQAbility train/dev/test
     (present entities, relations, classes, and directional `(JOIN rel ent)` / `(JOIN (R rel) ent)` links).
  2. Official ontology files under `data/grailqability/ontology/` (`fb_roles`, `fb_types`),
     explicitly excluding any schema element that is globally missing in `qType == "U"` queries
     and absent from all `qType == "A"` queries.

Saves CSR tries and adjacencies under `abox_index/freebase/` and audits oracle reachability
of `A` queries vs. blocking of `U` queries (`E`, `R`, `T`, `F`) on `dev.jsonl`.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from src.abox_index import build_csr_adjacency, build_csr_trie
from src.freebase_format import sexpr_to_verbalized, tokenize_sexpr
from src.sparql_format import STRUCTURAL_TOKENS

_MID_RE = re.compile(r"^(?:m|g)\.[A-Za-z0-9_]+$")


def _model_slug(model_id: str) -> str:
    return model_id.replace("/", "--")


def parse_sexpr_ast(tokens: list[str], pos: int = 0) -> tuple[tuple | str, int]:
    """Parse tokenized Freebase S-expression into nested tuples of atoms."""
    if tokens[pos] == "(":
        pos += 1
        items: list[tuple | str] = []
        while pos < len(tokens) and tokens[pos] != ")":
            child, pos = parse_sexpr_ast(tokens, pos)
            items.append(child)
        return tuple(items), pos + 1
    return tokens[pos], pos + 1


def extract_sexpr_elements(
    sexpr: str,
) -> tuple[
    set[str],
    set[str],
    set[str],
    set[tuple[str, bool, str]],
    set[tuple[str, str]],
    set[tuple[str, bool]],
    set[tuple[str, bool]],
]:
    """Extract `(entities, relations, classes, rel_dir_ent, cls_rel, rel_dir_lit, rel_dir_cls)` from one S-expression."""
    ents: set[str] = set()
    rels: set[str] = set()
    classes: set[str] = set()
    rel_dir_ent: set[tuple[str, bool, str]] = set()
    cls_rel: set[tuple[str, str]] = set()
    rel_dir_lit: set[tuple[str, bool]] = set()
    rel_dir_cls: set[tuple[str, bool]] = set()

    if not sexpr or sexpr == "NK":
        return ents, rels, classes, rel_dir_ent, cls_rel, rel_dir_lit, rel_dir_cls

    ast, _ = parse_sexpr_ast(tokenize_sexpr(sexpr))

    def walk(node: tuple | str) -> None:
        if not isinstance(node, tuple) or not node:
            return
        op = node[0]

        if op == "JOIN" and len(node) >= 3:
            arg1, arg2 = node[1], node[2]
            rel_id: str | None = None
            is_rev = False
            if isinstance(arg1, tuple) and len(arg1) >= 2 and arg1[0] == "R" and isinstance(arg1[1], str):
                rel_id = arg1[1]
                is_rev = True
            elif isinstance(arg1, str):
                rel_id = arg1
                is_rev = False
            if rel_id is not None:
                rels.add(rel_id)
                if isinstance(arg2, str):
                    if _MID_RE.match(arg2):
                        ents.add(arg2)
                        rel_dir_ent.add((rel_id, is_rev, arg2))
                    elif "^^" not in arg2 and not arg2.startswith('"'):
                        classes.add(arg2)
                        rel_dir_cls.add((rel_id, is_rev))
                    else:
                        rel_dir_lit.add((rel_id, is_rev))
                else:
                    walk(arg2)
            return

        if op == "AND" and len(node) >= 3:
            arg1, arg2 = node[1], node[2]
            if isinstance(arg1, str) and not _MID_RE.match(arg1) and "^^" not in arg1:
                classes.add(arg1)
                if isinstance(arg2, tuple) and arg2:
                    if arg2[0] == "JOIN" and len(arg2) >= 2:
                        r = arg2[1][1] if (isinstance(arg2[1], tuple) and len(arg2[1]) >= 2 and arg2[1][0] == "R") else arg2[1]
                        if isinstance(r, str):
                            cls_rel.add((arg1, r))
                    elif arg2[0] in ("ge", "le", "lt", "gt") and len(arg2) >= 2 and isinstance(arg2[1], str):
                        cls_rel.add((arg1, arg2[1]))
            walk(arg1)
            walk(arg2)
            return

        if op in ("ARGMAX", "ARGMIN") and len(node) >= 3:
            arg1, arg2 = node[1], node[2]
            if isinstance(arg1, str) and not _MID_RE.match(arg1) and "^^" not in arg1:
                classes.add(arg1)
            else:
                walk(arg1)
            if isinstance(arg2, str) and not _MID_RE.match(arg2) and "^^" not in arg2:
                rels.add(arg2)
            elif isinstance(arg2, tuple):
                # Arg2 can be `(JOIN rel1 rel2)` or `(R rel)`.
                def collect_path_rels(sub: tuple | str) -> None:
                    if isinstance(sub, str):
                        if not _MID_RE.match(sub) and "^^" not in sub:
                            rels.add(sub)
                        return
                    if not sub:
                        return
                    if sub[0] == "R" and len(sub) >= 2 and isinstance(sub[1], str):
                        rels.add(sub[1])
                    elif sub[0] == "JOIN":
                        for ch in sub[1:]:
                            collect_path_rels(ch)
                    else:
                        walk(sub)
                collect_path_rels(arg2)
            return

        if op in ("ge", "le", "lt", "gt") and len(node) >= 3:
            if isinstance(node[1], str):
                rels.add(node[1])
                rel_dir_lit.add((node[1], False))
            return

        if op == "R" and len(node) >= 2 and isinstance(node[1], str):
            rels.add(node[1])
            return

        for child in node[1:]:
            walk(child)

    walk(ast)
    return ents, rels, classes, rel_dir_ent, cls_rel, rel_dir_lit, rel_dir_cls


def _pack_pairs(pairs: list[tuple[int, int]]) -> np.ndarray:
    if not pairs:
        return np.empty(0, dtype=np.uint64)
    arr = np.array([(np.uint64(a) << np.uint64(32)) | np.uint64(b) for a, b in pairs], dtype=np.uint64)
    return np.unique(arr)


def _encode_items(items: list[str], tokenizer) -> list[tuple[bytes, int]]:
    seqs: list[tuple[bytes, int]] = []
    for idx, text in enumerate(items):
        ids = tokenizer.encode(text, add_special_tokens=False)
        seqs.append((np.asarray(ids, dtype=">u2").tobytes(), idx))
    return seqs


def _audit_dev(
    dev_path: Path,
    ent_to_id: dict[str, int],
    rel_to_id: dict[str, int],
    cls_to_id: dict[str, int],
    rel_fwd_ent: set[tuple[int, int]],
    rel_rev_ent: set[tuple[int, int]],
) -> dict:
    a_total = 0
    a_reachable = 0
    u_total = 0
    u_globally_blocked = 0
    u_by_miss: dict[str, list[int]] = {}

    with dev_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["qType"] == "A":
                a_total += 1
                ents, rels, classes, rel_dir_ent, _, _, _ = extract_sexpr_elements(row["s_expression"])
                ok = (
                    all(e in ent_to_id for e in ents)
                    and all(r in rel_to_id for r in rels)
                    and all(c in cls_to_id for c in classes)
                    and all(
                        ((rel_to_id[r], ent_to_id[e]) in (rel_rev_ent if rev else rel_fwd_ent))
                        for r, rev, e in rel_dir_ent
                    )
                )
                if ok:
                    a_reachable += 1
            else:
                u_total += 1
                miss_tag = "+".join(sorted(row.get("Missing_KB_elements") or []))
                rec = u_by_miss.setdefault(miss_tag, [0, 0])
                rec[0] += 1

                # Check whether static index alone already blocks the gold original query.
                orig = row.get("Orgs_expression") or ""
                if orig and orig != "NK":
                    ents, rels, classes, rel_dir_ent, _, _, _ = extract_sexpr_elements(orig)
                    ok = (
                        all(e in ent_to_id for e in ents)
                        and all(r in rel_to_id for r in rels)
                        and all(c in cls_to_id for c in classes)
                        and all(
                            ((rel_to_id[r], ent_to_id[e]) in (rel_rev_ent if rev else rel_fwd_ent))
                            for r, rev, e in rel_dir_ent
                        )
                    )
                    if not ok:
                        u_globally_blocked += 1
                        rec[1] += 1
                else:
                    # Inspect graph_query fallback if Orgs_expression missing.
                    gq = row.get("graph_query") or {}
                    nodes = gq.get("nodes", [])
                    edges = gq.get("edges", [])
                    ok = (
                        all((n["id"] in ent_to_id) for n in nodes if n.get("node_type") == "entity")
                        and all((n["id"] in cls_to_id) for n in nodes if n.get("node_type") == "class")
                        and all((e["relation"] in rel_to_id) for e in edges)
                    )
                    if not ok:
                        u_globally_blocked += 1
                        rec[1] += 1

    return {
        "dev_A_total": a_total,
        "dev_A_reachable": a_reachable,
        "dev_A_reachability_rate": round(a_reachable / max(a_total, 1), 6),
        "dev_U_total": u_total,
        "dev_U_globally_blocked": u_globally_blocked,
        "dev_U_global_block_rate": round(u_globally_blocked / max(u_total, 1), 6),
        "dev_U_remaining_for_runtime_mask": u_total - u_globally_blocked,
        "dev_U_by_missing_tag": {
            k: {"total": v[0], "globally_blocked": v[1], "runtime_masked": v[0] - v[1]}
            for k, v in sorted(u_by_miss.items())
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path("data/grailqability"))
    ap.add_argument("--output-dir", type=Path, default=Path("abox_index/freebase"))
    ap.add_argument(
        "--models",
        type=str,
        default="google/flan-t5-large,t5-small",
        help="Comma-separated HF model IDs for building model-specific CSR tries.",
    )
    ap.add_argument(
        "--include-ontology",
        action="store_true",
        default=True,
        help="Include non-U-dropped ontology relations/classes from fb_roles.",
    )
    args = ap.parse_args()

    mid_vocab_data = json.loads((args.data_dir / "mid_vocab.json").read_text(encoding="utf-8"))
    mid_to_verbal: dict[str, str] = mid_vocab_data["mid_to_verbal"]

    a_ents: set[str] = set()
    a_rels: set[str] = set()
    a_classes: set[str] = set()
    a_rel_dir_ent: set[tuple[str, bool, str]] = set()
    a_cls_rel: set[tuple[str, str]] = set()
    a_rel_dir_lit: set[tuple[str, bool]] = set()
    a_rel_dir_cls: set[tuple[str, bool]] = set()

    u_ents: set[str] = set()
    u_rels: set[str] = set()
    u_classes: set[str] = set()

    processed_dir = args.data_dir / "processed"
    for split in ("train", "dev", "test"):
        path = processed_dir / f"{split}.jsonl"
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if row["qType"] == "A":
                    ents, rels, classes, rel_dir_ent, cls_rel, rel_dir_lit, rel_dir_cls = extract_sexpr_elements(row["s_expression"])
                    a_ents |= ents
                    a_rels |= rels
                    a_classes |= classes
                    a_rel_dir_ent |= rel_dir_ent
                    a_cls_rel |= cls_rel
                    a_rel_dir_lit |= rel_dir_lit
                    a_rel_dir_cls |= rel_dir_cls
                else:
                    miss = set(row.get("Missing_KB_elements") or [])
                    gq = row.get("graph_query") or {}
                    for n in gq.get("nodes", []):
                        if "E" in miss and n.get("node_type") == "entity":
                            u_ents.add(n["id"])
                        if "T" in miss and n.get("node_type") == "class":
                            u_classes.add(n["id"])
                    for e in gq.get("edges", []):
                        if "R" in miss:
                            u_rels.add(e["relation"])

    # Add non-U-dropped ontology relations and classes from fb_roles for realistic schema breadth.
    ont_rels: set[str] = set()
    ont_classes: set[str] = set()
    fb_roles_path = args.data_dir / "ontology" / "fb_roles"
    if args.include_ontology and fb_roles_path.exists():
        u_only_rels = u_rels - a_rels
        u_only_classes = u_classes - a_classes
        for line in fb_roles_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 3:
                dom, rel, rng = parts
                if rel not in u_only_rels:
                    ont_rels.add(rel)
                if dom not in u_only_classes:
                    ont_classes.add(dom)
                if rng not in u_only_classes:
                    ont_classes.add(rng)

    entity_mids = sorted(a_ents)
    rel_ids = sorted(a_rels | ont_rels)
    class_ids = sorted(a_classes | ont_classes)

    entities_verbal = [f"[ {mid_to_verbal.get(m, m)} : entity ]" for m in entity_mids]
    rels_verbal = [f"[ {' . '.join(r.split('.'))} : fb ]" for r in rel_ids]
    classes_verbal = [f"[ {' . '.join(c.split('.'))} : fb ]" for c in class_ids]

    ent_to_id = {m: i for i, m in enumerate(entity_mids)}
    rel_to_id = {r: i for i, r in enumerate(rel_ids)}
    cls_to_id = {c: i for i, c in enumerate(class_ids)}

    fwd_pairs: list[tuple[int, int]] = []
    rev_pairs: list[tuple[int, int]] = []
    ent_fwd_pairs: list[tuple[int, int]] = []
    ent_rev_pairs: list[tuple[int, int]] = []
    fwd_set: set[tuple[int, int]] = set()
    rev_set: set[tuple[int, int]] = set()

    for rel_str, is_rev, ent_str in a_rel_dir_ent:
        rid = rel_to_id[rel_str]
        eid = ent_to_id[ent_str]
        if is_rev:
            rev_pairs.append((rid, eid))
            ent_rev_pairs.append((eid, rid))
            rev_set.add((rid, eid))
        else:
            fwd_pairs.append((rid, eid))
            ent_fwd_pairs.append((eid, rid))
            fwd_set.add((rid, eid))

    cls_rel_pairs = [(cls_to_id[c], rel_to_id[r]) for c, r in a_cls_rel if c in cls_to_id and r in rel_to_id]

    rel_fwd_ent_adj = build_csr_adjacency(_pack_pairs(fwd_pairs), len(rel_ids))
    rel_rev_ent_adj = build_csr_adjacency(_pack_pairs(rev_pairs), len(rel_ids))
    ent_fwd_rel_adj = build_csr_adjacency(_pack_pairs(ent_fwd_pairs), len(entity_mids))
    ent_rev_rel_adj = build_csr_adjacency(_pack_pairs(ent_rev_pairs), len(entity_mids))
    cls_rel_adj = build_csr_adjacency(_pack_pairs(cls_rel_pairs), len(class_ids))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "entities.txt").write_text("\n".join(entities_verbal) + "\n", encoding="utf-8")
    (args.output_dir / "entity_mids.txt").write_text("\n".join(entity_mids) + "\n", encoding="utf-8")
    (args.output_dir / "relations.txt").write_text("\n".join(rels_verbal) + "\n", encoding="utf-8")
    (args.output_dir / "relation_ids.txt").write_text("\n".join(rel_ids) + "\n", encoding="utf-8")
    (args.output_dir / "classes.txt").write_text("\n".join(classes_verbal) + "\n", encoding="utf-8")
    (args.output_dir / "class_ids.txt").write_text("\n".join(class_ids) + "\n", encoding="utf-8")

    rel_fwd_takes_lit = np.zeros(len(rel_ids), dtype=np.uint8)
    rel_rev_takes_lit = np.zeros(len(rel_ids), dtype=np.uint8)
    rel_fwd_takes_cls = np.zeros(len(rel_ids), dtype=np.uint8)
    rel_rev_takes_cls = np.zeros(len(rel_ids), dtype=np.uint8)
    for rel_str, is_rev in a_rel_dir_lit:
        if rel_str in rel_to_id:
            if is_rev:
                rel_rev_takes_lit[rel_to_id[rel_str]] = 1
            else:
                rel_fwd_takes_lit[rel_to_id[rel_str]] = 1
    for rel_str, is_rev in a_rel_dir_cls:
        if rel_str in rel_to_id:
            if is_rev:
                rel_rev_takes_cls[rel_to_id[rel_str]] = 1
            else:
                rel_fwd_takes_cls[rel_to_id[rel_str]] = 1

    graph_path = args.output_dir / "freebase_graph.npz"
    np.savez(
        graph_path,
        rel_fwd_ent_indptr=rel_fwd_ent_adj.indptr,
        rel_fwd_ent_indices=rel_fwd_ent_adj.indices,
        rel_rev_ent_indptr=rel_rev_ent_adj.indptr,
        rel_rev_ent_indices=rel_rev_ent_adj.indices,
        ent_fwd_rel_indptr=ent_fwd_rel_adj.indptr,
        ent_fwd_rel_indices=ent_fwd_rel_adj.indices,
        ent_rev_rel_indptr=ent_rev_rel_adj.indptr,
        ent_rev_rel_indices=ent_rev_rel_adj.indices,
        cls_rel_indptr=cls_rel_adj.indptr,
        cls_rel_indices=cls_rel_adj.indices,
        rel_fwd_takes_lit=rel_fwd_takes_lit,
        rel_rev_takes_lit=rel_rev_takes_lit,
        rel_fwd_takes_cls=rel_fwd_takes_cls,
        rel_rev_takes_cls=rel_rev_takes_cls,
    )

    graph_bytes = (
        rel_fwd_ent_adj.nbytes
        + rel_rev_ent_adj.nbytes
        + ent_fwd_rel_adj.nbytes
        + ent_rev_rel_adj.nbytes
        + cls_rel_adj.nbytes
    )

    trie_stats: dict[str, dict] = {}
    for model_id in [m.strip() for m in args.models.split(",") if m.strip()]:
        tok = AutoTokenizer.from_pretrained(model_id)
        tok.add_tokens(list(STRUCTURAL_TOKENS))
        ent_trie, ent_dups = build_csr_trie(_encode_items(entities_verbal, tok))
        rel_trie, rel_dups = build_csr_trie(_encode_items(rels_verbal, tok))
        cls_trie, cls_dups = build_csr_trie(_encode_items(classes_verbal, tok))

        slug = _model_slug(model_id)
        trie_path = args.output_dir / f"tries_{slug}.npz"
        np.savez(
            trie_path,
            ent_indptr=ent_trie.indptr,
            ent_edge_tok=ent_trie.edge_tok,
            ent_edge_dst=ent_trie.edge_dst,
            ent_term_id=ent_trie.term_id,
            rel_indptr=rel_trie.indptr,
            rel_edge_tok=rel_trie.edge_tok,
            rel_edge_dst=rel_trie.edge_dst,
            rel_term_id=rel_trie.term_id,
            cls_indptr=cls_trie.indptr,
            cls_edge_tok=cls_trie.edge_tok,
            cls_edge_dst=cls_trie.edge_dst,
            cls_term_id=cls_trie.term_id,
        )
        t_bytes = ent_trie.nbytes + rel_trie.nbytes + cls_trie.nbytes
        trie_stats[model_id] = {
            "trie_file": trie_path.name,
            "ent_nodes": ent_trie.num_nodes,
            "ent_dups": ent_dups,
            "rel_nodes": rel_trie.num_nodes,
            "rel_dups": rel_dups,
            "cls_nodes": cls_trie.num_nodes,
            "cls_dups": cls_dups,
            "total_trie_mb": round(t_bytes / (1024 * 1024), 2),
        }

    dev_audit = _audit_dev(
        processed_dir / "dev.jsonl",
        ent_to_id,
        rel_to_id,
        cls_to_id,
        fwd_set,
        rev_set,
    )

    meta = {
        "counts": {
            "entities": len(entity_mids),
            "relations": len(rel_ids),
            "classes": len(class_ids),
            "rel_fwd_ent_edges": rel_fwd_ent_adj.num_edges,
            "rel_rev_ent_edges": rel_rev_ent_adj.num_edges,
            "cls_rel_edges": cls_rel_adj.num_edges,
        },
        "ram_mb": {
            "graph_csr_mb": round(graph_bytes / (1024 * 1024), 3),
            "tries_by_model": trie_stats,
        },
        "dev_audit": dev_audit,
    }
    (args.output_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
