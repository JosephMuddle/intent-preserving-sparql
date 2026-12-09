"""Clean-room builder for DBpedia 2016-04 ABox link dictionaries and CSR token tries.

Streams the 6 core DBpedia 2016-04 N-Triples/TTL dumps in `dbpedia_endpoint/data/`,
extracts entities, predicates, classes, and deduplicated CSR link dictionaries
(`head_rel`, `tail_rel`, `rel_tail`), builds model-specific CSR token tries, and
audits the LC-QuAD 1.0 Tier-1 (ABox) and Tier-2 (Vocab) oracle reachability ceiling.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import time
import unicodedata
from array import array
from pathlib import Path

import numpy as np

from src.abox_index import ABoxIndex, build_csr_adjacency, build_csr_trie
from src.sparql_format import (
    RDF_TYPE_IRI,
    RDF_TYPE_VERBALIZED,
    STRUCTURAL_TOKENS,
    _iri_to_verbalized,
    _split_sparql_triples,
    canonicalize_sparql,
)

TTL_FILES: tuple[str, ...] = (
    "instance_types_en.ttl",
    "mappingbased_objects_en.ttl",
    "mappingbased_literals_en.ttl",
    "specific_mappingbased_properties_en.ttl",
    "infobox_properties_en.ttl",
    "infobox_properties_mapped_en.ttl",
)

DBR_PREFIX = "http://dbpedia.org/resource/"
DBO_PREFIX = "http://dbpedia.org/ontology/"
DBP_PREFIX = "http://dbpedia.org/property/"

_SINGLE_UNDERSCORE = re.compile(r"(?<!_)_(?!_)")
_EXTRA_ASCII_MAP = str.maketrans(
    {
        "Đ": "D",
        "đ": "d",
        "Ł": "L",
        "ł": "l",
        "Ø": "O",
        "ø": "o",
        "Æ": "AE",
        "æ": "ae",
        "Œ": "OE",
        "œ": "oe",
        "ß": "ss",
        "–": "-",
        "—": "-",
        "−": "-",
    }
)


def _model_slug(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_id).strip("_")


def _ascii_fold(text: str) -> str:
    folded = unicodedata.normalize("NFKD", text.translate(_EXTRA_ASCII_MAP))
    return folded.encode("ascii", "ignore").decode("ascii")


def _verbalize_entity_local(local: str) -> str:
    return f"[ {_SINGLE_UNDERSCORE.sub(' ', local)} : resource ]"


def _verbalize_pred(tag: str, local: str) -> str:
    if tag == "rdf":
        return RDF_TYPE_VERBALIZED
    return f"[ {local} : {tag} ]"


def _load_whitelist_predicates(lcquad_dir: Path) -> set[str]:
    """Load whitelisted predicate keys ('tag:local') from lcquad_data/predicates.txt."""
    path = lcquad_dir / "predicates.txt"
    if not path.exists():
        return set()
    keep: set[str] = set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        iri = raw.strip().rstrip(",").strip()
        if not iri.startswith("http"):
            continue
        if iri == RDF_TYPE_IRI:
            keep.add("rdf:type")
        elif iri.startswith(DBO_PREFIX):
            keep.add(f"ontology:{iri[len(DBO_PREFIX):]}")
        elif iri.startswith(DBP_PREFIX):
            keep.add(f"property:{iri[len(DBP_PREFIX):]}")
    return keep


def _flush_packed_chunk(buf: array, chunks: list[np.ndarray]) -> None:
    if len(buf):
        arr = np.frombuffer(buf, dtype=np.uint64)
        chunks.append(np.unique(arr))
        del arr
        del buf[:]


def _merge_chunks(chunks: list[np.ndarray]) -> np.ndarray:
    if not chunks:
        return np.empty(0, dtype=np.uint64)
    if len(chunks) == 1:
        return chunks[0]
    merged = np.concatenate(chunks)
    chunks.clear()
    return np.unique(merged)


def _extract_graph(
    ttl_dir: Path,
    output_dir: Path,
    lcquad_dir: Path,
    min_dbp_freq: int,
    chunk_size: int,
) -> dict:
    """Stream the 6 DBpedia TTL dumps and write entities, preds, classes, and CSR graph."""
    t0 = time.perf_counter()
    whitelist_keys = _load_whitelist_predicates(lcquad_dir)

    raw_ent_to_id: dict[str, int] = {}
    raw_cls_to_id: dict[str, int] = {}
    pred_key_to_id: dict[str, int] = {}
    pred_counts = array("Q")

    hr_buf = array("Q")
    rt_buf = array("Q")
    tr_buf = array("Q")
    hr_chunks: list[np.ndarray] = []
    rt_chunks: list[np.ndarray] = []
    tr_chunks: list[np.ndarray] = []

    def get_ent(local: str) -> int:
        eid = raw_ent_to_id.get(local)
        if eid is None:
            eid = len(raw_ent_to_id)
            raw_ent_to_id[local] = eid
        return eid

    def get_pred(key: str) -> int:
        pid = pred_key_to_id.get(key)
        if pid is None:
            pid = len(pred_key_to_id)
            pred_key_to_id[key] = pid
            pred_counts.append(0)
        return pid

    def get_cls(local: str) -> int:
        cid = raw_cls_to_id.get(local)
        if cid is None:
            cid = len(raw_cls_to_id)
            raw_cls_to_id[local] = cid
        return cid

    total_lines = 0
    kept_triples = 0
    dbr_len = len(DBR_PREFIX)
    dbo_len = len(DBO_PREFIX)
    dbp_len = len(DBP_PREFIX)

    for fname in TTL_FILES:
        fpath = ttl_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing DBpedia dump: {fpath}")
        f_t0 = time.perf_counter()
        f_kept = 0
        with fpath.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                total_lines += 1
                if not line.startswith("<http://dbpedia.org/resource/"):
                    continue
                s_end = line.find("> <", 29)
                if s_end < 0:
                    continue
                s_local = line[29:s_end]
                if not s_local or " " in s_local:
                    continue

                p_start = s_end + 3
                p_end = line.find("> ", p_start)
                if p_end < 0:
                    continue
                p_iri = line[p_start:p_end]

                if p_iri.startswith(DBO_PREFIX):
                    p_key = "ontology:" + p_iri[dbo_len:]
                    is_rdf_type = False
                elif p_iri.startswith(DBP_PREFIX):
                    p_key = "property:" + p_iri[dbp_len:]
                    is_rdf_type = False
                elif p_iri == RDF_TYPE_IRI:
                    p_key = "rdf:type"
                    is_rdf_type = True
                else:
                    continue

                o_start = p_end + 2
                if o_start >= len(line):
                    continue

                if is_rdf_type:
                    if not line.startswith("<http://dbpedia.org/ontology/", o_start):
                        continue
                    o_end = line.find(">", o_start + 29)
                    if o_end < 0:
                        continue
                    c_local = line[o_start + 29 : o_end]
                    if not c_local or " " in c_local:
                        continue
                    get_cls(c_local)
                    s_id = get_ent(s_local)
                    p_id = get_pred(p_key)
                    pred_counts[p_id] += 1
                    hr_buf.append((s_id << 32) | p_id)
                    f_kept += 1
                else:
                    s_id = get_ent(s_local)
                    p_id = get_pred(p_key)
                    pred_counts[p_id] += 1
                    hr_buf.append((s_id << 32) | p_id)
                    if line.startswith("<http://dbpedia.org/resource/", o_start):
                        o_end = line.find(">", o_start + 29)
                        if o_end > o_start + 29:
                            o_local = line[o_start + 29 : o_end]
                            if " " not in o_local:
                                o_id = get_ent(o_local)
                                rt_buf.append((p_id << 32) | o_id)
                                tr_buf.append((o_id << 32) | p_id)
                    f_kept += 1

                if len(hr_buf) >= chunk_size:
                    _flush_packed_chunk(hr_buf, hr_chunks)
                if len(rt_buf) >= chunk_size:
                    _flush_packed_chunk(rt_buf, rt_chunks)
                if len(tr_buf) >= chunk_size:
                    _flush_packed_chunk(tr_buf, tr_chunks)

        kept_triples += f_kept
        print(
            f"  scanned {fname:38s}: kept {f_kept:10,d} triples in {time.perf_counter() - f_t0:5.1f}s "
            f"(entities={len(raw_ent_to_id):,d}, preds={len(pred_key_to_id):,d})",
            flush=True,
        )

    _flush_packed_chunk(hr_buf, hr_chunks)
    _flush_packed_chunk(rt_buf, rt_chunks)
    _flush_packed_chunk(tr_buf, tr_chunks)

    print("Deduplicating packed edge arrays...", flush=True)
    hr_all = _merge_chunks(hr_chunks)
    rt_all = _merge_chunks(rt_chunks)
    tr_all = _merge_chunks(tr_chunks)

    # Filter rare raw dbp: predicates (keeping all dbo:, rdf:type, and LC-QuAD whitelisted preds).
    keep_mask = np.zeros(len(pred_key_to_id), dtype=bool)
    kept_pred_items: list[tuple[str, int]] = []
    for key, old_pid in pred_key_to_id.items():
        is_dbp = key.startswith("property:")
        if (not is_dbp) or (pred_counts[old_pid] >= min_dbp_freq) or (key in whitelist_keys):
            keep_mask[old_pid] = True
            kept_pred_items.append((key, old_pid))

    # Sort kept predicates alphabetically and build old_pid -> new_pid lookup.
    kept_pred_items.sort(key=lambda kv: _verbalize_pred(*kv[0].split(":", 1)))
    pid_remap = np.full(len(pred_key_to_id), -1, dtype=np.int32)
    predicates: list[str] = []
    for new_pid, (key, old_pid) in enumerate(kept_pred_items):
        pid_remap[old_pid] = new_pid
        tag, local = key.split(":", 1)
        predicates.append(_verbalize_pred(tag, local))

    dropped_preds = len(pred_key_to_id) - len(predicates)
    print(
        f"Predicates kept: {len(predicates):,d} (dropped {dropped_preds:,d} rare dbp: predicates with freq < {min_dbp_freq}).",
        flush=True,
    )

    # Remap predicate IDs across hr_all, rt_all, tr_all.
    if hr_all.size:
        hr_p = pid_remap[(hr_all & np.uint64(0xFFFFFFFF)).astype(np.int64)]
        valid = hr_p >= 0
        hr_all = (hr_all[valid] & np.uint64(0xFFFFFFFF00000000)) | hr_p[valid].astype(np.uint64)
        hr_all.sort()
    if rt_all.size:
        rt_p = pid_remap[(rt_all >> 32).astype(np.int64)]
        valid = rt_p >= 0
        rt_all = (rt_p[valid].astype(np.uint64) << 32) | (rt_all[valid] & np.uint64(0xFFFFFFFF))
        rt_all.sort()
    if tr_all.size:
        tr_p = pid_remap[(tr_all & np.uint64(0xFFFFFFFF)).astype(np.int64)]
        valid = tr_p >= 0
        tr_all = (tr_all[valid] & np.uint64(0xFFFFFFFF00000000)) | tr_p[valid].astype(np.uint64)
        tr_all.sort()

    num_entities = len(raw_ent_to_id)
    entities = [""] * num_entities
    ascii_aliases: dict[str, list[str]] = {}
    for raw_local, eid in raw_ent_to_id.items():
        v = _verbalize_entity_local(raw_local)
        entities[eid] = v
        if not v.isascii():
            folded = _ascii_fold(v)
            if folded != v:
                ascii_aliases.setdefault(folded, []).append(v)
    del raw_ent_to_id
    gc.collect()

    classes = sorted(_verbalize_pred("ontology", c) for c in raw_cls_to_id)
    del raw_cls_to_id

    head_rel = build_csr_adjacency(hr_all, num_entities)
    del hr_all
    tail_rel = build_csr_adjacency(tr_all, num_entities)
    del tr_all
    rel_tail = build_csr_adjacency(rt_all, len(predicates))
    del rt_all
    gc.collect()

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "entities.txt").write_text("\n".join(entities) + "\n", encoding="utf-8")
    (output_dir / "predicates.txt").write_text("\n".join(predicates) + "\n", encoding="utf-8")
    (output_dir / "classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")
    (output_dir / "ascii_aliases.json").write_text(
        json.dumps(ascii_aliases, ensure_ascii=False), encoding="utf-8"
    )
    np.savez(
        output_dir / "abox_graph.npz",
        head_rel_indptr=head_rel.indptr,
        head_rel_indices=head_rel.indices,
        tail_rel_indptr=tail_rel.indptr,
        tail_rel_indices=tail_rel.indices,
        rel_tail_indptr=rel_tail.indptr,
        rel_tail_indices=rel_tail.indices,
    )

    stats = {
        "total_lines_scanned": total_lines,
        "kept_triples": kept_triples,
        "num_entities": num_entities,
        "num_predicates": len(predicates),
        "num_classes": len(classes),
        "num_ascii_alias_keys": len(ascii_aliases),
        "head_rel_edges": head_rel.num_edges,
        "tail_rel_edges": tail_rel.num_edges,
        "rel_tail_edges": rel_tail.num_edges,
        "graph_build_seconds": round(time.perf_counter() - t0, 1),
    }
    print(f"Saved ABox graph in {stats['graph_build_seconds']}s: {json.dumps(stats)}")
    return stats


def _tokenize_to_seqs(
    items: list[str],
    tokenizer,
    unk_id: int | None,
    batch_size: int = 50000,
    label: str = "items",
) -> tuple[list[tuple[bytes, int]], int]:
    """Batch-tokenize strings into (big_endian_uint16_bytes, item_id) pairs."""
    seqs: list[tuple[bytes, int]] = []
    unk_count = 0
    t0 = time.perf_counter()
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        enc = tokenizer(batch, add_special_tokens=False)["input_ids"]
        for offset, ids in enumerate(enc):
            if unk_id is not None and unk_id in ids:
                unk_count += 1
            seqs.append((np.asarray(ids, dtype=">u2").tobytes(), start + offset))
        if (start + len(batch)) % 500000 == 0 or (start + len(batch)) == len(items):
            print(
                f"  tokenized {start + len(batch):,d}/{len(items):,d} {label} "
                f"({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )
    return seqs, unk_count


def _build_tries(output_dir: Path, model_id: str) -> dict:
    """Build CSR tries for entities, predicates, and classes under `model_id`."""
    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    tokenizer.add_tokens(STRUCTURAL_TOKENS)
    assert len(tokenizer) < 65536, f"Vocab {len(tokenizer)} exceeds uint16 trie capacity"
    unk_id = tokenizer.unk_token_id

    # Verify boundary invariance on a sample query.
    sample_ent = "[ Craig Van Tilbury : resource ]"
    sample_q = f"SELECT DISTINCT var_uri WHERE brack_open {sample_ent} [ university : ontology ] var_uri brack_close"
    ent_ids = tokenizer(sample_ent, add_special_tokens=False).input_ids
    q_ids = tokenizer(sample_q, add_special_tokens=False).input_ids
    if not any(q_ids[i : i + len(ent_ids)] == ent_ids for i in range(len(q_ids) - len(ent_ids) + 1)):
        raise RuntimeError(f"Tokenizer boundary mismatch for {model_id}: standalone {ent_ids} not in {q_ids}")

    entities = (output_dir / "entities.txt").read_text(encoding="utf-8").splitlines()
    predicates = (output_dir / "predicates.txt").read_text(encoding="utf-8").splitlines()
    classes = (output_dir / "classes.txt").read_text(encoding="utf-8").splitlines()

    ent_seqs, ent_unks = _tokenize_to_seqs(entities, tokenizer, unk_id, label="entities")
    print("Building entity CSRTrie...", flush=True)
    ent_trie, ent_dups = build_csr_trie(ent_seqs)
    del ent_seqs
    gc.collect()

    rel_seqs, rel_unks = _tokenize_to_seqs(predicates, tokenizer, unk_id, label="predicates")
    rel_trie, rel_dups = build_csr_trie(rel_seqs)
    pred_tok_lists = tokenizer(predicates, add_special_tokens=False)["input_ids"]
    pred_tok_indptr = np.zeros(len(predicates) + 1, dtype=np.uint32)
    lengths = [len(x) for x in pred_tok_lists]
    np.cumsum(lengths, out=pred_tok_indptr[1:])
    pred_tok_ids = np.array([tok for seq in pred_tok_lists for tok in seq], dtype=np.uint16)

    cls_seqs, cls_unks = _tokenize_to_seqs(classes, tokenizer, unk_id, label="classes")
    cls_trie, cls_dups = build_csr_trie(cls_seqs)

    slug = _model_slug(model_id)
    tries_path = output_dir / f"tries_{slug}.npz"
    np.savez(
        tries_path,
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
        pred_tok_indptr=pred_tok_indptr,
        pred_tok_ids=pred_tok_ids,
    )

    stats = {
        "model": model_id,
        "model_slug": slug,
        "vocab_size": len(tokenizer),
        "entity_trie_nodes": ent_trie.num_nodes,
        "entity_trie_edges": ent_trie.num_edges,
        "entity_trie_mb": round(ent_trie.nbytes / (1024 * 1024), 1),
        "entity_unk_items": ent_unks,
        "entity_trie_collisions": ent_dups,
        "relation_trie_nodes": rel_trie.num_nodes,
        "relation_trie_edges": rel_trie.num_edges,
        "relation_unk_items": rel_unks,
        "relation_trie_collisions": rel_dups,
        "class_trie_nodes": cls_trie.num_nodes,
        "class_trie_edges": cls_trie.num_edges,
        "class_unk_items": cls_unks,
        "class_trie_collisions": cls_dups,
        "tries_file_mb": round(tries_path.stat().st_size / (1024 * 1024), 1),
        "trie_build_seconds": round(time.perf_counter() - t0, 1),
    }
    print(f"Saved tries_{slug}.npz in {stats['trie_build_seconds']}s: {json.dumps(stats)}")
    return stats


def _load_split_records(lcquad_dir: Path, processed_dir: Path, split: str) -> list[dict]:
    proc_path = processed_dir / f"{split}.jsonl"
    if proc_path.exists():
        with proc_path.open("r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    raw_name = "train-data.json" if split == "train" else "test-data.json"
    raw = json.loads((lcquad_dir / raw_name).read_text(encoding="utf-8"))
    return [{"id": str(r["_id"]), "sparql": canonicalize_sparql(r["sparql_query"])} for r in raw]


def _audit_oracle(
    output_dir: Path,
    lcquad_dir: Path,
    processed_dir: Path,
    model_id: str,
) -> dict:
    """Measure Tier-2 (Vocab) and Tier-1 (ABox) oracle reachability on LC-QuAD 1.0."""
    from transformers import AutoTokenizer

    slug = _model_slug(model_id)
    t_load = time.perf_counter()
    abox = ABoxIndex.load(output_dir, slug)
    load_sec = round(time.perf_counter() - t_load, 2)

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    tokenizer.add_tokens(STRUCTURAL_TOKENS)

    splits_to_audit = ["train", "dev", "test"] if (processed_dir / "dev.jsonl").exists() else ["train", "test"]
    report: dict = {"model": model_id, "abox_load_seconds": load_sec, "splits": {}}

    for split in splits_to_audit:
        rows = _load_split_records(lcquad_dir, processed_dir, split)
        vocab_ok = 0
        trie_ok = 0
        abox_ok = 0
        miss_reasons: dict[str, int] = {
            "missing_entity": 0,
            "missing_predicate": 0,
            "missing_class": 0,
            "trie_unk_collision": 0,
            "missing_head_rel": 0,
            "missing_tail_rel": 0,
        }
        sample_misses: list[dict] = []

        for row in rows:
            q = canonicalize_sparql(row["sparql"])
            body = q[q.index("{") + 1 : -1].strip()
            triples = _split_sparql_triples(body)

            q_vocab = True
            q_trie = True
            q_abox = True
            reasons: list[str] = []

            for triple in triples:
                s, p, o = triple.split()
                v_p = _iri_to_verbalized(p[1:-1])
                pid = abox.pred_to_id.get(v_p)
                if pid is None:
                    q_vocab = q_trie = q_abox = False
                    reasons.append(f"missing_predicate:{v_p}")
                    miss_reasons["missing_predicate"] += 1
                    continue

                if v_p == RDF_TYPE_VERBALIZED:
                    v_c = _iri_to_verbalized(o[1:-1])
                    cid = abox.class_to_id.get(v_c)
                    if cid is None:
                        q_vocab = q_trie = q_abox = False
                        reasons.append(f"missing_class:{v_c}")
                        miss_reasons["missing_class"] += 1
                    elif abox.class_trie.lookup(tokenizer(v_c, add_special_tokens=False).input_ids) != cid:
                        q_trie = False
                        reasons.append(f"class_trie_collision:{v_c}")
                        miss_reasons["trie_unk_collision"] += 1

                    if not s.startswith("?"):
                        v_s = _iri_to_verbalized(s[1:-1])
                        sid = abox.entity_to_id.get(v_s)
                        if sid is None:
                            q_vocab = q_trie = q_abox = False
                            reasons.append(f"missing_entity:{v_s}")
                            miss_reasons["missing_entity"] += 1
                        else:
                            if abox.entity_trie.lookup(tokenizer(v_s, add_special_tokens=False).input_ids) != sid:
                                q_trie = False
                                reasons.append(f"ent_trie_collision:{v_s}")
                                miss_reasons["trie_unk_collision"] += 1
                            if not abox.has_outgoing(sid, pid):
                                q_abox = False
                                reasons.append(f"missing_head_rel:{v_s}->{v_p}")
                                miss_reasons["missing_head_rel"] += 1
                    continue

                # Regular triple (subject, predicate, object)
                for pos_name, term in (("subj", s), ("obj", o)):
                    if term.startswith("?"):
                        continue
                    v_e = _iri_to_verbalized(term[1:-1])
                    eid = abox.entity_to_id.get(v_e)
                    if eid is None:
                        q_vocab = q_trie = q_abox = False
                        reasons.append(f"missing_entity:{v_e}")
                        miss_reasons["missing_entity"] += 1
                        continue
                    if abox.entity_trie.lookup(tokenizer(v_e, add_special_tokens=False).input_ids) != eid:
                        q_trie = False
                        reasons.append(f"ent_trie_collision:{v_e}")
                        miss_reasons["trie_unk_collision"] += 1
                    if pos_name == "subj" and not abox.has_outgoing(eid, pid):
                        q_abox = False
                        reasons.append(f"missing_head_rel:{v_e}->{v_p}")
                        miss_reasons["missing_head_rel"] += 1
                    if pos_name == "obj" and not abox.has_tail(pid, eid):
                        q_abox = False
                        reasons.append(f"missing_tail_rel:{v_p}->{v_e}")
                        miss_reasons["missing_tail_rel"] += 1

            vocab_ok += int(q_vocab)
            trie_ok += int(q_vocab and q_trie)
            abox_ok += int(q_vocab and q_abox)
            if not (q_vocab and q_abox) and len(sample_misses) < 10:
                sample_misses.append({"id": row["id"], "sparql": q, "reasons": reasons})

        n = len(rows)
        report["splits"][split] = {
            "total": n,
            "tier2_vocab_reachable": vocab_ok,
            "tier2_vocab_pct": round(100.0 * vocab_ok / max(n, 1), 2),
            "tier2_trie_exact": trie_ok,
            "tier2_trie_pct": round(100.0 * trie_ok / max(n, 1), 2),
            "tier1_abox_reachable": abox_ok,
            "tier1_abox_pct": round(100.0 * abox_ok / max(n, 1), 2),
            "failure_counts": miss_reasons,
            "sample_misses": sample_misses,
        }
        print(
            f"  Oracle [{split:5s}] (n={n:4d}): Tier-2 Vocab={vocab_ok}/{n} ({report['splits'][split]['tier2_vocab_pct']:.2f}%), "
            f"Trie={trie_ok}/{n} ({report['splits'][split]['tier2_trie_pct']:.2f}%), "
            f"Tier-1 ABox={abox_ok}/{n} ({report['splits'][split]['tier1_abox_pct']:.2f}%)"
        )

    (output_dir / "oracle_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ttl-dir", type=Path, default=Path("dbpedia_endpoint/data"))
    ap.add_argument("--output-dir", type=Path, default=Path("abox_index"))
    ap.add_argument("--lcquad-dir", type=Path, default=Path("lcquad_data"))
    ap.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--model", type=str, default="t5-small")
    ap.add_argument("--min-dbp-freq", type=int, default=10)
    ap.add_argument("--chunk-size", type=int, default=5_000_000)
    ap.add_argument("--skip-graph", action="store_true", help="Reuse existing abox_graph.npz and vocab lists.")
    ap.add_argument("--skip-tries", action="store_true", help="Build ABox graph only without token tries.")
    ap.add_argument("--skip-oracle", action="store_true", help="Skip LC-QuAD oracle reachability audit.")
    args = ap.parse_args()

    summary: dict = {}
    if not args.skip_graph:
        summary["graph"] = _extract_graph(
            args.ttl_dir, args.output_dir, args.lcquad_dir, args.min_dbp_freq, args.chunk_size
        )

    if not args.skip_tries:
        summary["tries"] = _build_tries(args.output_dir, args.model)

    if not args.skip_oracle and not args.skip_tries:
        summary["oracle"] = _audit_oracle(
            args.output_dir, args.lcquad_dir, args.processed_dir, args.model
        )

    (args.output_dir / "build_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
