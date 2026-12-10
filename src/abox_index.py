"""Clean-room CSR token tries and ABox link dictionaries.

All tries and adjacency graphs are stored as flat NumPy arrays (zero Python
pointer/dict overhead at runtime) so the full DBpedia 2016-04 ABox and T5
token tries load in ~1-2 seconds and consume minimal RAM.
"""

from __future__ import annotations

import json
from array import array
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class CSRTrie:
    """Compact Compressed-Sparse-Row token trie backed by 4 flat NumPy arrays."""

    indptr: np.ndarray    # uint32[num_nodes + 1]
    edge_tok: np.ndarray  # uint16[num_edges], sorted per node
    edge_dst: np.ndarray  # uint32[num_edges]
    term_id: np.ndarray   # int32[num_nodes], -1 if non-terminal

    @property
    def num_nodes(self) -> int:
        return int(self.term_id.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.edge_tok.shape[0])

    @property
    def nbytes(self) -> int:
        return (
            self.indptr.nbytes
            + self.edge_tok.nbytes
            + self.edge_dst.nbytes
            + self.term_id.nbytes
        )

    def legal_tokens(self, node: int) -> np.ndarray:
        """Return sorted uint16 array of valid next token IDs from `node`."""
        s = int(self.indptr[node])
        e = int(self.indptr[node + 1])
        return self.edge_tok[s:e]

    def step(self, node: int, token_id: int) -> int:
        """Advance from `node` on `token_id`; returns child node ID or -1."""
        s = int(self.indptr[node])
        e = int(self.indptr[node + 1])
        if s == e:
            return -1
        slice_tok = self.edge_tok[s:e]
        pos = int(np.searchsorted(slice_tok, token_id))
        if pos < (e - s) and int(slice_tok[pos]) == token_id:
            return int(self.edge_dst[s + pos])
        return -1

    def is_terminal(self, node: int) -> bool:
        """Return True when `node` completes a valid vocabulary item."""
        return int(self.term_id[node]) >= 0

    def terminal_id(self, node: int) -> int:
        """Return item ID at terminal `node`, or -1 if non-terminal."""
        return int(self.term_id[node])

    def lookup(self, token_ids: list[int] | np.ndarray) -> int:
        """Walk `token_ids` from root (0) and return terminal item ID or -1."""
        node = 0
        for tok in token_ids:
            node = self.step(node, int(tok))
            if node < 0:
                return -1
        return int(self.term_id[node])


def build_csr_trie(token_seqs: list[tuple[bytes, int]]) -> tuple[CSRTrie, int]:
    """Build a CSRTrie in a single sorted stack pass using compact C arrays.

    `token_seqs` is a list of `(big_endian_uint16_bytes, item_id)` tuples.
    Big-endian byte sorting preserves exact lexicographical token-ID order in C.
    Because `token_seqs` is sorted, outgoing edges of every node are appended in
    strictly increasing token-ID order, so a stable sort (`mergesort`) by
    `edge_src` packs the CSR arrays directly with ~10 bytes/edge transient RAM.
    Returns `(trie, duplicate_count)`.
    """
    if not token_seqs:
        trie = CSRTrie(
            indptr=np.array([0, 0], dtype=np.uint32),
            edge_tok=np.empty(0, dtype=np.uint16),
            edge_dst=np.empty(0, dtype=np.uint32),
            term_id=np.array([-1], dtype=np.int32),
        )
        return trie, 0

    token_seqs.sort(key=lambda x: x[0])

    edge_src = array("I")
    edge_tok = array("H")
    edge_dst = array("I")
    term_ids = array("i", [-1])

    active_nodes: list[int] = [0]
    prev_toks: list[int] = []
    duplicates = 0

    for seq_bytes, item_id in token_seqs:
        toks = np.frombuffer(seq_bytes, dtype=">u2").tolist()
        if toks == prev_toks:
            duplicates += 1
            continue

        lcp = 0
        limit = min(len(prev_toks), len(toks))
        while lcp < limit and prev_toks[lcp] == toks[lcp]:
            lcp += 1

        del active_nodes[lcp + 1 :]
        curr = active_nodes[-1]

        for tok in toks[lcp:]:
            new_node = len(term_ids)
            edge_src.append(curr)
            edge_tok.append(tok)
            edge_dst.append(new_node)
            term_ids.append(-1)
            active_nodes.append(new_node)
            curr = new_node

        term_ids[curr] = item_id
        prev_toks = toks

    num_nodes = len(term_ids)
    src_np = np.frombuffer(edge_src, dtype=np.uint32)
    tok_np = np.frombuffer(edge_tok, dtype=np.uint16)
    dst_np = np.frombuffer(edge_dst, dtype=np.uint32)

    # Group by source node while preserving already-sorted token order per node.
    order = np.argsort(src_np, kind="mergesort")
    src_sorted = src_np[order]
    tok_sorted = np.ascontiguousarray(tok_np[order])
    dst_sorted = np.ascontiguousarray(dst_np[order])
    term_np = np.array(term_ids, dtype=np.int32)

    counts = np.bincount(src_sorted, minlength=num_nodes)
    indptr = np.empty(num_nodes + 1, dtype=np.uint32)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])

    return (
        CSRTrie(
            indptr=indptr,
            edge_tok=tok_sorted,
            edge_dst=dst_sorted,
            term_id=term_np,
        ),
        duplicates,
    )


@dataclass(frozen=True)
class CSRAdjacency:
    """Sorted CSR adjacency list for ABox link dictionaries."""

    indptr: np.ndarray   # uint64[num_sources + 1]
    indices: np.ndarray  # uint32[num_edges], sorted per source

    @property
    def num_sources(self) -> int:
        return int(self.indptr.shape[0]) - 1

    @property
    def num_edges(self) -> int:
        return int(self.indices.shape[0])

    @property
    def nbytes(self) -> int:
        return self.indptr.nbytes + self.indices.nbytes

    def neighbors(self, src_id: int) -> np.ndarray:
        """Return sorted uint32 array of neighbor IDs for `src_id`."""
        s = int(self.indptr[src_id])
        e = int(self.indptr[src_id + 1])
        return self.indices[s:e]

    def contains(self, src_id: int, dst_id: int) -> bool:
        """Return True iff edge `(src_id, dst_id)` exists in the ABox."""
        s = int(self.indptr[src_id])
        e = int(self.indptr[src_id + 1])
        if s == e:
            return False
        nbrs = self.indices[s:e]
        pos = int(np.searchsorted(nbrs, dst_id))
        return pos < (e - s) and int(nbrs[pos]) == dst_id


def build_csr_adjacency(packed_edges: np.ndarray, num_sources: int) -> CSRAdjacency:
    """Build sorted CSRAdjacency from deduplicated uint64 `(src << 32) | dst` keys."""
    if packed_edges.size == 0:
        return CSRAdjacency(
            indptr=np.zeros(num_sources + 1, dtype=np.uint64),
            indices=np.empty(0, dtype=np.uint32),
        )
    srcs = (packed_edges >> 32).astype(np.uint32, copy=False)
    dsts = (packed_edges & np.uint64(0xFFFFFFFF)).astype(np.uint32, copy=False)
    counts = np.bincount(srcs, minlength=num_sources)
    indptr = np.empty(num_sources + 1, dtype=np.uint64)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    return CSRAdjacency(indptr=indptr, indices=dsts)


class ABoxIndex:
    """Loaded clean-room ABox link dictionaries and model-specific CSR tries."""

    def __init__(
        self,
        entities: list[str],
        predicates: list[str],
        classes: list[str],
        head_rel: CSRAdjacency,
        tail_rel: CSRAdjacency,
        rel_tail: CSRAdjacency,
        entity_trie: CSRTrie,
        relation_trie: CSRTrie,
        class_trie: CSRTrie,
        pred_tok_indptr: np.ndarray,
        pred_tok_ids: np.ndarray,
        ascii_aliases: dict[str, list[str]],
    ) -> None:
        self.entities = entities
        self.predicates = predicates
        self.classes = classes
        self.entity_to_id = {e: i for i, e in enumerate(entities)}
        self.pred_to_id = {p: i for i, p in enumerate(predicates)}
        self.class_to_id = {c: i for i, c in enumerate(classes)}
        self.head_rel = head_rel
        self.tail_rel = tail_rel
        self.rel_tail = rel_tail
        self.entity_trie = entity_trie
        self.relation_trie = relation_trie
        self.class_trie = class_trie
        self.pred_tok_indptr = pred_tok_indptr
        self.pred_tok_ids = pred_tok_ids
        self.ascii_aliases = ascii_aliases

    @classmethod
    def load(cls, index_dir: Path, model_slug: str) -> "ABoxIndex":
        """Load vocabulary lists, ABox CSR link dictionaries, and CSR tries."""
        entities = (index_dir / "entities.txt").read_text(encoding="utf-8").splitlines()
        predicates = (index_dir / "predicates.txt").read_text(encoding="utf-8").splitlines()
        classes = (index_dir / "classes.txt").read_text(encoding="utf-8").splitlines()
        aliases_path = index_dir / "ascii_aliases.json"
        ascii_aliases = (
            json.loads(aliases_path.read_text(encoding="utf-8"))
            if aliases_path.exists()
            else {}
        )

        g = np.load(index_dir / "abox_graph.npz", allow_pickle=False)
        head_rel = CSRAdjacency(g["head_rel_indptr"], g["head_rel_indices"])
        tail_rel = CSRAdjacency(g["tail_rel_indptr"], g["tail_rel_indices"])
        rel_tail = CSRAdjacency(g["rel_tail_indptr"], g["rel_tail_indices"])

        t = np.load(index_dir / f"tries_{model_slug}.npz", allow_pickle=False)
        entity_trie = CSRTrie(t["ent_indptr"], t["ent_edge_tok"], t["ent_edge_dst"], t["ent_term_id"])
        relation_trie = CSRTrie(t["rel_indptr"], t["rel_edge_tok"], t["rel_edge_dst"], t["rel_term_id"])
        class_trie = CSRTrie(t["cls_indptr"], t["cls_edge_tok"], t["cls_edge_dst"], t["cls_term_id"])

        return cls(
            entities=entities,
            predicates=predicates,
            classes=classes,
            head_rel=head_rel,
            tail_rel=tail_rel,
            rel_tail=rel_tail,
            entity_trie=entity_trie,
            relation_trie=relation_trie,
            class_trie=class_trie,
            pred_tok_indptr=t["pred_tok_indptr"],
            pred_tok_ids=t["pred_tok_ids"],
            ascii_aliases=ascii_aliases,
        )

    def outgoing_preds(self, entity_id: int) -> np.ndarray:
        return self.head_rel.neighbors(entity_id)

    def incoming_preds(self, entity_id: int) -> np.ndarray:
        return self.tail_rel.neighbors(entity_id)

    def valid_tails(self, pred_id: int) -> np.ndarray:
        return self.rel_tail.neighbors(pred_id)

    def has_outgoing(self, entity_id: int, pred_id: int) -> bool:
        return self.head_rel.contains(entity_id, pred_id)

    def has_incoming(self, entity_id: int, pred_id: int) -> bool:
        return self.tail_rel.contains(entity_id, pred_id)

    def has_tail(self, pred_id: int, entity_id: int) -> bool:
        return self.rel_tail.contains(pred_id, entity_id)

    def pred_tokens(self, pred_id: int) -> np.ndarray:
        s = int(self.pred_tok_indptr[pred_id])
        e = int(self.pred_tok_indptr[pred_id + 1])
        return self.pred_tok_ids[s:e]


def compute_dead_nodes(trie: CSRTrie, token_seqs: list[list[int]]) -> frozenset[int]:
    """Return non-root trie node IDs whose entire subtrees are masked."""
    if not token_seqs:
        return frozenset()
    paths: list[list[int]] = []
    masked_nodes: set[int] = set()
    for seq in token_seqs:
        node = 0
        path = [0]
        ok = True
        for tok in seq:
            node = trie.step(node, int(tok))
            if node < 0:
                ok = False
                break
            path.append(node)
        if ok and len(path) > 1 and trie.is_terminal(path[-1]):
            masked_nodes.add(path[-1])
            paths.append(path)

    if not paths:
        return frozenset()

    dead: set[int] = set()
    max_depth = max(len(p) - 1 for p in paths)
    by_depth: dict[int, set[int]] = {}
    for p in paths:
        for d in range(1, len(p)):
            by_depth.setdefault(d, set()).add(p[d])

    for d in range(max_depth, 0, -1):
        for n in by_depth.get(d, ()):
            if trie.is_terminal(n) and n not in masked_nodes:
                continue
            s = int(trie.indptr[n])
            e = int(trie.indptr[n + 1])
            if all(int(trie.edge_dst[idx]) in dead for idx in range(s, e)):
                dead.add(n)
    return frozenset(dead)


@dataclass(frozen=True)
class RuntimeMask:
    """Zero-copy per-query mask holding out edges, entities, or predicates at decode time."""

    masked_head_rel: frozenset[tuple[int, int]] = frozenset()
    masked_rel_tail: frozenset[tuple[int, int]] = frozenset()
    masked_pred_ids: frozenset[int] = frozenset()
    masked_entity_ids: frozenset[int] = frozenset()
    dead_entity_nodes: frozenset[int] = frozenset()
    dead_relation_nodes: frozenset[int] = frozenset()
    affected_heads: frozenset[int] = frozenset()
    affected_tail_preds: frozenset[int] = frozenset()

    @classmethod
    def from_record(cls, record: dict, abox: ABoxIndex, tokenizer) -> "RuntimeMask | None":
        """Build a RuntimeMask from optional holdout fields on an input record."""
        ent_strs = [e for e in record.get("masked_entities", ()) if e in abox.entity_to_id]
        pred_strs = [p for p in record.get("masked_predicates", ()) if p in abox.pred_to_id]
        hr_pairs = [
            (abox.entity_to_id[s], abox.pred_to_id[p])
            for s, p in record.get("masked_head_rel", ())
            if s in abox.entity_to_id and p in abox.pred_to_id
        ]
        rt_pairs = [
            (abox.pred_to_id[p], abox.entity_to_id[o])
            for p, o in record.get("masked_rel_tail", ())
            if p in abox.pred_to_id and o in abox.entity_to_id
        ]
        if not (ent_strs or pred_strs or hr_pairs or rt_pairs):
            return None

        masked_entity_ids = frozenset(abox.entity_to_id[e] for e in ent_strs)
        masked_pred_ids = frozenset(abox.pred_to_id[p] for p in pred_strs)
        dead_ent = (
            compute_dead_nodes(abox.entity_trie, tokenizer(ent_strs, add_special_tokens=False)["input_ids"])
            if ent_strs
            else frozenset()
        )
        dead_rel = (
            compute_dead_nodes(
                abox.relation_trie,
                [abox.pred_tokens(pid).tolist() for pid in masked_pred_ids],
            )
            if masked_pred_ids
            else frozenset()
        )
        masked_hr = frozenset(hr_pairs)
        masked_rt = frozenset(rt_pairs)
        return cls(
            masked_head_rel=masked_hr,
            masked_rel_tail=masked_rt,
            masked_pred_ids=masked_pred_ids,
            masked_entity_ids=masked_entity_ids,
            dead_entity_nodes=dead_ent,
            dead_relation_nodes=dead_rel,
            affected_heads=frozenset(h for h, _ in masked_hr),
            affected_tail_preds=frozenset(p for p, _ in masked_rt),
        )
