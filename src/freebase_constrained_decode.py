"""Compact Freebase ABox & Schema constrained beam decoder with Forward Masking Tax logging.

Modes:
  - abox:          Full Freebase constraints (`entity_trie`, `relation_trie`, `class_trie`,
                   `(rel, dir) -> entity` ABox links, plus `FreebaseRuntimeMask` holdouts)
  - vocab:         Vocabulary + schema constraints (valid tries + balanced S-expression grammar,
                   without pruning `(rel, dir) -> entity` ABox links)
  - unconstrained: Standard unconstrained beam search

Logs unrenormalized Forward Masking Tax (`M_t = 1 - sum_{v in V_legal} P_raw(v)`)
at every constrained decoding step before masking forbidden tokens to `-inf`.
"""

from __future__ import annotations

import argparse
import functools
import inspect
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

from src.abox_index import CSRAdjacency, CSRTrie, build_csr_trie, compute_dead_nodes
from src.build_freebase_index import extract_sexpr_elements
from src.freebase_format import canonicalize_sexpr, verbalized_to_sexpr
from src.sparql_format import STRUCTURAL_TOKENS, normalize_verbalized

_TOP_OPS = ("AND", "JOIN", "COUNT", "ARGMAX", "ARGMIN", "ge", "le", "lt", "gt")
_REL_EXPR_OPS = ("R", "JOIN")
_OP_ARITY = {
    "AND": 2,
    "JOIN": 2,
    "COUNT": 1,
    "ARGMAX": 2,
    "ARGMIN": 2,
    "ge": 2,
    "le": 2,
    "lt": 2,
    "gt": 2,
    "R": 1,
}


def _model_slug(model_id: str) -> str:
    return model_id.replace("/", "--")


class FreebaseIndex:
    """Loaded compact Freebase CSR link dictionaries and model-specific CSR tries."""

    def __init__(
        self,
        entities: list[str],
        entity_mids: list[str],
        relations: list[str],
        relation_ids: list[str],
        classes: list[str],
        class_ids: list[str],
        rel_fwd_ent: CSRAdjacency,
        rel_rev_ent: CSRAdjacency,
        ent_fwd_rel: CSRAdjacency,
        ent_rev_rel: CSRAdjacency,
        cls_rel: CSRAdjacency,
        rel_fwd_takes_lit: np.ndarray,
        rel_rev_takes_lit: np.ndarray,
        rel_fwd_takes_cls: np.ndarray,
        rel_rev_takes_cls: np.ndarray,
        entity_trie: CSRTrie,
        relation_trie: CSRTrie,
        class_trie: CSRTrie,
    ) -> None:
        self.entities = entities
        self.entity_mids = entity_mids
        self.relations = relations
        self.relation_ids = relation_ids
        self.classes = classes
        self.class_ids = class_ids

        self.mid_to_id = {m: i for i, m in enumerate(entity_mids)}
        self.ent_verbal_to_id = {e: i for i, e in enumerate(entities)}
        self.rel_id_to_idx = {r: i for i, r in enumerate(relation_ids)}
        self.rel_verbal_to_idx = {r: i for i, r in enumerate(relations)}
        self.cls_id_to_idx = {c: i for i, c in enumerate(class_ids)}
        self.cls_verbal_to_idx = {c: i for i, c in enumerate(classes)}

        self.rel_fwd_ent = rel_fwd_ent
        self.rel_rev_ent = rel_rev_ent
        self.ent_fwd_rel = ent_fwd_rel
        self.ent_rev_rel = ent_rev_rel
        self.cls_rel = cls_rel

        self.rel_fwd_takes_lit = rel_fwd_takes_lit
        self.rel_rev_takes_lit = rel_rev_takes_lit
        self.rel_fwd_takes_cls = rel_fwd_takes_cls
        self.rel_rev_takes_cls = rel_rev_takes_cls

        self.entity_trie = entity_trie
        self.relation_trie = relation_trie
        self.class_trie = class_trie

    @classmethod
    def load(cls, index_dir: Path, model_slug: str) -> "FreebaseIndex":
        entities = (index_dir / "entities.txt").read_text(encoding="utf-8").splitlines()
        entity_mids = (index_dir / "entity_mids.txt").read_text(encoding="utf-8").splitlines()
        relations = (index_dir / "relations.txt").read_text(encoding="utf-8").splitlines()
        relation_ids = (index_dir / "relation_ids.txt").read_text(encoding="utf-8").splitlines()
        classes = (index_dir / "classes.txt").read_text(encoding="utf-8").splitlines()
        class_ids = (index_dir / "class_ids.txt").read_text(encoding="utf-8").splitlines()

        g = np.load(index_dir / "freebase_graph.npz", allow_pickle=False)
        rel_fwd_ent = CSRAdjacency(g["rel_fwd_ent_indptr"], g["rel_fwd_ent_indices"])
        rel_rev_ent = CSRAdjacency(g["rel_rev_ent_indptr"], g["rel_rev_ent_indices"])
        ent_fwd_rel = CSRAdjacency(g["ent_fwd_rel_indptr"], g["ent_fwd_rel_indices"])
        ent_rev_rel = CSRAdjacency(g["ent_rev_rel_indptr"], g["ent_rev_rel_indices"])
        cls_rel = CSRAdjacency(g["cls_rel_indptr"], g["cls_rel_indices"])

        t_path = index_dir / f"tries_{model_slug}.npz"
        if not t_path.exists():
            # Fallback to any available trie file only if exact slug is absent? No — fail loudly.
            raise FileNotFoundError(f"Missing Freebase trie file for model slug {model_slug!r}: {t_path}")
        t = np.load(t_path, allow_pickle=False)

        return cls(
            entities=entities,
            entity_mids=entity_mids,
            relations=relations,
            relation_ids=relation_ids,
            classes=classes,
            class_ids=class_ids,
            rel_fwd_ent=rel_fwd_ent,
            rel_rev_ent=rel_rev_ent,
            ent_fwd_rel=ent_fwd_rel,
            ent_rev_rel=ent_rev_rel,
            cls_rel=cls_rel,
            rel_fwd_takes_lit=g["rel_fwd_takes_lit"],
            rel_rev_takes_lit=g["rel_rev_takes_lit"],
            rel_fwd_takes_cls=g["rel_fwd_takes_cls"],
            rel_rev_takes_cls=g["rel_rev_takes_cls"],
            entity_trie=CSRTrie(t["ent_indptr"], t["ent_edge_tok"], t["ent_edge_dst"], t["ent_term_id"]),
            relation_trie=CSRTrie(t["rel_indptr"], t["rel_edge_tok"], t["rel_edge_dst"], t["rel_term_id"]),
            class_trie=CSRTrie(t["cls_indptr"], t["cls_edge_tok"], t["cls_edge_dst"], t["cls_term_id"]),
        )

    def valid_rel_ents(self, rel_id: int, is_rev: bool) -> np.ndarray:
        return self.rel_rev_ent.neighbors(rel_id) if is_rev else self.rel_fwd_ent.neighbors(rel_id)

    def has_rel_ent(self, rel_id: int, is_rev: bool, ent_id: int) -> bool:
        return self.rel_rev_ent.contains(rel_id, ent_id) if is_rev else self.rel_fwd_ent.contains(rel_id, ent_id)

    def takes_lit(self, rel_id: int, is_rev: bool) -> bool:
        if rel_id < 0:
            return False
        arr = self.rel_rev_takes_lit if is_rev else self.rel_fwd_takes_lit
        return bool(arr[rel_id])

    def takes_cls(self, rel_id: int, is_rev: bool) -> bool:
        if rel_id < 0:
            return False
        arr = self.rel_rev_takes_cls if is_rev else self.rel_fwd_takes_cls
        return bool(arr[rel_id])


@dataclass(frozen=True)
class FreebaseRuntimeMask:
    """Zero-copy per-query mask holding out E/R/T/F elements overlapping the answerable index."""

    masked_entity_ids: frozenset[int] = frozenset()
    masked_rel_ids: frozenset[int] = frozenset()
    masked_class_ids: frozenset[int] = frozenset()
    masked_rel_fwd_ent: frozenset[tuple[int, int]] = frozenset()
    masked_rel_rev_ent: frozenset[tuple[int, int]] = frozenset()
    dead_entity_nodes: frozenset[int] = frozenset()
    dead_rel_nodes: frozenset[int] = frozenset()
    dead_class_nodes: frozenset[int] = frozenset()
    affected_fwd_rels: frozenset[int] = frozenset()
    affected_rev_rels: frozenset[int] = frozenset()

    @classmethod
    def from_record(cls, record: dict, fb: FreebaseIndex, tokenizer) -> "FreebaseRuntimeMask | None":
        ent_ids: set[int] = {fb.mid_to_id[m] for m in record.get("masked_entities", ()) if m in fb.mid_to_id}
        rel_ids: set[int] = {fb.rel_id_to_idx[r] for r in record.get("masked_relations", ()) if r in fb.rel_id_to_idx}
        cls_ids: set[int] = {fb.cls_id_to_idx[c] for c in record.get("masked_classes", ()) if c in fb.cls_id_to_idx}
        fwd_pairs: set[tuple[int, int]] = set()
        rev_pairs: set[tuple[int, int]] = set()

        for r, is_rev, m in record.get("masked_rel_dir_ent", ()):
            if r in fb.rel_id_to_idx and m in fb.mid_to_id:
                pair = (fb.rel_id_to_idx[r], fb.mid_to_id[m])
                if is_rev:
                    rev_pairs.add(pair)
                else:
                    fwd_pairs.add(pair)

        if record.get("qType") == "U":
            miss = set(record.get("Missing_KB_elements") or [])
            orig = record.get("Orgs_expression") or ""
            gq = record.get("graph_query") or {}
            if orig and orig != "NK":
                ents, rels, classes, rel_dir_ent, _, _, _ = extract_sexpr_elements(orig)
            else:
                ents = {n["id"] for n in gq.get("nodes", []) if n.get("node_type") == "entity"}
                classes = {n["id"] for n in gq.get("nodes", []) if n.get("node_type") == "class"}
                rels = {e["relation"] for e in gq.get("edges", [])}
                rel_dir_ent = set()

            if "E" in miss:
                for m in ents:
                    if m in fb.mid_to_id:
                        ent_ids.add(fb.mid_to_id[m])
            if "R" in miss:
                for r in rels:
                    if r in fb.rel_id_to_idx:
                        rel_ids.add(fb.rel_id_to_idx[r])
            if "T" in miss:
                for c in classes:
                    if c in fb.cls_id_to_idx:
                        cls_ids.add(fb.cls_id_to_idx[c])
            if "F" in miss:
                for r, is_rev, m in rel_dir_ent:
                    if r in fb.rel_id_to_idx and m in fb.mid_to_id:
                        rid = fb.rel_id_to_idx[r]
                        eid = fb.mid_to_id[m]
                        if fb.has_rel_ent(rid, is_rev, eid):
                            if is_rev:
                                rev_pairs.add((rid, eid))
                            else:
                                fwd_pairs.add((rid, eid))

        if not (ent_ids or rel_ids or cls_ids or fwd_pairs or rev_pairs):
            return None

        dead_ent = (
            compute_dead_nodes(
                fb.entity_trie,
                tokenizer([fb.entities[i] for i in ent_ids], add_special_tokens=False)["input_ids"],
            )
            if ent_ids
            else frozenset()
        )
        dead_rel = (
            compute_dead_nodes(
                fb.relation_trie,
                tokenizer([fb.relations[i] for i in rel_ids], add_special_tokens=False)["input_ids"],
            )
            if rel_ids
            else frozenset()
        )
        dead_cls = (
            compute_dead_nodes(
                fb.class_trie,
                tokenizer([fb.classes[i] for i in cls_ids], add_special_tokens=False)["input_ids"],
            )
            if cls_ids
            else frozenset()
        )

        return cls(
            masked_entity_ids=frozenset(ent_ids),
            masked_rel_ids=frozenset(rel_ids),
            masked_class_ids=frozenset(cls_ids),
            masked_rel_fwd_ent=frozenset(fwd_pairs),
            masked_rel_rev_ent=frozenset(rev_pairs),
            dead_entity_nodes=dead_ent,
            dead_rel_nodes=dead_rel,
            dead_class_nodes=dead_cls,
            affected_fwd_rels=frozenset(r for r, _ in fwd_pairs),
            affected_rev_rels=frozenset(r for r, _ in rev_pairs),
        )


@dataclass(frozen=True)
class _Frame:
    op: str = ""
    arg_idx: int = 0
    rel_id: int = -1
    is_rev: bool = False
    expect_rel_expr: bool = False  # True when nested inside ARGMAX/ARGMIN arg1 path or JOIN arg0


@dataclass(frozen=True)
class _FBState:
    slot: str  # EXPR | OP | ATOM | CLOSE | DONE | FINISHED
    stack: tuple[_Frame, ...] = ()
    op_node: int = 0
    op_is_rel_only: bool = False
    # ATOM multi-channel trie/literal tracking
    ent_node: int = -1
    ent_rel_id: int = -1
    ent_is_rev: bool = False
    ent_uses_subgraph: bool = False
    cls_node: int = -1
    rel_node: int = -1
    lit_state: int = 0  # 0=off, 1=expect '[', 2=inside body (need '|'), 3=saw '|', waiting ']'


class FreebaseSExprStateMachine:
    """Stack-based token automaton + CSR-trie constraints for Freebase verbalized S-expressions."""

    def __init__(self, tokenizer, fb: FreebaseIndex | None, mode: str = "abox") -> None:
        if mode not in ("abox", "vocab"):
            raise ValueError(f"FreebaseSExprStateMachine requires mode 'abox' or 'vocab', got {mode!r}")
        self.tokenizer = tokenizer
        self.fb = fb
        self.mode = mode

        self.eos_id = int(tokenizer.eos_token_id)
        self.pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
        self.attr_open_id = int(tokenizer.convert_tokens_to_ids("attr_open"))
        self.attr_close_id = int(tokenizer.convert_tokens_to_ids("attr_close"))
        self.lbrack_id = int(tokenizer.encode("[", add_special_tokens=False)[0])
        self.rbrack_id = int(tokenizer.encode("]", add_special_tokens=False)[-1])
        self.pipe_id = int(tokenizer.encode("|", add_special_tokens=False)[-1])

        top_seqs = [
            (np.asarray(tokenizer.encode(op, add_special_tokens=False), dtype=">u2").tobytes(), idx)
            for idx, op in enumerate(_TOP_OPS)
        ]
        self.op_expr_trie, _ = build_csr_trie(top_seqs)

        rel_op_seqs = [
            (np.asarray(tokenizer.encode(op, add_special_tokens=False), dtype=">u2").tobytes(), idx)
            for idx, op in enumerate(_REL_EXPR_OPS)
        ]
        self.op_rel_trie, _ = build_csr_trie(rel_op_seqs)

        # Precompute legal interior tokens for literal slots (`[ val | xsd:dtype : lit ]`).
        vocab_size = len(tokenizer)
        blocked_before_pipe = {self.eos_id, self.pad_id, self.attr_open_id, self.attr_close_id, self.rbrack_id, self.lbrack_id}
        blocked_after_pipe = {self.eos_id, self.pad_id, self.attr_open_id, self.attr_close_id, self.lbrack_id}
        self._lit_body_toks = np.array([i for i in range(vocab_size) if i not in blocked_before_pipe], dtype=np.int64)
        self._lit_tail_toks = np.array([i for i in range(vocab_size) if i not in blocked_after_pipe], dtype=np.int64)

        self._prefix_cache: dict[tuple[FreebaseRuntimeMask | None, tuple[int, ...]], _FBState] = {}
        self._masked_ent_dead_cache: dict[tuple[FreebaseRuntimeMask, int, bool], frozenset[int]] = {}

    def clear_cache(self) -> None:
        self._prefix_cache.clear()
        self._masked_ent_dead_cache.clear()

    @functools.lru_cache(maxsize=1024)
    def _rel_ent_trie(self, rel_id: int, is_rev: bool) -> CSRTrie:
        ents = self.fb.valid_rel_ents(rel_id, is_rev)
        items = [self.fb.entities[int(eid)] for eid in ents]
        enc = self.tokenizer(items, add_special_tokens=False)["input_ids"] if items else []
        seqs = [(np.asarray(ids, dtype=">u2").tobytes(), int(eid)) for eid, ids in zip(ents, enc)]
        trie, _ = build_csr_trie(seqs)
        return trie

    def _rel_ent_dead_nodes(
        self, trie: CSRTrie, rel_id: int, is_rev: bool, mask: FreebaseRuntimeMask | None
    ) -> frozenset[int]:
        if mask is None:
            return frozenset()
        affected = (rel_id in mask.affected_rev_rels) if is_rev else (rel_id in mask.affected_fwd_rels)
        if not affected and not mask.masked_entity_ids:
            return frozenset()
        key = (mask, rel_id, is_rev)
        cached = self._masked_ent_dead_cache.get(key)
        if cached is not None:
            return cached
        masked_pairs = mask.masked_rel_rev_ent if is_rev else mask.masked_rel_fwd_ent
        masked_eids = {eid for r, eid in masked_pairs if r == rel_id} | mask.masked_entity_ids
        present = [
            self.fb.entities[eid]
            for eid in masked_eids
            if self.fb.has_rel_ent(rel_id, is_rev, eid)
        ]
        dead = (
            compute_dead_nodes(trie, self.tokenizer(present, add_special_tokens=False)["input_ids"])
            if present
            else frozenset()
        )
        self._masked_ent_dead_cache[key] = dead
        return dead

    @staticmethod
    def _filter_trie_tokens(trie: CSRTrie, node: int, dead_nodes: frozenset[int] = frozenset()) -> np.ndarray:
        if node < 0:
            return np.empty(0, dtype=np.int64)
        toks = trie.legal_tokens(node).astype(np.int64)
        if toks.size == 0 or not dead_nodes:
            return toks
        return np.asarray(
            [tok for tok in toks.tolist() if trie.step(node, tok) not in dead_nodes],
            dtype=np.int64,
        )

    def _slot_capabilities(self, st: _FBState) -> tuple[bool, bool, bool, bool, bool, int, bool, bool]:
        """Return `(allow_open, allow_ent, ent_subgraph, allow_cls, allow_rel, rel_id, is_rev, allow_lit)` for EXPR slot."""
        if not st.stack:
            return True, False, False, False, False, -1, False, False

        f = st.stack[-1]
        op = f.op
        idx = f.arg_idx

        if op == "COUNT":
            return True, False, False, False, False, -1, False, False
        if op == "R":
            return False, False, False, False, True, -1, False, False
        if op in ("ge", "le", "lt", "gt"):
            if idx == 0:
                return False, False, False, False, True, -1, False, False
            return False, False, False, False, False, -1, False, True
        if op == "AND":
            if idx == 0:
                return True, False, False, True, False, -1, False, False
            return True, False, False, False, False, -1, False, False
        if op in ("ARGMAX", "ARGMIN"):
            if idx == 0:
                return True, False, False, True, False, -1, False, False
            return True, False, False, False, True, -1, False, False
        if op == "JOIN":
            if f.expect_rel_expr:
                return True, False, False, False, True, -1, False, False
            if idx == 0:
                return True, False, False, False, True, -1, False, False
            # JOIN arg 1 (target expression/entity/literal/class)
            rid = f.rel_id
            rev = f.is_rev
            if self.mode == "abox":
                takes_cls = self.fb.takes_cls(rid, rev)
                takes_lit = self.fb.takes_lit(rid, rev)
                has_ents = self.fb.valid_rel_ents(rid, rev).size > 0
                return True, has_ents, True, takes_cls, False, rid, rev, takes_lit
            else:
                takes_cls = self.fb.takes_cls(rid, rev) or self.mode == "vocab"
                takes_lit = self.fb.takes_lit(rid, rev)
                return True, True, False, takes_cls, False, rid, rev, takes_lit
        return False, False, False, False, False, -1, False, False

    def _complete_arg(
        self,
        stack: tuple[_Frame, ...],
        rel_id: int = -1,
        is_rev: bool = False,
    ) -> _FBState:
        if not stack:
            return _FBState(slot="DONE")
        top = stack[-1]
        new_rel = rel_id if (top.op == "JOIN" and top.arg_idx == 0 and rel_id >= 0) else top.rel_id
        new_rev = is_rev if (top.op == "JOIN" and top.arg_idx == 0 and rel_id >= 0) else top.is_rev
        updated = _Frame(
            op=top.op,
            arg_idx=top.arg_idx + 1,
            rel_id=new_rel,
            is_rev=new_rev,
            expect_rel_expr=top.expect_rel_expr,
        )
        new_stack = stack[:-1] + (updated,)
        if updated.arg_idx >= _OP_ARITY[updated.op]:
            return _FBState(slot="CLOSE", stack=new_stack)
        return _FBState(slot="EXPR", stack=new_stack)

    def _advance(self, st: _FBState, tok: int, mask: FreebaseRuntimeMask | None = None) -> _FBState:
        if st.slot in ("DONE", "FINISHED") or tok == self.eos_id or tok == self.pad_id:
            return _FBState(slot="FINISHED")

        if st.slot == "CLOSE":
            if tok != self.attr_close_id or not st.stack:
                return _FBState(slot="FINISHED")
            popped = st.stack[-1]
            parent_stack = st.stack[:-1]
            # Propagate (R rel) back up to parent JOIN arg 0.
            rel_out = popped.rel_id if popped.op == "R" else -1
            rev_out = popped.op == "R"
            return self._complete_arg(parent_stack, rel_id=rel_out, is_rev=rev_out)

        if st.slot == "EXPR":
            allow_open, allow_ent, ent_sub, allow_cls, allow_rel, rid, rev, allow_lit = self._slot_capabilities(st)
            if tok == self.attr_open_id and allow_open:
                parent_rel_expr = False
                if st.stack:
                    top = st.stack[-1]
                    if top.op in ("ARGMAX", "ARGMIN") and top.arg_idx == 1:
                        parent_rel_expr = True
                    elif top.op == "JOIN" and (top.arg_idx == 0 or top.expect_rel_expr):
                        parent_rel_expr = True
                new_stack = st.stack + (_Frame(op="", arg_idx=0, expect_rel_expr=parent_rel_expr),)
                return _FBState(
                    slot="OP",
                    stack=new_stack,
                    op_node=0,
                    op_is_rel_only=parent_rel_expr,
                )

            # Entering an ATOM slot (`[ ... ]`).
            ent_n = 0 if allow_ent else -1
            cls_n = 0 if allow_cls else -1
            rel_n = 0 if allow_rel else -1
            lit_s = 1 if allow_lit else 0
            atom_st = _FBState(
                slot="ATOM",
                stack=st.stack,
                ent_node=ent_n,
                ent_rel_id=rid,
                ent_is_rev=rev,
                ent_uses_subgraph=ent_sub,
                cls_node=cls_n,
                rel_node=rel_n,
                lit_state=lit_s,
            )
            return self._step_atom(atom_st, tok, mask=mask)

        if st.slot == "OP":
            op_trie = self.op_rel_trie if st.op_is_rel_only else self.op_expr_trie
            op_names = _REL_EXPR_OPS if st.op_is_rel_only else _TOP_OPS
            nxt = op_trie.step(st.op_node, tok)
            if nxt < 0:
                return _FBState(slot="FINISHED")
            if op_trie.is_terminal(nxt) and op_trie.legal_tokens(nxt).size == 0:
                op_name = op_names[op_trie.terminal_id(nxt)]
                top = st.stack[-1]
                new_stack = st.stack[:-1] + (
                    _Frame(
                        op=op_name,
                        arg_idx=0,
                        expect_rel_expr=(top.expect_rel_expr and op_name == "JOIN"),
                    ),
                )
                return _FBState(slot="EXPR", stack=new_stack)
            return _FBState(
                slot="OP",
                stack=st.stack,
                op_node=nxt,
                op_is_rel_only=st.op_is_rel_only,
            )

        if st.slot == "ATOM":
            return self._step_atom(st, tok, mask=mask)

        return _FBState(slot="FINISHED")

    def _step_atom(self, st: _FBState, tok: int, mask: FreebaseRuntimeMask | None = None) -> _FBState:
        nxt_ent = -1
        if st.ent_node >= 0:
            etrie = self._rel_ent_trie(st.ent_rel_id, st.ent_is_rev) if st.ent_uses_subgraph else self.fb.entity_trie
            dead_e = (
                self._rel_ent_dead_nodes(etrie, st.ent_rel_id, st.ent_is_rev, mask)
                if st.ent_uses_subgraph
                else (mask.dead_entity_nodes if mask is not None else frozenset())
            )
            cand = etrie.step(st.ent_node, tok)
            if cand >= 0 and cand not in dead_e:
                if etrie.is_terminal(cand) and etrie.legal_tokens(cand).size == 0:
                    return self._complete_arg(st.stack)
                nxt_ent = cand

        nxt_cls = -1
        if st.cls_node >= 0:
            dead_c = mask.dead_class_nodes if mask is not None else frozenset()
            cand = self.fb.class_trie.step(st.cls_node, tok)
            if cand >= 0 and cand not in dead_c:
                if self.fb.class_trie.is_terminal(cand) and self.fb.class_trie.legal_tokens(cand).size == 0:
                    return self._complete_arg(st.stack)
                nxt_cls = cand

        nxt_rel = -1
        if st.rel_node >= 0:
            dead_r = mask.dead_rel_nodes if mask is not None else frozenset()
            cand = self.fb.relation_trie.step(st.rel_node, tok)
            if cand >= 0 and cand not in dead_r:
                if self.fb.relation_trie.is_terminal(cand) and self.fb.relation_trie.legal_tokens(cand).size == 0:
                    rid = self.fb.relation_trie.terminal_id(cand)
                    if st.stack and st.stack[-1].op == "R":
                        top = st.stack[-1]
                        upd = _Frame(op="R", arg_idx=1, rel_id=rid, is_rev=True, expect_rel_expr=top.expect_rel_expr)
                        return _FBState(slot="CLOSE", stack=st.stack[:-1] + (upd,))
                    return self._complete_arg(st.stack, rel_id=rid, is_rev=False)
                nxt_rel = cand

        nxt_lit = 0
        if st.lit_state == 1:
            if tok == self.lbrack_id:
                nxt_lit = 2
        elif st.lit_state == 2:
            if tok == self.pipe_id:
                nxt_lit = 3
            elif tok not in (self.eos_id, self.pad_id, self.attr_open_id, self.attr_close_id, self.rbrack_id, self.lbrack_id):
                nxt_lit = 2
        elif st.lit_state == 3:
            if tok == self.rbrack_id:
                return self._complete_arg(st.stack)
            if tok not in (self.eos_id, self.pad_id, self.attr_open_id, self.attr_close_id, self.lbrack_id):
                nxt_lit = 3

        if nxt_ent < 0 and nxt_cls < 0 and nxt_rel < 0 and nxt_lit == 0:
            return _FBState(slot="FINISHED")

        return _FBState(
            slot="ATOM",
            stack=st.stack,
            ent_node=nxt_ent,
            ent_rel_id=st.ent_rel_id,
            ent_is_rev=st.ent_is_rev,
            ent_uses_subgraph=st.ent_uses_subgraph,
            cls_node=nxt_cls,
            rel_node=nxt_rel,
            lit_state=nxt_lit,
        )

    def state_for(self, seq: tuple[int, ...], mask: FreebaseRuntimeMask | None = None) -> _FBState:
        key = (mask, seq)
        cached = self._prefix_cache.get(key)
        if cached is not None:
            return cached
        if not seq:
            st = _FBState(slot="EXPR", stack=())
            self._prefix_cache[key] = st
            return st
        prev = self.state_for(seq[:-1], mask=mask)
        st = self._advance(prev, seq[-1], mask=mask)
        self._prefix_cache[key] = st
        return st

    def legal_tokens(self, seq: tuple[int, ...], mask: FreebaseRuntimeMask | None = None) -> tuple[str, np.ndarray]:
        st = self.state_for(seq, mask=mask)
        if st.slot == "FINISHED":
            return "FINISHED", np.array([self.pad_id, self.eos_id], dtype=np.int64)
        if st.slot == "DONE":
            return "DONE", np.array([self.eos_id], dtype=np.int64)
        if st.slot == "CLOSE":
            return "CLOSE", np.array([self.attr_close_id], dtype=np.int64)
        if st.slot == "OP":
            op_trie = self.op_rel_trie if st.op_is_rel_only else self.op_expr_trie
            toks = op_trie.legal_tokens(st.op_node).astype(np.int64)
            return "OP", toks

        if st.slot == "EXPR":
            allow_open, allow_ent, ent_sub, allow_cls, allow_rel, rid, rev, allow_lit = self._slot_capabilities(st)
            pieces: list[np.ndarray] = []
            if allow_open:
                pieces.append(np.array([self.attr_open_id], dtype=np.int64))
            if allow_ent:
                etrie = self._rel_ent_trie(rid, rev) if ent_sub else self.fb.entity_trie
                dead_e = (
                    self._rel_ent_dead_nodes(etrie, rid, rev, mask)
                    if ent_sub
                    else (mask.dead_entity_nodes if mask is not None else frozenset())
                )
                pieces.append(self._filter_trie_tokens(etrie, 0, dead_e))
            if allow_cls:
                dead_c = mask.dead_class_nodes if mask is not None else frozenset()
                pieces.append(self._filter_trie_tokens(self.fb.class_trie, 0, dead_c))
            if allow_rel:
                dead_r = mask.dead_rel_nodes if mask is not None else frozenset()
                pieces.append(self._filter_trie_tokens(self.fb.relation_trie, 0, dead_r))
            if allow_lit:
                pieces.append(np.array([self.lbrack_id], dtype=np.int64))
            non_empty = [p for p in pieces if p.size > 0]
            if not non_empty:
                return "EXPR_DEAD", np.empty(0, dtype=np.int64)
            merged = non_empty[0] if len(non_empty) == 1 else np.unique(np.concatenate(non_empty))
            slot_name = "PREDICATE" if allow_rel else ("ENTITY" if allow_ent else "EXPR")
            return slot_name, merged

        if st.slot == "ATOM":
            pieces = []
            if st.ent_node >= 0:
                etrie = self._rel_ent_trie(st.ent_rel_id, st.ent_is_rev) if st.ent_uses_subgraph else self.fb.entity_trie
                dead_e = (
                    self._rel_ent_dead_nodes(etrie, st.ent_rel_id, st.ent_is_rev, mask)
                    if st.ent_uses_subgraph
                    else (mask.dead_entity_nodes if mask is not None else frozenset())
                )
                pieces.append(self._filter_trie_tokens(etrie, st.ent_node, dead_e))
            if st.cls_node >= 0:
                dead_c = mask.dead_class_nodes if mask is not None else frozenset()
                pieces.append(self._filter_trie_tokens(self.fb.class_trie, st.cls_node, dead_c))
            if st.rel_node >= 0:
                dead_r = mask.dead_rel_nodes if mask is not None else frozenset()
                pieces.append(self._filter_trie_tokens(self.fb.relation_trie, st.rel_node, dead_r))
            if st.lit_state == 1:
                pieces.append(np.array([self.lbrack_id], dtype=np.int64))
            elif st.lit_state == 2:
                pieces.append(self._lit_body_toks)
            elif st.lit_state == 3:
                pieces.append(self._lit_tail_toks)
            non_empty = [p for p in pieces if p.size > 0]
            if not non_empty:
                return "ATOM_DEAD", np.empty(0, dtype=np.int64)
            merged = non_empty[0] if len(non_empty) == 1 else np.unique(np.concatenate(non_empty))
            slot_name = "PREDICATE" if st.rel_node >= 0 else ("ENTITY" if st.ent_node >= 0 else "ATOM")
            return slot_name, merged

        return "DONE", np.array([self.eos_id], dtype=np.int64)


class FreebaseMaskingTaxProcessor(LogitsProcessor):
    """Applies Freebase constraints while logging unrenormalized Forward Masking Tax."""

    def __init__(
        self,
        fsm: FreebaseSExprStateMachine,
        num_beams: int,
        item_masks: list[FreebaseRuntimeMask | None] | None = None,
    ) -> None:
        self.fsm = fsm
        self.num_beams = num_beams
        self.item_masks = item_masks
        self.step_records: dict[tuple[int, tuple[int, ...]], tuple[str, float, dict[int, float]]] = {}

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        masked = torch.full_like(scores, float("-inf"))
        for row in range(scores.shape[0]):
            item_idx = row // self.num_beams
            seq = tuple(input_ids[row].tolist())[1:]  # drop leading decoder_start_token_id
            mask = self.item_masks[item_idx] if self.item_masks is not None else None
            slot, legal = self.fsm.legal_tokens(seq, mask=mask)
            if legal.size == 0:
                legal = np.array([self.fsm.eos_id], dtype=np.int64)

            legal_t = torch.as_tensor(legal, dtype=torch.long, device=scores.device)
            row_scores = scores[row]
            masked[row, legal_t] = row_scores[legal_t]

            if slot not in ("FINISHED", "DONE"):
                raw_logprobs = torch.log_softmax(row_scores.float(), dim=-1)
                legal_lp = raw_logprobs[legal_t]
                legal_mass = float(torch.exp(legal_lp).sum().clamp(0.0, 1.0).item())
                tax = max(0.0, 1.0 - legal_mass)
                tok_lps = {int(t): float(lp) for t, lp in zip(legal.tolist(), legal_lp.tolist())}
                self.step_records[(item_idx, seq)] = (slot, tax, tok_lps)

        return masked


def _summarize_beam_tax(
    seq: tuple[int, ...],
    item_idx: int,
    step_records: dict[tuple[int, tuple[int, ...]], tuple[str, float, dict[int, float]]],
    eos_id: int,
) -> dict:
    raw_lp = 0.0
    max_tax = 0.0
    max_pred_tax = 0.0
    sum_log_survival = 0.0
    step_taxes: list[dict] = []

    for step_idx, tok in enumerate(seq):
        if tok == eos_id:
            break
        rec = step_records.get((item_idx, seq[:step_idx]))
        if rec is None:
            continue
        slot, tax, tok_lps = rec
        raw_lp += tok_lps.get(tok, -50.0)
        if tax > max_tax:
            max_tax = tax
        if slot == "PREDICATE" and tax > max_pred_tax:
            max_pred_tax = tax
        survival = max(1.0 - tax, 1e-12)
        sum_log_survival += math.log(survival)
        if tax > 0.05:
            step_taxes.append({"step": step_idx, "slot": slot, "tax": round(tax, 4)})

    return {
        "raw_logprob": round(raw_lp, 4),
        "max_masking_tax": round(max_tax, 4),
        "max_pred_masking_tax": round(max_pred_tax, 4),
        "sum_log_survival": round(sum_log_survival, 4),
        "step_taxes": step_taxes,
    }


def _load_model_and_tokenizer(model_path: str, base_model_override: str | None, device: torch.device, dtype: torch.dtype):
    load_kw = (
        {"dtype": dtype}
        if "dtype" in inspect.signature(AutoModelForSeq2SeqLM.from_pretrained).parameters
        else {"torch_dtype": dtype}
    )
    adapter_cfg = Path(model_path) / "adapter_config.json"
    if adapter_cfg.exists():
        from peft import PeftConfig, PeftModel

        base_id = base_model_override or PeftConfig.from_pretrained(model_path).base_model_name_or_path
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
        except Exception:
            tokenizer = AutoTokenizer.from_pretrained(base_id, use_fast=True)
        added = tokenizer.add_tokens(list(STRUCTURAL_TOKENS))
        base_model = AutoModelForSeq2SeqLM.from_pretrained(base_id, **load_kw)
        if added or len(tokenizer) != base_model.get_input_embeddings().weight.shape[0]:
            base_model.resize_token_embeddings(len(tokenizer))
        model = PeftModel.from_pretrained(base_model, model_path)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
        added = tokenizer.add_tokens(list(STRUCTURAL_TOKENS))
        model = AutoModelForSeq2SeqLM.from_pretrained(model_path, **load_kw)

    if len(tokenizer) != model.get_input_embeddings().weight.shape[0]:
        model.resize_token_embeddings(len(tokenizer))
    return model.to(device).eval(), tokenizer


def _load_records(path: Path, limit: int | None) -> list[dict]:
    rows: list[dict] = []
    if path.suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
                    if limit is not None and len(rows) >= limit:
                        break
    else:
        rows = json.loads(path.read_text(encoding="utf-8"))
        if limit is not None:
            rows = rows[:limit]
    return rows


def decode_freebase_records(
    records: list[dict],
    model,
    tokenizer,
    fb: FreebaseIndex | None,
    mode: str,
    num_beams: int = 4,
    batch_size: int = 8,
    max_source_len: int = 128,
    max_target_len: int = 256,
    use_runtime_mask: bool = True,
    verbal_to_mid: dict[str, str] | None = None,
) -> tuple[dict, list[dict]]:
    """Decode `records` under `abox`, `vocab`, or `unconstrained` mode."""
    fsm = FreebaseSExprStateMachine(tokenizer, fb, mode=mode) if mode != "unconstrained" else None
    device = next(model.parameters()).device
    v2m = verbal_to_mid or {}

    results: list[dict] = []
    em_cnt = 0
    a_cnt = 0
    parse_err = 0
    masked_u_cnt = 0
    t0 = time.perf_counter()

    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        if fsm is not None:
            fsm.clear_cache()

        prompts = [f"translate question to freebase: {r['question']}" for r in batch]
        enc = tokenizer(prompts, max_length=max_source_len, truncation=True, padding=True, return_tensors="pt").to(device)

        item_masks: list[FreebaseRuntimeMask | None] | None = None
        proc = None
        gen_kwargs = {
            **enc,
            "num_beams": num_beams,
            "num_return_sequences": num_beams,
            "max_new_tokens": max_target_len,
            "early_stopping": True,
            "return_dict_in_generate": True,
            "output_scores": True,
        }
        if fsm is not None:
            if use_runtime_mask and fb is not None:
                item_masks = [FreebaseRuntimeMask.from_record(r, fb, tokenizer) for r in batch]
                masked_u_cnt += sum(1 for m in item_masks if m is not None)
            proc = FreebaseMaskingTaxProcessor(fsm, num_beams=num_beams, item_masks=item_masks)
            gen_kwargs["logits_processor"] = LogitsProcessorList([proc])

        with torch.inference_mode():
            gen = model.generate(**gen_kwargs)

        seqs = gen.sequences.view(len(batch), num_beams, -1).cpu().tolist()
        seq_scores = (
            gen.sequences_scores.view(len(batch), num_beams).cpu().tolist()
            if getattr(gen, "sequences_scores", None) is not None
            else [[0.0] * num_beams for _ in batch]
        )

        for item_idx, r in enumerate(batch):
            beams: list[dict] = []
            for b_idx in range(num_beams):
                tok_seq = tuple(seqs[item_idx][b_idx])[1:]
                text = normalize_verbalized(tokenizer.decode(seqs[item_idx][b_idx], skip_special_tokens=True))
                pred_sexpr = None
                try:
                    pred_sexpr = verbalized_to_sexpr(text, v2m)
                except ValueError:
                    pass
                b_info = {
                    "verbalized": text,
                    "s_expression": pred_sexpr,
                    "sequence_score": round(float(seq_scores[item_idx][b_idx]), 4),
                }
                if proc is not None:
                    b_info.update(_summarize_beam_tax(tok_seq, item_idx, proc.step_records, fsm.eos_id))
                beams.append(b_info)

            top1 = beams[0]
            gold_sexpr = r.get("s_expression")
            is_a = r.get("qType", "A") == "A"
            sexpr_ok = False
            if top1["s_expression"] is None:
                parse_err += 1
            elif is_a and gold_sexpr and gold_sexpr != "NK":
                try:
                    sexpr_ok = canonicalize_sexpr(top1["s_expression"]) == canonicalize_sexpr(gold_sexpr)
                except Exception:
                    sexpr_ok = False
            if is_a:
                a_cnt += 1
                em_cnt += int(sexpr_ok)

            results.append(
                {
                    "id": r.get("id", f"idx_{start + item_idx}"),
                    "qType": r.get("qType", "A"),
                    "Missing_KB_elements": r.get("Missing_KB_elements", []),
                    "question": r["question"],
                    "gold_s_expression": gold_sexpr,
                    "pred_verbalized": top1["verbalized"],
                    "pred_s_expression": top1["s_expression"],
                    "sexpr_match": sexpr_ok,
                    "beams": beams,
                }
            )

    dt = max(time.perf_counter() - t0, 1e-6)
    summary = {
        "mode": mode,
        "count": len(records),
        "answerable_count": a_cnt,
        "sexpr_exact_match_on_A": round(em_cnt / max(a_cnt, 1), 6),
        "parse_error_rate": round(parse_err / max(len(records), 1), 6),
        "runtime_masked_queries": masked_u_cnt,
        "elapsed_sec": round(dt, 2),
        "queries_per_sec": round(len(records) / dt, 2),
    }
    return summary, results


def audit_fsm(fb: FreebaseIndex, tokenizer, dev_path: Path, limit: int | None = None) -> dict:
    """Verify 100% deterministic gold token-sequence reachability on dev A and blocking on dev U."""
    rows = _load_records(dev_path, limit=limit)
    fsm = FreebaseSExprStateMachine(tokenizer, fb, mode="abox")

    a_total = 0
    a_reached = 0
    a_failures: list[dict] = []
    u_total = 0
    u_blocked = 0
    u_by_tag: dict[str, list[int]] = {}

    for r in rows:
        if r["qType"] == "A":
            a_total += 1
            ids = tokenizer.encode(r["verbalized"], add_special_tokens=False) + [fsm.eos_id]
            ok = True
            for step, tok in enumerate(ids):
                slot, legal = fsm.legal_tokens(tuple(ids[:step]), mask=None)
                if tok not in legal:
                    ok = False
                    if len(a_failures) < 5:
                        a_failures.append(
                            {
                                "id": r["id"],
                                "step": step,
                                "slot": slot,
                                "expected_tok": tokenizer.decode([tok]),
                                "verbalized": r["verbalized"],
                            }
                        )
                    break
            if ok:
                a_reached += 1
            if a_total % 250 == 0:
                fsm.clear_cache()
        else:
            u_total += 1
            miss_tag = "+".join(sorted(r.get("Missing_KB_elements") or []))
            rec = u_by_tag.setdefault(miss_tag, [0, 0])
            rec[0] += 1
            mask = FreebaseRuntimeMask.from_record(r, fb, tokenizer)
            orig_v = r.get("org_verbalized") or ""
            blocked = False
            if orig_v:
                ids = tokenizer.encode(orig_v, add_special_tokens=False) + [fsm.eos_id]
                for step, tok in enumerate(ids):
                    _, legal = fsm.legal_tokens(tuple(ids[:step]), mask=mask)
                    if tok not in legal:
                        blocked = True
                        break
            if blocked:
                u_blocked += 1
                rec[1] += 1
            if u_total % 250 == 0:
                fsm.clear_cache()

    return {
        "dev_A_total": a_total,
        "dev_A_fsm_reachable": a_reached,
        "dev_A_fsm_reachability": round(a_reached / max(a_total, 1), 6),
        "dev_U_total": u_total,
        "dev_U_fsm_blocked": u_blocked,
        "dev_U_fsm_block_rate": round(u_blocked / max(u_total, 1), 6),
        "dev_U_by_missing_tag": {
            k: {"total": v[0], "blocked": v[1], "rate": round(v[1] / max(v[0], 1), 4)}
            for k, v in sorted(u_by_tag.items())
        },
        "sample_A_failures": a_failures,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("abox", "vocab", "unconstrained"), default="abox")
    ap.add_argument("--model", type=str, default="t5-small", help="Base T5 model or LoRA checkpoint dir.")
    ap.add_argument("--base-model", type=str, default=None)
    ap.add_argument("--index-dir", type=Path, default=Path("abox_index/freebase"))
    ap.add_argument("--data-dir", type=Path, default=Path("data/grailqability"))
    ap.add_argument("--input", type=Path, default=Path("data/grailqability/processed/dev.jsonl"))
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--num-beams", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-source-len", type=int, default=128)
    ap.add_argument("--max-target-len", type=int, default=256)
    ap.add_argument("--audit-fsm", action="store_true", help="Run exact token-level A reachability & U block audit.")
    ap.add_argument("--smoke-test", action="store_true", help="Decode 4 dev queries (2 A + 2 U) quickly.")
    args = ap.parse_args()

    tokenizer_id = args.base_model or args.model
    model_slug = _model_slug(tokenizer_id)

    if args.audit_fsm:
        tok = AutoTokenizer.from_pretrained(tokenizer_id, use_fast=True)
        tok.add_tokens(list(STRUCTURAL_TOKENS))
        fb = FreebaseIndex.load(args.index_dir, model_slug)
        rep = audit_fsm(fb, tok, args.input, limit=args.limit)
        print(json.dumps(rep, indent=2))
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32
    model, tok = _load_model_and_tokenizer(args.model, args.base_model, device, dtype)
    base_name = args.base_model or args.model
    if (Path(args.model) / "adapter_config.json").exists() and not args.base_model:
        from peft import PeftConfig
        base_name = PeftConfig.from_pretrained(args.model).base_model_name_or_path
    fb = FreebaseIndex.load(args.index_dir, _model_slug(base_name)) if args.mode != "unconstrained" else None

    mid_vocab_path = args.data_dir / "mid_vocab.json"
    v2m = {}
    if mid_vocab_path.exists():
        m2v = json.loads(mid_vocab_path.read_text(encoding="utf-8"))["mid_to_verbal"]
        v2m = {v: k for k, v in m2v.items()}

    if args.smoke_test:
        a_rows, u_rows = [], []
        for r in _load_records(args.input, limit=None):
            if r["qType"] == "A" and len(a_rows) < 2:
                a_rows.append(r)
            elif r["qType"] == "U" and len(u_rows) < 2:
                u_rows.append(r)
            if len(a_rows) >= 2 and len(u_rows) >= 2:
                break
        rows = a_rows + u_rows
    else:
        rows = _load_records(args.input, limit=args.limit)

    summary, preds = decode_freebase_records(
        rows,
        model=model,
        tokenizer=tok,
        fb=fb,
        mode=args.mode,
        num_beams=args.num_beams,
        batch_size=args.batch_size,
        max_source_len=args.max_source_len,
        max_target_len=args.max_target_len,
        verbal_to_mid=v2m,
    )
    print(json.dumps(summary, indent=2))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"summary": summary, "predictions": preds}, indent=2, ensure_ascii=False), encoding="utf-8")
    elif args.smoke_test:
        for p in preds:
            b0 = p["beams"][0]
            print(f"[{p['qType']} miss={p['Missing_KB_elements']}] Q={p['question'][:55]!r}")
            print(f"  pred={p['pred_verbalized']}  tax={b0.get('max_masking_tax')}  s_expr={p['pred_s_expression']}")


if __name__ == "__main__":
    main()
