"""Clean-room ABox/Vocab constrained beam decoder with Forward Masking Tax logging.

Modes:
  - abox:          Tier-1 ABox constraints (`head_rel`, `rel_tail`, `class_trie`, `entity_trie`, `relation_trie`)
  - vocab:         Tier-2 KG vocabulary constraints (`entity_trie`, `relation_trie`, `class_trie`, no link pruning)
  - unconstrained: Standard unconstrained beam search (same prompt/beam width/output schema)

Logs unrenormalized Forward Masking Tax (`M_t = 1 - sum_{v in V_legal} P_raw(v)`)
at every constrained decoding step before masking forbidden tokens to `-inf`.
"""

from __future__ import annotations

import argparse
import functools
import inspect
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

from src.abox_index import ABoxIndex, CSRTrie, RuntimeMask, build_csr_trie, compute_dead_nodes
from src.sparql_format import (
    RDF_TYPE_VERBALIZED,
    STRUCTURAL_TOKENS,
    canonicalize_sparql,
    normalize_verbalized,
    verbalized_to_sparql,
)

HEADER_STRINGS = (
    "SELECT DISTINCT var_uri WHERE brack_open",
    "SELECT DISTINCT COUNT attr_open var_uri attr_close WHERE brack_open",
    "ASK WHERE brack_open",
)


@dataclass(frozen=True)
class _DecodeState:
    slot: str          # HEADER | SUBJECT | PREDICATE | OBJECT | AFTER_OBJECT | DONE | FINISHED
    triples: int = 0
    hdr_node: int = 0
    trie_kind: str = ""  # "header" | "entity" | "rel_all" | "rel_ent" | "class" | "tail_pred" | "tail_check"
    trie_node: int = -1
    subj_id: int = -1
    pred_id: int = -1
    is_rdf_type: bool = False


class SPARQLStateMachine:
    """Token-level finite-state + CSR-trie constraint automaton for T5 verbalized SPARQL."""

    def __init__(self, tokenizer, abox: ABoxIndex | None, mode: str = "abox", max_triples: int = 3) -> None:
        if mode not in ("abox", "vocab"):
            raise ValueError(f"SPARQLStateMachine requires mode 'abox' or 'vocab', got {mode!r}")
        self.tokenizer = tokenizer
        self.abox = abox
        self.mode = mode
        self.max_triples = max_triples

        self.eos_id = int(tokenizer.eos_token_id)
        self.pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
        self.var_uri_id = int(tokenizer.convert_tokens_to_ids("var_uri"))
        self.var_x_id = int(tokenizer.convert_tokens_to_ids("var_x"))
        self.sep_dot_id = int(tokenizer.convert_tokens_to_ids("sep_dot"))
        self.brack_close_id = int(tokenizer.convert_tokens_to_ids("brack_close"))
        self.var_ids = (self.var_uri_id, self.var_x_id)

        self.rdf_type_pid = abox.pred_to_id.get(RDF_TYPE_VERBALIZED, -1) if abox is not None else -1

        # Build compact 3-header CSR trie.
        hdr_seqs = [
            (np.asarray(tokenizer.encode(h, add_special_tokens=False), dtype=">u2").tobytes(), idx)
            for idx, h in enumerate(HEADER_STRINGS)
        ]
        self.header_trie, _ = build_csr_trie(hdr_seqs)
        self._prefix_cache: dict[tuple[RuntimeMask | None, tuple[int, ...]], _DecodeState] = {}
        self._masked_ent_rel_cache: dict[tuple[RuntimeMask, int], CSRTrie] = {}
        self._tail_dead_cache: dict[tuple[RuntimeMask, int, str], frozenset[int]] = {}

    def clear_cache(self) -> None:
        self._prefix_cache.clear()
        self._masked_ent_rel_cache.clear()
        self._tail_dead_cache.clear()

    def _outgoing_preds_masked(self, subj_id: int, mask: RuntimeMask | None) -> np.ndarray:
        preds = self.abox.outgoing_preds(subj_id)
        if mask is None or (subj_id not in mask.affected_heads and not mask.masked_pred_ids):
            return preds
        kept = [
            pid
            for pid in preds.tolist()
            if pid not in mask.masked_pred_ids and (subj_id, pid) not in mask.masked_head_rel
        ]
        return np.asarray(kept, dtype=np.uint32)

    def _entity_rel_trie_for(self, subj_id: int, mask: RuntimeMask | None) -> CSRTrie:
        if mask is None or (subj_id not in mask.affected_heads and not mask.masked_pred_ids):
            return self._entity_rel_trie(subj_id)
        key = (mask, subj_id)
        cached = self._masked_ent_rel_cache.get(key)
        if cached is not None:
            return cached
        preds = self._outgoing_preds_masked(subj_id, mask)
        seqs = [
            (self.abox.pred_tokens(int(pid)).astype(">u2", copy=False).tobytes(), int(pid))
            for pid in preds
        ]
        trie, _ = build_csr_trie(seqs)
        self._masked_ent_rel_cache[key] = trie
        return trie

    def _tail_dead_nodes(self, pred_id: int, trie: CSRTrie, trie_kind: str, mask: RuntimeMask | None) -> frozenset[int]:
        if mask is None or (pred_id not in mask.affected_tail_preds and not mask.masked_entity_ids):
            return frozenset()
        key = (mask, pred_id, trie_kind)
        cached = self._tail_dead_cache.get(key)
        if cached is not None:
            return cached

        masked_tails = {o for p, o in mask.masked_rel_tail if p == pred_id} | mask.masked_entity_ids
        if trie_kind == "tail_check":
            extra = [self.abox.entities[eid] for eid in masked_tails if eid not in mask.masked_entity_ids]
            dead_extra = (
                compute_dead_nodes(trie, self.tokenizer(extra, add_special_tokens=False)["input_ids"])
                if extra
                else frozenset()
            )
            dead = mask.dead_entity_nodes | dead_extra
        else:
            # tail_pred trie only holds tails valid for pred_id in the base ABox
            present = [self.abox.entities[eid] for eid in masked_tails if self.abox.has_tail(pred_id, eid)]
            dead = (
                compute_dead_nodes(trie, self.tokenizer(present, add_special_tokens=False)["input_ids"])
                if present
                else frozenset()
            )
        self._tail_dead_cache[key] = dead
        return dead

    @staticmethod
    def _filter_trie_tokens(
        trie: CSRTrie,
        node: int,
        dead_nodes: frozenset[int] = frozenset(),
        leaf_allowed=None,
    ) -> np.ndarray:
        toks = trie.legal_tokens(node).astype(np.int64)
        if toks.size == 0 or (not dead_nodes and leaf_allowed is None):
            return toks
        keep: list[int] = []
        for tok in toks.tolist():
            child = trie.step(node, tok)
            if child in dead_nodes:
                continue
            if leaf_allowed is not None and trie.is_terminal(child) and trie.legal_tokens(child).size == 0:
                if not leaf_allowed(trie.terminal_id(child)):
                    continue
            keep.append(tok)
        return np.asarray(keep, dtype=np.int64)

    @functools.lru_cache(maxsize=4096)
    def _entity_rel_trie(self, subj_id: int) -> CSRTrie:
        preds = self.abox.outgoing_preds(subj_id)
        seqs = [
            (self.abox.pred_tokens(int(pid)).astype(">u2", copy=False).tobytes(), int(pid))
            for pid in preds
        ]
        trie, _ = build_csr_trie(seqs)
        return trie

    @functools.lru_cache(maxsize=512)
    def _pred_tail_trie(self, pred_id: int) -> CSRTrie:
        tails = self.abox.valid_tails(pred_id)
        items = [self.abox.entities[int(eid)] for eid in tails]
        enc = self.tokenizer(items, add_special_tokens=False)["input_ids"]
        seqs = [
            (np.asarray(ids, dtype=">u2").tobytes(), int(eid))
            for eid, ids in zip(tails, enc)
        ]
        trie, _ = build_csr_trie(seqs)
        return trie

    def _resolve_trie(self, state: _DecodeState, mask: RuntimeMask | None = None) -> CSRTrie:
        kind = state.trie_kind
        if kind == "header":
            return self.header_trie
        if kind in ("entity", "tail_check"):
            return self.abox.entity_trie
        if kind == "rel_all":
            return self.abox.relation_trie
        if kind == "rel_ent":
            return self._entity_rel_trie_for(state.subj_id, mask)
        if kind == "class":
            return self.abox.class_trie
        if kind == "tail_pred":
            return self._pred_tail_trie(state.pred_id)
        raise RuntimeError(f"Unknown trie_kind: {kind}")

    def state_for(self, seq: tuple[int, ...], mask: RuntimeMask | None = None) -> _DecodeState:
        key = (mask, seq)
        cached = self._prefix_cache.get(key)
        if cached is not None:
            return cached
        if not seq:
            st = _DecodeState(slot="HEADER", triples=0, hdr_node=0, trie_kind="header", trie_node=0)
            self._prefix_cache[key] = st
            return st
        prev = self.state_for(seq[:-1], mask=mask)
        st = self._advance(prev, seq[-1], mask=mask)
        self._prefix_cache[key] = st
        return st

    def _enter_predicate(self, triples: int, subj_id: int, mask: RuntimeMask | None = None) -> _DecodeState:
        if self.mode == "abox" and subj_id >= 0:
            trie = self._entity_rel_trie_for(subj_id, mask)
            if trie.num_edges == 0:
                return _DecodeState(slot="DONE", triples=triples)
            return _DecodeState(
                slot="PREDICATE",
                triples=triples,
                trie_kind="rel_ent",
                trie_node=0,
                subj_id=subj_id,
            )
        return _DecodeState(
            slot="PREDICATE",
            triples=triples,
            trie_kind="rel_all",
            trie_node=0,
            subj_id=subj_id,
        )

    def _enter_object(self, triples: int, subj_id: int, pred_id: int) -> _DecodeState:
        if pred_id == self.rdf_type_pid and pred_id >= 0:
            return _DecodeState(
                slot="OBJECT",
                triples=triples,
                trie_kind="class",
                trie_node=-1,
                subj_id=subj_id,
                pred_id=pred_id,
                is_rdf_type=True,
            )
        if self.mode == "vocab":
            return _DecodeState(
                slot="OBJECT",
                triples=triples,
                trie_kind="entity",
                trie_node=-1,
                subj_id=subj_id,
                pred_id=pred_id,
            )
        # mode == "abox"
        tails = self.abox.valid_tails(pred_id)
        if len(tails) == 0:
            return _DecodeState(
                slot="OBJECT",
                triples=triples,
                trie_kind="",
                trie_node=-1,
                subj_id=subj_id,
                pred_id=pred_id,
            )
        if len(tails) <= 100000:
            return _DecodeState(
                slot="OBJECT",
                triples=triples,
                trie_kind="tail_pred",
                trie_node=-1,
                subj_id=subj_id,
                pred_id=pred_id,
            )
        return _DecodeState(
            slot="OBJECT",
            triples=triples,
            trie_kind="tail_check",
            trie_node=-1,
            subj_id=subj_id,
            pred_id=pred_id,
        )

    def _advance(self, st: _DecodeState, tok: int, mask: RuntimeMask | None = None) -> _DecodeState:
        if st.slot in ("DONE", "FINISHED"):
            if tok == self.eos_id:
                return _DecodeState(slot="FINISHED", triples=st.triples)
            return st

        if st.slot == "HEADER":
            nxt = self.header_trie.step(st.hdr_node, tok)
            if nxt < 0:
                return _DecodeState(slot="DONE", triples=st.triples)
            if self.header_trie.is_terminal(nxt) and self.header_trie.legal_tokens(nxt).size == 0:
                return _DecodeState(slot="SUBJECT", triples=1, trie_kind="entity", trie_node=-1)
            return _DecodeState(slot="HEADER", triples=0, hdr_node=nxt, trie_kind="header", trie_node=nxt)

        if st.slot == "SUBJECT":
            if st.trie_node < 0 and tok in self.var_ids:
                return self._enter_predicate(st.triples, -1, mask=mask)
            start_node = 0 if st.trie_node < 0 else st.trie_node
            nxt = self.abox.entity_trie.step(start_node, tok)
            if nxt < 0:
                return _DecodeState(slot="DONE", triples=st.triples)
            if self.abox.entity_trie.is_terminal(nxt) and self.abox.entity_trie.legal_tokens(nxt).size == 0:
                eid = self.abox.entity_trie.terminal_id(nxt)
                if mask is not None and eid in mask.masked_entity_ids:
                    return _DecodeState(slot="DONE", triples=st.triples)
                return self._enter_predicate(st.triples, eid, mask=mask)
            return _DecodeState(slot="SUBJECT", triples=st.triples, trie_kind="entity", trie_node=nxt)

        if st.slot == "PREDICATE":
            trie = self._resolve_trie(st, mask=mask)
            nxt = trie.step(st.trie_node, tok)
            if nxt < 0:
                return _DecodeState(slot="DONE", triples=st.triples)
            if trie.is_terminal(nxt) and trie.legal_tokens(nxt).size == 0:
                pid = trie.terminal_id(nxt)
                if mask is not None and (
                    pid in mask.masked_pred_ids
                    or (self.mode == "abox" and st.subj_id >= 0 and (st.subj_id, pid) in mask.masked_head_rel)
                ):
                    return _DecodeState(slot="DONE", triples=st.triples)
                return self._enter_object(st.triples, st.subj_id, pid)
            return _DecodeState(
                slot="PREDICATE",
                triples=st.triples,
                trie_kind=st.trie_kind,
                trie_node=nxt,
                subj_id=st.subj_id,
            )

        if st.slot == "OBJECT":
            if st.trie_node < 0 and (not st.is_rdf_type) and tok in self.var_ids:
                return _DecodeState(slot="AFTER_OBJECT", triples=st.triples)
            trie = self._resolve_trie(st, mask=mask)
            start_node = 0 if st.trie_node < 0 else st.trie_node
            nxt = trie.step(start_node, tok)
            if nxt < 0:
                return _DecodeState(slot="DONE", triples=st.triples)
            if trie.is_terminal(nxt) and trie.legal_tokens(nxt).size == 0:
                if (not st.is_rdf_type) and mask is not None:
                    eid = trie.terminal_id(nxt)
                    if eid in mask.masked_entity_ids or (self.mode == "abox" and (st.pred_id, eid) in mask.masked_rel_tail):
                        return _DecodeState(slot="DONE", triples=st.triples)
                return _DecodeState(slot="AFTER_OBJECT", triples=st.triples)
            return _DecodeState(
                slot="OBJECT",
                triples=st.triples,
                trie_kind=st.trie_kind,
                trie_node=nxt,
                subj_id=st.subj_id,
                pred_id=st.pred_id,
                is_rdf_type=st.is_rdf_type,
            )

        if st.slot == "AFTER_OBJECT":
            if tok == self.sep_dot_id and st.triples < self.max_triples:
                return _DecodeState(slot="SUBJECT", triples=st.triples + 1, trie_kind="entity", trie_node=-1)
            return _DecodeState(slot="DONE", triples=st.triples)

        return _DecodeState(slot="FINISHED", triples=st.triples)

    def reconstruct_verbalized(self, seq: tuple[int, ...], mask: RuntimeMask | None = None) -> str | None:
        """Reconstruct lossless verbalized string from trie terminal IDs, preserving `<unk>` items."""
        parts: list[str] = []
        completed = False
        st = _DecodeState(slot="HEADER", triples=0, hdr_node=0, trie_kind="header", trie_node=0)

        for tok in seq:
            if tok == self.eos_id or tok == self.pad_id:
                break

            nxt_st = self._advance(st, tok, mask=mask)

            if st.slot == "HEADER":
                nxt = self.header_trie.step(st.hdr_node, tok)
                if nxt < 0:
                    return None
                if self.header_trie.is_terminal(nxt) and self.header_trie.legal_tokens(nxt).size == 0:
                    parts.append(HEADER_STRINGS[self.header_trie.terminal_id(nxt)])

            elif st.slot == "SUBJECT":
                if st.trie_node < 0 and tok in self.var_ids:
                    parts.append("var_uri" if tok == self.var_uri_id else "var_x")
                else:
                    start_node = 0 if st.trie_node < 0 else st.trie_node
                    nxt = self.abox.entity_trie.step(start_node, tok)
                    if nxt < 0:
                        return None
                    if self.abox.entity_trie.is_terminal(nxt) and self.abox.entity_trie.legal_tokens(nxt).size == 0:
                        parts.append(self.abox.entities[self.abox.entity_trie.terminal_id(nxt)])

            elif st.slot == "PREDICATE":
                trie = self._resolve_trie(st, mask=mask)
                nxt = trie.step(st.trie_node, tok)
                if nxt < 0:
                    return None
                if trie.is_terminal(nxt) and trie.legal_tokens(nxt).size == 0:
                    parts.append(self.abox.predicates[trie.terminal_id(nxt)])

            elif st.slot == "OBJECT":
                if st.trie_node < 0 and (not st.is_rdf_type) and tok in self.var_ids:
                    parts.append("var_uri" if tok == self.var_uri_id else "var_x")
                else:
                    trie = self._resolve_trie(st, mask=mask)
                    start_node = 0 if st.trie_node < 0 else st.trie_node
                    nxt = trie.step(start_node, tok)
                    if nxt < 0:
                        return None
                    if trie.is_terminal(nxt) and trie.legal_tokens(nxt).size == 0:
                        tid = trie.terminal_id(nxt)
                        parts.append(self.abox.classes[tid] if st.is_rdf_type else self.abox.entities[tid])

            elif st.slot == "AFTER_OBJECT":
                if tok == self.sep_dot_id and st.triples < self.max_triples:
                    parts.append("sep_dot")
                elif tok == self.brack_close_id:
                    parts.append("brack_close")
                    completed = True
                else:
                    return None

            st = nxt_st

        return normalize_verbalized(" ".join(parts)) if completed else None

    def legal_tokens(self, seq: tuple[int, ...], mask: RuntimeMask | None = None) -> tuple[str, np.ndarray]:
        """Return `(slot_name, sorted_legal_token_ids)` for the current prefix `seq`."""
        st = self.state_for(seq, mask=mask)
        if st.slot == "FINISHED":
            return "FINISHED", np.array([self.pad_id, self.eos_id], dtype=np.int64)
        if st.slot == "DONE":
            return "DONE", np.array([self.eos_id], dtype=np.int64)
        if st.slot == "AFTER_OBJECT":
            if st.triples < self.max_triples:
                return "AFTER_OBJECT", np.array([self.brack_close_id, self.sep_dot_id], dtype=np.int64)
            return "AFTER_OBJECT", np.array([self.brack_close_id], dtype=np.int64)

        if st.slot == "HEADER":
            toks = self.header_trie.legal_tokens(st.hdr_node).astype(np.int64)
            return "HEADER", toks

        if st.slot == "SUBJECT":
            dead = mask.dead_entity_nodes if mask is not None else frozenset()
            leaf_allowed = None
            if self.mode == "abox":
                indptr = self.abox.head_rel.indptr
                if mask is None or (not mask.affected_heads and not mask.masked_pred_ids):
                    leaf_allowed = lambda eid: bool(indptr[eid + 1] > indptr[eid])
                else:
                    leaf_allowed = lambda eid: bool(self._outgoing_preds_masked(eid, mask).size > 0)

            start_node = 0 if st.trie_node < 0 else st.trie_node
            ent_toks = self._filter_trie_tokens(self.abox.entity_trie, start_node, dead, leaf_allowed)
            if st.trie_node < 0:
                return "SUBJECT", np.unique(np.concatenate([np.array(self.var_ids, dtype=np.int64), ent_toks]))
            if ent_toks.size == 0:
                return "DONE", np.array([self.eos_id], dtype=np.int64)
            return "SUBJECT", ent_toks

        if st.slot == "PREDICATE":
            trie = self._resolve_trie(st, mask=mask)
            dead = (
                mask.dead_relation_nodes
                if (mask is not None and st.trie_kind == "rel_all")
                else frozenset()
            )
            toks = self._filter_trie_tokens(trie, st.trie_node, dead)
            if toks.size == 0:
                return "DONE", np.array([self.eos_id], dtype=np.int64)
            return "PREDICATE", toks

        if st.slot == "OBJECT":
            trie = self._resolve_trie(st, mask=mask) if st.trie_kind else None
            dead = frozenset()
            leaf_allowed = None
            if trie is not None and not st.is_rdf_type:
                if st.trie_kind == "entity":
                    dead = mask.dead_entity_nodes if mask is not None else frozenset()
                else:
                    dead = self._tail_dead_nodes(st.pred_id, trie, st.trie_kind, mask)
                    if st.trie_kind == "tail_check":
                        leaf_allowed = lambda eid: self.abox.has_tail(st.pred_id, eid)

            start_node = 0 if st.trie_node < 0 else st.trie_node
            toks = (
                self._filter_trie_tokens(trie, start_node, dead, leaf_allowed)
                if trie is not None
                else np.empty(0, dtype=np.int64)
            )
            if st.trie_node < 0:
                if st.is_rdf_type:
                    return "OBJECT", toks if toks.size else np.array([self.eos_id], dtype=np.int64)
                return "OBJECT", np.unique(np.concatenate([np.array(self.var_ids, dtype=np.int64), toks]))
            if toks.size == 0:
                return "DONE", np.array([self.eos_id], dtype=np.int64)
            return "OBJECT", toks

        return "DONE", np.array([self.eos_id], dtype=np.int64)


class ConstrainedMaskingTaxProcessor(LogitsProcessor):
    """Applies hard token masks while recording unrenormalized Forward Masking Tax."""

    def __init__(
        self,
        fsm: SPARQLStateMachine,
        num_beams: int,
        batch_start_idx: int = 0,
        item_masks: list[RuntimeMask | None] | None = None,
    ) -> None:
        self.fsm = fsm
        self.num_beams = num_beams
        self.batch_start_idx = batch_start_idx
        self.item_masks = item_masks
        # Keyed by (batch_item_offset, prefix_tuple) -> (slot, tax, {tok: raw_logprob})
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
    """Reconstruct exact per-beam raw logprob and masking tax statistics along `seq`."""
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


def _load_records(input_path: Path, limit: int | None) -> list[dict]:
    if input_path.suffix == ".jsonl":
        with input_path.open("r", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
    else:
        rows = json.loads(input_path.read_text(encoding="utf-8"))
    return rows[:limit] if limit is not None else rows


def _load_model_and_tokenizer(
    model_path: str,
    base_model_override: str | None,
    device: torch.device,
    dtype: torch.dtype,
):
    """Load either a full T5/Flan-T5 model or a PEFT LoRA adapter checkpoint."""
    load_kw = (
        {"dtype": dtype}
        if "dtype" in inspect.signature(AutoModelForSeq2SeqLM.from_pretrained).parameters
        else {"torch_dtype": dtype}
    )
    adapter_cfg = Path(model_path) / "adapter_config.json"
    if adapter_cfg.exists():
        try:
            from peft import PeftConfig, PeftModel
        except ImportError as exc:
            raise SystemExit("Install peft (`pip install peft`) to load a LoRA adapter checkpoint.") from exc
        base_id = base_model_override or PeftConfig.from_pretrained(model_path).base_model_name_or_path
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
        except Exception:
            tokenizer = AutoTokenizer.from_pretrained(base_id, use_fast=True)
        tokenizer.add_tokens(STRUCTURAL_TOKENS)
        base = AutoModelForSeq2SeqLM.from_pretrained(base_id, **load_kw)
        if (
            hasattr(base, "shared")
            and hasattr(base, "lm_head")
            and base.shared.weight.data_ptr() != base.lm_head.weight.data_ptr()
        ):
            base.config.tie_word_embeddings = False
        base.resize_token_embeddings(len(tokenizer))
        model = PeftModel.from_pretrained(base, model_path).to(device).eval()
        return model, tokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    tokenizer.add_tokens(STRUCTURAL_TOKENS)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path, **load_kw).to(device).eval()
    if (
        hasattr(model, "shared")
        and hasattr(model, "lm_head")
        and model.shared.weight.data_ptr() != model.lm_head.weight.data_ptr()
    ):
        model.config.tie_word_embeddings = False
    model.resize_token_embeddings(len(tokenizer))
    return model, tokenizer


def _atomic_write_json(path: Path, data: object) -> None:
    """Write JSON atomically via temp file + os.replace to survive interruptions cleanly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def decode_records(
    model,
    tokenizer,
    abox: ABoxIndex | None,
    rows: list[dict],
    mode: str = "abox",
    num_beams: int = 4,
    batch_size: int = 8,
    max_triples: int = 3,
    max_new_tokens: int = 128,
    device: torch.device | None = None,
    existing_results: list[dict] | None = None,
    checkpoint_path: Path | None = None,
    checkpoint_every: int = 40,
) -> list[dict]:
    """Decode question records with constrained ABox/vocab beam search or unconstrained."""
    if device is None:
        device = next(model.parameters()).device

    fsm = None
    if mode in ("abox", "vocab"):
        if abox is None:
            raise ValueError(f"ABoxIndex is required for mode={mode!r}")
        fsm = SPARQLStateMachine(tokenizer, abox, mode=mode, max_triples=max_triples)

    results: list[dict] = list(existing_results) if existing_results else []
    start_idx = len(results)
    if start_idx >= len(rows):
        return results[: len(rows)]

    last_saved = start_idx
    t_start = time.perf_counter()

    for b_start in range(start_idx, len(rows), batch_size):
        batch = rows[b_start : b_start + batch_size]
        prompts = ["translate question to sparql: " + r["question"] for r in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=192).to(device)

        processor = None
        item_masks: list[RuntimeMask | None] = [None] * len(batch)
        logits_proc = LogitsProcessorList()
        if fsm is not None:
            fsm.clear_cache()
            item_masks = [RuntimeMask.from_record(r, abox, tokenizer) for r in batch]
            processor = ConstrainedMaskingTaxProcessor(
                fsm, num_beams=num_beams, batch_start_idx=b_start, item_masks=item_masks
            )
            logits_proc.append(processor)

        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                num_return_sequences=num_beams,
                do_sample=False,
                logits_processor=logits_proc,
                return_dict_in_generate=True,
                output_scores=True,
            )

        seqs = gen.sequences.cpu()
        beam_scores = (
            gen.sequences_scores.cpu().tolist()
            if getattr(gen, "sequences_scores", None) is not None
            else [0.0] * len(seqs)
        )

        for i, r in enumerate(batch):
            beams_out: list[dict] = []
            for k in range(num_beams):
                flat_idx = i * num_beams + k
                seq_ids = tuple(seqs[flat_idx].tolist())[1:]
                text = (
                    fsm.reconstruct_verbalized(seq_ids, mask=item_masks[i]) if fsm is not None else None
                ) or normalize_verbalized(tokenizer.decode(seqs[flat_idx], skip_special_tokens=True))
                sparql_str = None
                try:
                    sparql_str = verbalized_to_sparql(text, strict=False)
                except ValueError:
                    pass
                tax_stats = (
                    _summarize_beam_tax(seq_ids, i, processor.step_records, int(tokenizer.eos_token_id))
                    if processor is not None
                    else {}
                )
                beams_out.append(
                    {
                        "verbalized": text,
                        "sparql": sparql_str,
                        "renorm_score": round(float(beam_scores[flat_idx]), 4),
                        **tax_stats,
                    }
                )

            top = beams_out[0]
            gold_sparql = canonicalize_sparql(r.get("sparql") or r.get("gold_sparql") or "")
            results.append(
                {
                    "id": str(r.get("id", b_start + i)),
                    "kind": r.get("kind", ""),
                    **({"category": r["category"]} if "category" in r else {}),
                    **({"oov_source": r["oov_source"]} if "oov_source" in r else {}),
                    "question": r["question"],
                    "gold_sparql": gold_sparql,
                    "gold_verbalized": r.get("verbalized") or r.get("gold_verbalized") or "",
                    "pred_sparql": top["sparql"],
                    "pred_verbalized": top["verbalized"],
                    "sparql_match": top["sparql"] == gold_sparql if (top["sparql"] and gold_sparql) else False,
                    "beams": beams_out,
                }
            )

        done = len(results)
        if checkpoint_path is not None and (done - last_saved >= checkpoint_every or done == len(rows)):
            _atomic_write_json(checkpoint_path, results)
            last_saved = done
        if done % 20 == 0 or done == len(rows) or len(rows) <= 100:
            em = sum(x["sparql_match"] for x in results) / len(results)
            print(f"  decoded {done}/{len(rows)} ({time.perf_counter() - t_start:.1f}s) | top1_em={em:.4f}", flush=True)

    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=str, required=True, help="Fine-tuned T5/Flan-T5 checkpoint, LoRA adapter, or model ID.")
    ap.add_argument("--base-model", type=str, default=None, help="Optional base model override when --model is a LoRA adapter.")
    ap.add_argument("--abox-dir", type=Path, default=Path("abox_index"))
    ap.add_argument("--model-slug", type=str, default="t5-small")
    ap.add_argument("--input", type=Path, default=Path("data/processed/test.jsonl"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--mode", choices=("abox", "vocab", "unconstrained"), default="abox")
    ap.add_argument("--num-beams", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-triples", type=int, default=3)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--resume", action="store_true", help="Resume from existing --output file if present.")
    ap.add_argument("--checkpoint-every", type=int, default=40, help="Save incremental --output every N records.")
    args = ap.parse_args()

    rows = _load_records(args.input, args.limit)
    existing_results: list[dict] = []
    if args.resume and args.output.exists():
        loaded = json.loads(args.output.read_text(encoding="utf-8"))
        if isinstance(loaded, list):
            existing_results = loaded
            print(f"Resuming from {len(existing_results)}/{len(rows)} records in {args.output}", flush=True)
            if len(existing_results) >= len(rows):
                print("All requested records are already decoded.")
                return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    model, tokenizer = _load_model_and_tokenizer(args.model, args.base_model, device, dtype)

    abox = None
    if args.mode in ("abox", "vocab"):
        t0 = time.perf_counter()
        abox = ABoxIndex.load(args.abox_dir, args.model_slug)
        print(f"Loaded ABoxIndex ({args.model_slug}) in {time.perf_counter() - t0:.2f}s", flush=True)

    results = decode_records(
        model=model,
        tokenizer=tokenizer,
        abox=abox,
        rows=rows,
        mode=args.mode,
        num_beams=args.num_beams,
        batch_size=args.batch_size,
        max_triples=args.max_triples,
        max_new_tokens=args.max_new_tokens,
        device=device,
        existing_results=existing_results,
        checkpoint_path=args.output,
        checkpoint_every=args.checkpoint_every,
    )

    _atomic_write_json(args.output, results)
    print(f"Saved {len(results)} decoded records -> {args.output}")


if __name__ == "__main__":
    main()
