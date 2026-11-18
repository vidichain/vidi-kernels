# Copyright 2026 The VIDI Project Authors
# SPDX-License-Identifier: Apache-2.0
"""
NORMA mining form (simulated) -- seed -> prompt -> draws -> forward -> digest
-> target.

This corresponds to the "mining" column of the mining/service dual form in
the W1 checklist section 8. The archived spike harness (run_spike.py H10 and
tools/mining_sim.py in the internal engineering archive) shares this module,
which is what guarantees both sides computed the same digest.
"""
from __future__ import annotations

import hashlib

import numpy as np

import norma_fx as fx
import mini_transformer as mt

# Small model for mining simulation (the production form is Qwen3-14B int8)
MINING_CFG = mt.Config(vocab=512, hidden=128, inter=384, n_layers=2,
                       n_heads=2, n_kv_heads=1, head_dim=64, max_seq=64)
MINING_SEED = 777
PROMPT_LEN = 8
N_NEW = 4


def pow_seed(prev_hash: bytes, miner: bytes, nonce: int, height: int,
             tx_root: bytes = b"\x00" * 32) -> bytes:
    """seed = H(prev_hash, miner, nonce, tx_root, height) -- chain-derived."""
    h = hashlib.sha256()
    h.update(b"norma/pow/seed/v1")
    h.update(prev_hash)
    h.update(miner)
    h.update(nonce.to_bytes(8, "little"))
    h.update(tx_root)
    h.update(height.to_bytes(8, "little"))
    return h.digest()


def prompt_from_seed(seed: bytes, vocab: int, seq: int) -> np.ndarray:
    rng = np.random.default_rng(int.from_bytes(seed[:8], "little"))
    return rng.integers(0, vocab, size=seq, dtype=np.int64)


def mine_once(W, nonce: int, prev_hash: bytes, miner: bytes, height: int,
              cfg=MINING_CFG, temperature=0.7, top_k=50):
    """One mining round: returns (digest_hex, tokens, layer_digests)."""
    seed = pow_seed(prev_hash, miner, nonce, height)
    prompt = prompt_from_seed(seed, cfg.vocab, PROMPT_LEN)
    draws = fx.draws_u64(seed, N_NEW)
    toks = mt.generate(cfg, W, prompt, N_NEW, draws,
                       temperature=temperature, top_k=top_k)
    _, digs = mt.forward(cfg, W,
                         np.concatenate([prompt, toks]).reshape(1, -1),
                         want_layer_digests=True)
    digest = fx.digest(toks, tag=b"norma/pow/v1|" + digs[-1].encode())
    return digest, toks, digs


def load_mining_model():
    return MINING_CFG, mt.init_weights(MINING_CFG, seed=MINING_SEED)


def check_target(digest_hex: str, target_bits: int) -> bool:
    """The first target_bits hex characters being '0' counts as a hit
    (simplified target semantics)."""
    return digest_hex[: target_bits // 4] == "0" * (target_bits // 4)
