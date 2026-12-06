# Copyright 2026 The VIDI Project Authors
# SPDX-License-Identifier: Apache-2.0
"""gen_expected_14b_i4.py -- 34zM1 §7-2a: the int4-face reconciliation target
=====================================================================
Builds the EXPECTED forward results of the p14-i4 pack: constructs the
oracle from the bf16 safetensors (normal gains face), OVERWRITES its WQ
with the int4 pack face (nibble unpack -> int8 domain values + the pack's
row scales — a pure integer bijection, no rounding), then runs the same
388-token forward the miner runs. Output: expected/tape + logits for the
GPU-side bit-exact reconciliation (34zM1 §7-2b).

Honesty note: this is the ORACLE arithmetic (numpy int64 GEMM family) —
the GPU kernel must match it bit for bit, not the other way around.
Usage: python -I tools/repro/gen_expected_14b_i4.py
"""
import os, sys, json, hashlib, glob, struct
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "kernels"))
import norma_fx as fx
from oracle_w2kernel_v01 import Oracle, q16, xgemm64, GAIN, ACT_Q, I32MIN, I32MAX

VECTOR_ROOT = os.environ.get("VIDI_VECTOR_ROOT") or os.path.join(REPO, "vectors")
PACK = os.path.join(VECTOR_ROOT, "p14-i4")
# env-only (34zW24 E5 ruling): the env fallback used to name a host path
MODEL = os.environ.get("VIDI_MODEL_14B") or ""
if not MODEL:
    sys.exit("gen_expected_14b_i4: set VIDI_MODEL_14B to the qwen3-14b-base model dir")


def unpack_i4_rows(payload, offset, rows, cols):
    n = (cols + 1) // 2
    payload.seek(offset)
    packed = np.frombuffer(payload.read(rows * n), dtype=np.uint8).reshape(rows, n)
    lo = (packed & 0xF).astype(np.int8)
    hi = ((packed >> 4) & 0xF).astype(np.int8)
    lo = np.where(lo >= 8, lo - 16, lo)
    hi = np.where(hi >= 8, hi - 16, hi)
    inter = np.empty((rows, n * 2), dtype=np.int8)
    inter[:, 0::2] = lo
    inter[:, 1::2] = hi
    return np.ascontiguousarray(inter[:, :cols])


def main():
    man = json.load(open(os.path.join(PACK, "manifest.json"), encoding="utf-8"))
    assert man["quant"] == "i4v1", "unexpected pack format"
    idx = man["weights"]["index"]
    keys = list(idx.keys())

    cfg = json.load(open(os.path.join(MODEL, "config.json"), encoding="utf-8"))
    shards = sorted(glob.glob(os.path.join(MODEL, "model-*.safetensors")))
    raw = {}
    import torch
    for p in shards:
        from safetensors.torch import load_file
        sd = load_file(p)
        for k, v in sd.items():
            raw[k] = (v.float() if v.dtype == torch.bfloat16 else v).contiguous().numpy()
        del sd
    print("safetensors loaded", flush=True)

    ids = np.frombuffer(open(os.path.join(PACK, "ids.i64.bin"), "rb").read(), dtype="<i8")

    ora = Oracle(raw, cfg)          # quantizes bf16 -> int8 (gains face correct)
    print("oracle constructed; overwriting WQ with the int4 face ...", flush=True)

    payload = open(os.path.join(PACK, "weights.i4.bin"), "rb")
    scales = np.fromfile(os.path.join(PACK, "scales.f64.bin"), dtype="<f8")
    sc_cursor = 0
    for k in keys:
        e = idx[k]
        if e["fmt"] == "i8t":
            payload.seek(e["offset"])
            w8 = np.frombuffer(payload.read(e["count"]), dtype=np.int8).reshape(e["shape"])
            ora.WQ[k] = w8, np.float64(e["scale"])
            sc_cursor += 1
        else:
            rows, cols = e["rows"], e["cols"]
            w8 = unpack_i4_rows(payload, e["offset"], rows, cols)
            s = scales[sc_cursor:sc_cursor + rows]
            assert len(s) == rows
            sc_cursor += rows
            ora.WQ[k] = w8, s
    payload.close()
    assert sc_cursor == len(scales), f"scale cursor {sc_cursor} != file rows {len(scales)}"
    print("WQ = int4 face (%d tensors)" % len(ora.WQ), flush=True)

    t = len(ids)
    pos = np.arange(t, dtype=np.int64)
    mask = np.triu(np.ones((t, t), dtype=bool), 1)
    emb_w8, emb_s = ora.WQ["model.embed_tokens.weight"]
    x = np.round(emb_w8[ids].astype(np.float64) * emb_s * GAIN).astype(np.int64)
    x_layers = []
    for li in range(ora.L):
        p = f"model.layers.{li}."
        h_fx = fx.rmsnorm_fx(x, ora.gain[p + "input_layernorm.weight"], ACT_Q)
        q_raw = ora.gemm(h_fx, p + "self_attn.q_proj.weight").reshape(t, ora.NH, ora.HD)
        k_raw = ora.gemm(h_fx, p + "self_attn.k_proj.weight").reshape(t, ora.KVH, ora.HD)
        v_fx = ora.gemm(h_fx, p + "self_attn.v_proj.weight")
        qn = np.broadcast_to(ora.gain[p + "self_attn.q_norm.weight"], q_raw.shape)
        q_fx = ora.rope(fx.rmsnorm_fx(q_raw, qn, ACT_Q), pos)
        kn = np.broadcast_to(ora.gain[p + "self_attn.k_norm.weight"], k_raw.shape)
        k_sm = fx.rmsnorm_fx(k_raw, kn, ACT_Q)
        k_fx = np.repeat(ora.rope(k_sm, pos), ora.REP, axis=1)
        v_rep = np.repeat(v_fx.reshape(t, ora.KVH, ora.HD), ora.REP, axis=1)
        q16m, qs = q16(q_fx)
        k16m, ks = q16(k_fx)
        sc = np.empty((t, ora.NH, t), dtype=np.float64)
        for hh in range(ora.NH):
            acc = q16m[:, hh, :].astype(np.int64) @ k16m[:, hh, :].astype(np.int64).T
            sc[:, hh, :] = ((acc.astype(np.float64) * qs) * ks) / (2 ** (2 * ACT_Q)) / ora.SQRT_HD
        sc = np.where(mask[:, None, :], np.float64(-1e30), sc)
        sc32 = np.clip(np.round(sc * GAIN), I32MIN, I32MAX).astype(np.int32)
        probs = fx.softmax_fx(sc32.astype(np.int64), ACT_Q)
        v16, vs = q16(v_rep)
        v16_i = np.round(v16).astype(np.int64)
        attn_T = np.empty((t, ora.NH, ora.HD), dtype=np.int64)
        for hh in range(ora.NH):
            attn_T[:, hh, :] = probs[:, hh, :] @ v16_i[:, hh, :]
        o_w8, o_s = ora.WQ[p + "self_attn.o_proj.weight"]
        S_o = xgemm64(attn_T.reshape(t, ora.QDIM).astype(np.float64), o_w8.astype(np.float64).T)
        a_fx = np.clip(np.round((S_o.astype(np.float64) * vs) * o_s[None, :] / GAIN), I32MIN, I32MAX).astype(np.int64)
        x = x + a_fx
        h2 = fx.rmsnorm_fx(x, ora.gain[p + "post_attention_layernorm.weight"], ACT_Q)
        g_raw = ora.gemm(h2, p + "mlp.gate_proj.weight")
        u_raw = ora.gemm(h2, p + "mlp.up_proj.weight")
        act = np.clip(fx.rne_shift(fx.silu_fx(g_raw.astype(np.int64), ACT_Q) * u_raw.astype(np.int64), ACT_Q), I32MIN, I32MAX)
        d_w8, d_s = ora.WQ[p + "mlp.down_proj.weight"]
        S_d = xgemm64(act.astype(np.float64), d_w8.astype(np.float64).T)
        d_fx = np.clip(np.round(S_d.astype(np.float64) * d_s[None, :]), I32MIN, I32MAX).astype(np.int64)
        x = x + d_fx
        x_layers.append(x.copy())
        print(f"  L{li+1}/{ora.L}", flush=True)
    h_fx = fx.rmsnorm_fx(x, ora.gain["model.norm.weight"], ACT_Q)
    lm_w8, lm_s = ora.WQ[ora.lm_key]
    S_lm = xgemm64(h_fx.astype(np.float64), lm_w8.astype(np.float64).T)
    logits_int = np.round(S_lm.astype(np.float64) * lm_s[None, :] / GAIN).astype(np.int64)
    tape = [hashlib.sha256(xl.astype("<i8").tobytes()).hexdigest()[:16] for xl in x_layers]

    # dual-run cross-check (the gen_vectors_14b discipline): the instrumented
    # loop must reproduce ora.forward ON THE SAME (int4-overwritten) WQ bit for
    # bit — transcription drift here would poison the GPU reconciliation target
    print("cross-check vs oracle.forward (int4 face) ...", flush=True)
    tape_ref, _lgr, lgi_ref = ora.forward(ids)
    assert tape_ref == tape, "instrumented tape != oracle tape (transcription drift!)"
    assert np.array_equal(lgi_ref, logits_int), "instrumented logits != oracle"
    print("  dual-run cross-check bitwise OK", flush=True)

    outd = os.path.join(PACK, "expected")
    os.makedirs(outd, exist_ok=True)
    with open(os.path.join(outd, "logits.i4.bin"), "wb") as f:
        f.write(logits_int.astype("<i8").tobytes())
    man2 = dict(man)
    man2["expected"] = {"tape": tape,
                        "logits": {"file": "expected/logits.i4.bin",
                                   "sha16": hashlib.sha256(logits_int.astype("<i8").tobytes()).hexdigest()[:16]},
                        "logits_top1_first16": [int(v) for v in logits_int[:-1].argmax(-1)[:16]]}
    with open(os.path.join(PACK, "manifest.expected-i4.json"), "w", encoding="utf-8") as f:
        json.dump(man2, f, indent=1, ensure_ascii=False)
    # 34zM1 rider (调度裁定 2026-12-01 15:2x 三): SHA256SUMS carries the
    # expected-i4 line — the expected side of the pack dir is gen_expected's
    # responsibility, so refresh exactly that one line after rewriting the
    # file; every other line is pack-side and stays verbatim. Line order
    # follows the pack generator's sorted convention.
    sums_path = os.path.join(PACK, "SHA256SUMS")
    new_entry = (hashlib.sha256(open(os.path.join(PACK, "manifest.expected-i4.json"),
                                     "rb").read()).hexdigest()
                 + "  manifest.expected-i4.json")
    entries = []
    if os.path.exists(sums_path):
        entries = [l.strip() for l in open(sums_path, encoding="utf-8")
                   if l.strip() and not l.strip().endswith("manifest.expected-i4.json")]
    entries.append(new_entry)
    with open(sums_path, "w", encoding="utf-8", newline="\n") as f:
        for e in sorted(entries):
            f.write(e + "\n")
    print(f"SHA256SUMS: manifest.expected-i4.json line refreshed", flush=True)
    print("tape[:3] =", tape[:3])
    print("top1[:4] =", man2["expected"]["logits_top1_first16"][:4])
    print("EXPECTED-I4 GEN DONE", flush=True)


if __name__ == "__main__":
    main()
