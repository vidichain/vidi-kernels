# Copyright 2026 The VIDI Project Authors
# SPDX-License-Identifier: Apache-2.0
"""gen_tables.py -- bakes every transcendental constant into literal integers.

Why this step exists:
  Floating-point atan/exp/log differ by 1 ulp across libm implementations,
  compilers and platforms. If the kernel called math.atan at runtime,
  "bit-exact" would depend on the environment's libm and cross-GPU
  reproduction would break immediately. So: compute each constant ONCE at
  build time, bake it into an integer, pin it with sha256, and do purely
  integer math at runtime -- from then on kernel behavior is independent
  of the platform libm.

Usage:
    python tools/repro/gen_tables.py            # regenerate kernels/fx_tables.py
    python tools/repro/gen_tables.py --check    # only verify the existing file matches
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
import sys

Q = 30                      # fixed-point fractional bits
CORDIC_ITERS = 32           # atan(2^-k), k = 0..31

HEADER = '''# Copyright 2026 The VIDI Project Authors
# SPDX-License-Identifier: Apache-2.0
"""
fx_tables.py -- auto-generated, do not edit by hand.
Generator: tools/repro/gen_tables.py
Table fingerprint: {fingerprint}
Q      = {q}

These integers are the kernel's only source of transcendental constants.
Anyone can rerun the generator and compare the fingerprint;
a mismatch means someone altered the table = refuse to start (fail-closed).
"""

Q = {q}
TABLES_SHA256 = "{fingerprint}"

# atan(2^-k) * 2^Q ,  k = 0..{last}
CORDIC_ATAN = (
{atan}
)

# log2(e) * 2^Q
LOG2E = {log2e}

# ln(2) * 2^Q
LN2 = {ln2}

# pi * 2^Q
PI = {pi}

# 2*pi * 2^Q
TWO_PI = {two_pi}

# CORDIC gain K = prod_k 1/sqrt(1+2^-2k) , times 2^Q
CORDIC_GAIN = {gain}

# 1/sqrt(2) * 2^Q
INV_SQRT2 = {inv_sqrt2}
'''


def build():
    atan = [int(round(math.atan(2.0 ** -k) * (1 << Q))) for k in range(CORDIC_ITERS)]
    log2e = int(round(math.log2(math.e) * (1 << Q)))
    ln2 = int(round(math.log(2.0) * (1 << Q)))
    pi = int(round(math.pi * (1 << Q)))
    two_pi = int(round(2.0 * math.pi * (1 << Q)))
    gain = 1.0
    for k in range(CORDIC_ITERS):
        gain /= math.sqrt(1.0 + 2.0 ** (-2 * k))
    gain_i = int(round(gain * (1 << Q)))
    inv_sqrt2 = int(round((1.0 / math.sqrt(2.0)) * (1 << Q)))

    payload = "|".join(str(x) for x in atan) + \
        f"|{log2e}|{ln2}|{pi}|{two_pi}|{gain_i}|{inv_sqrt2}|Q={Q}"
    fp = hashlib.sha256(payload.encode()).hexdigest()[:16]
    return atan, log2e, ln2, pi, two_pi, gain_i, inv_sqrt2, fp


def render():
    atan, log2e, ln2, pi, two_pi, gain, inv_sqrt2, fp = build()
    body = "\n".join(
        "    " + ", ".join(str(v) for v in atan[i:i + 4]) + ","
        for i in range(0, len(atan), 4)
    )
    return HEADER.format(
        fingerprint=fp, q=Q, last=len(atan) - 1, atan=body,
        log2e=log2e, ln2=ln2, pi=pi, two_pi=two_pi,
        gain=gain, inv_sqrt2=inv_sqrt2,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "kernels", "fx_tables.py"))
    args = ap.parse_args()

    text = render()
    if args.check:
        if not os.path.exists(args.out):
            print("MISSING", args.out)
            return 1
        cur = open(args.out, encoding="utf-8").read()
        if cur == text:
            print("OK table matches the expected render")
            return 0
        print("MISMATCH table was altered or is incomplete")
        return 1

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print("written", args.out)
    print("fingerprint", build()[-1])
    return 0


if __name__ == "__main__":
    sys.exit(main())
