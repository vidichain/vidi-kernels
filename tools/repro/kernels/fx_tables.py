# Copyright 2026 The VIDI Project Authors
# SPDX-License-Identifier: Apache-2.0
"""
fx_tables.py -- auto-generated, do not edit by hand.
Generator: tools/repro/gen_tables.py
Table fingerprint: c4ca085b62e6de28
Q      = 30

These integers are the kernel's only source of transcendental constants.
Anyone can rerun the generator and compare the fingerprint;
a mismatch means someone altered the table = refuse to start (fail-closed).
"""

Q = 30
TABLES_SHA256 = "c4ca085b62e6de28"

# atan(2^-k) * 2^Q ,  k = 0..31
CORDIC_ATAN = (
    843314857, 497837829, 263043837, 133525159,
    67021687, 33543516, 16775851, 8388437,
    4194283, 2097149, 1048576, 524288,
    262144, 131072, 65536, 32768,
    16384, 8192, 4096, 2048,
    1024, 512, 256, 128,
    64, 32, 16, 8,
    4, 2, 1, 0,
)

# log2(e) * 2^Q
LOG2E = 1549082005

# ln(2) * 2^Q
LN2 = 744261118

# pi * 2^Q
PI = 3373259426

# 2*pi * 2^Q
TWO_PI = 6746518852

# CORDIC gain K = prod_k 1/sqrt(1+2^-2k) , times 2^Q
CORDIC_GAIN = 652032874

# 1/sqrt(2) * 2^Q
INV_SQRT2 = 759250125
