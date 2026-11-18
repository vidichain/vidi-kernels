// Copyright 2026 The VIDI Project Authors
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 -- see the LICENSE file
// shipped alongside this crate. You may not use this file except in
// compliance with the License.
extern "C" __global__ void k(double* o){ o[threadIdx.x] = rint(1.5) + (double)(1.0f/3.0f); }
