//! kernels-cuda — full 0.6B prefill prototype runner (the C6 P2 pass line).
//! The implementation lives in the crate library; this binary only starts it.
//!
//! Run: cargo run --release -p kernels-cuda          (P2_TRACE=1 prints per-stage hashes)
//! Bench: P3_BENCH=1 times after the correctness gate PASSes

fn main() {
    kernels_cuda::run_prototype();
}
