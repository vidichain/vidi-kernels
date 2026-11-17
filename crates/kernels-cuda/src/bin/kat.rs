//! `kat` — the CUD-4 startup self-test as a standalone binary.
//!
//! Loads the cubin for this device's compute capability, runs one fixed int8
//! GEMM unit and compares it bit-exactly against the host reference. Exits
//! non-zero on any mismatch, unsupported CC, broken table or bad driver, so a
//! miner can refuse to start instead of mining wrong numbers.
//!
//! Run: cargo run --release -p kernels-cuda --bin kat

fn main() {
    match kernels_cuda::kat_gemm() {
        Ok(digest) => {
            println!("CUD-4 KAT: PASS (gemm digest {digest})");
        }
        Err(e) => {
            eprintln!("CUD-4 KAT: FAIL — {e}");
            std::process::exit(1);
        }
    }
}
