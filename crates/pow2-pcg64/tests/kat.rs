// KAT integration: the charter G1 gate must run under `cargo test`, not only
// as a standalone binary. The bin verifies 110 vectors x 9 layers (entropy
// words / pool / generate_state u32+u64 / LE pairing / PCG64 state+inc /
// raw stream / token head / full prompt sha256); any layer mismatch exits 1.

#[test]
fn pow2_kat_g1_under_cargo_test() {
    let exe = env!("CARGO_BIN_EXE_pow2-kat");
    let out = std::process::Command::new(exe)
        .output()
        .expect("failed to spawn the pow2 kat binary");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "pow2 KAT failed (status {:?})\nstdout:\n{}\nstderr:\n{}",
        out.status.code(),
        stdout,
        stderr
    );
    assert!(
        stdout.contains("110/110 PASS"),
        "pow2 KAT did not report 110/110 PASS\nstdout:\n{}\nstderr:\n{}",
        stdout,
        stderr
    );
}
