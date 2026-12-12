// Single-source pins for the WGSL shader literals copied into each bin.
//
// record: main.rs pins are ALSO asserted at recon startup (PINNED_MAINRS_FP /
// PINNED_SHADER_FP); the bins used to carry unpinned local copies, so a shader
// edit could land in one bin only. Any intentional shader change must update
// this table (and the recon pins) in the same commit — otherwise this test
// fails closed at review time.

use sha2::{Digest, Sha256};

fn sha16(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize()[..8].iter().map(|b| format!("{b:02x}")).collect()
}

fn extract_literal(src: &str, anchor: &str) -> String {
    let i = src.find(anchor).expect("anchor") + anchor.len();
    let j = src[i..].find("\"#;").expect("terminator") + i;
    src[i..j].to_string()
}

fn shader_fp(path: &str) -> String {
    let src = std::fs::read_to_string(path).expect("read source");
    let common = extract_literal(&src, "const COMMON: &str = r#\"");
    let shaders = extract_literal(&src, "const SHADERS: &str = r#\"");
    sha16(format!("{common}{shaders}").as_bytes())
}

#[test]
fn shader_sources_are_pinned() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/src");
    let cases = [
        (format!("{root}/main.rs"), "c7fc50c8ce5433b8"),
        (format!("{root}/bin/mine_8b.rs"), "361d59584e6581ab"),
        (format!("{root}/bin/mine_14b.rs"), "361d59584e6581ab"),
        (format!("{root}/bin/decode_8b.rs"), "8a5a71cb5d47d34e"),
        (format!("{root}/bin/decode_14b.rs"), "8a5a71cb5d47d34e"),
    ];
    for (path, want) in cases {
        assert_eq!(
            shader_fp(&path), want,
            "{path}: shader literal drifted — update this pin, the recon pins, and regenerate mine_8b_net in the same commit"
        );
    }
}

#[test]
fn kr3_embed_guard_is_present_everywhere() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/src");
    for name in ["main.rs", "bin/mine_8b.rs", "bin/mine_14b.rs", "bin/decode_8b.rs", "bin/decode_14b.rs"] {
        let src = std::fs::read_to_string(format!("{root}/{name}")).expect("read");
        assert!(
            src.contains("arrayLength(&ew8)) { return; }"),
            "{name}: KR-3 embed token-id guard missing"
        );
    }
}
