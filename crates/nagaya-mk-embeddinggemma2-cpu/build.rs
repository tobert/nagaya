//! Source fingerprint for the CPU engine's `build` identity metadata (spec 8.1, 12.1).
//! The canary guards the actual numerical bits, so this fingerprint stays out of the identity digest.

use std::path::Path;

use sha2::{Digest, Sha256};

fn add(dir: &Path, hasher: &mut Sha256) {
    let mut files: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
    files.sort();
    for f in files {
        if f.is_dir() {
            add(&f, hasher);
        } else if f.extension().is_some_and(|e| e == "rs") {
            println!("cargo:rerun-if-changed={}", f.display());
            hasher.update(f.file_name().unwrap().to_string_lossy().as_bytes());
            hasher.update(std::fs::read(&f).unwrap());
        }
    }
}

fn main() {
    let mut h = Sha256::new();
    add(Path::new("src"), &mut h);
    println!("cargo:rustc-env=NAGAYA_EG2_CPU_SOURCE_SHA256={:x}", h.finalize());
}
