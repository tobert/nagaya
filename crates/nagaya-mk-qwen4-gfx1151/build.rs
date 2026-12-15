//! Build the Qwen4 HIP engine from `hip/` into `libqwen4engine.a` under feature `hip`.
//!
//! Also generates `OUT_DIR/stage_layout.rs` from `hip/src/engine/stage_layout.def` on every build so
//! Rust stage layout checks run even without `hip`.

use std::path::{Path, PathBuf};
use std::process::Command;

const ROCM: &str = "/opt/rocm";
const OFFLOAD_ARCH: &str = "--offload-arch=gfx1151";
const COMMON: &[&str] = &["-O2", "-g", "-DNDEBUG", "-std=gnu++20"];
const WARNINGS_AND_FLOATS: &[&str] = &[
    "-fPIC",
    "-Wall",
    "-Wextra",
    "-Wno-unused-parameter",
    "-ffp-contract=off",
    "-fno-fast-math",
];
const HIP_DEFINES: &[&str] = &["-DUSE_PROF_API=1", "-D__HIP_PLATFORM_AMD__=1", "-D__HIP_ROCclr__=1"];

const ENGINE_UNITS: &[&str] = &[
    "engine.hip",
    "mega.hip",
    "extern.hip",
    "round.hip",
    "control.hip",
    "vision.hip",
    "argmax.hip",
    "fp8check.hip",
    "int8check.hip",
    "kvcheck.hip",
];
const OBJECT_TO_STDOUT: &[&str] = &["-o", "-"];

struct Unit {
    source: PathBuf,
    object: PathBuf,
    arguments: Vec<String>,
}

fn compiler() -> PathBuf {
    Path::new(ROCM).join("llvm").join("bin").join("clang++")
}

fn strings(flags: &[&str]) -> Vec<String> {
    flags.iter().map(|flag| (*flag).to_owned()).collect()
}

fn include(directory: &Path) -> String {
    format!("-I{}", directory.display())
}

fn engine_unit(src: &Path, out: &Path, name: &str) -> Unit {
    let mut arguments = strings(HIP_DEFINES);
    arguments.push("-Dqwen4engine_EXPORTS".to_owned());
    for directory in ["engine", "ops", "rt"] {
        arguments.push(include(&src.join(directory)));
    }
    arguments.extend(strings(COMMON));
    arguments.push(OFFLOAD_ARCH.to_owned());
    arguments.extend(strings(WARNINGS_AND_FLOATS));
    arguments.push("-O3".to_owned());
    hip_tail(
        src.join("engine").join(name),
        out.join(format!("engine.{name}.o")),
        arguments,
    )
}

fn rt_unit(src: &Path, out: &Path) -> Unit {
    let mut arguments = strings(HIP_DEFINES);
    arguments.push(include(&src.join("rt")));
    arguments.extend(strings(COMMON));
    arguments.push(OFFLOAD_ARCH.to_owned());
    arguments.extend(strings(WARNINGS_AND_FLOATS));
    hip_tail(src.join("rt").join("rt.cpp"), out.join("rt.rt.cpp.o"), arguments)
}

fn hip_tail(source: PathBuf, object: PathBuf, mut arguments: Vec<String>) -> Unit {
    arguments.extend(strings(OBJECT_TO_STDOUT));
    arguments.extend(strings(&["-x", "hip", "-c"]));
    arguments.push(source.display().to_string());
    Unit {
        source,
        object,
        arguments,
    }
}

fn units(src: &Path, out: &Path) -> Vec<Unit> {
    let mut units: Vec<Unit> = ENGINE_UNITS.iter().map(|name| engine_unit(src, out, name)).collect();
    units.push(rt_unit(src, out));
    units
}

fn run(program: &Path, arguments: &[String], directory: &Path, what: &str) -> Vec<u8> {
    let output = Command::new(program)
        .args(arguments)
        .current_dir(directory)
        .output()
        .unwrap_or_else(|error| panic!("{what}: cannot run {}: {error}", program.display()));
    if !output.status.success() {
        panic!(
            "{what} failed with {}:\n{} {}\n{}",
            output.status,
            program.display(),
            arguments.join(" "),
            String::from_utf8_lossy(&output.stderr)
        );
    }
    output.stdout
}

fn first_line(bytes: &[u8], what: &str) -> String {
    let text = String::from_utf8_lossy(bytes);
    let line = text.lines().next().unwrap_or_default().trim().to_owned();
    assert!(!line.is_empty(), "{what} printed no version");
    line
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=hip");
    let manifest = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"));
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    stage_layout(&manifest, &out);
    if std::env::var_os("CARGO_FEATURE_HIP").is_none() {
        return;
    }
    let src = manifest.join("hip").join("src");
    let rocm = Path::new(ROCM);
    let compiler = compiler();
    let archiver = rocm.join("llvm").join("bin").join("llvm-ar");
    let hipconfig = rocm.join("bin").join("hipconfig");
    for tool in [&compiler, &archiver, &hipconfig] {
        assert!(
            tool.is_file(),
            "the feature hip needs {}; install ROCm at {ROCM}, or build without the feature hip",
            tool.display()
        );
    }

    let units = units(&src, &out);
    for unit in &units {
        assert!(
            unit.source.is_file(),
            "the source file {} is missing; restore it from the repository",
            unit.source.display()
        );
    }
    std::thread::scope(|scope| {
        for unit in &units {
            let compiler = &compiler;
            let manifest = &manifest;
            scope.spawn(move || {
                let what = format!("the compile of {}", unit.source.display());
                let object = run(compiler, &unit.arguments, manifest, &what);
                assert!(!object.is_empty(), "{what} wrote no object");
                std::fs::write(&unit.object, object)
                    .unwrap_or_else(|error| panic!("write {}: {error}", unit.object.display()));
            });
        }
    });

    let library = out.join("libqwen4engine.a");
    if library.exists() {
        std::fs::remove_file(&library).unwrap_or_else(|error| panic!("remove {}: {error}", library.display()));
    }
    let mut arguments = vec!["crs".to_owned(), library.display().to_string()];
    arguments.extend(units.iter().map(|unit| unit.object.display().to_string()));
    run(&archiver, &arguments, &out, "the archive of libqwen4engine.a");

    let bytes = std::fs::read(&library).unwrap_or_else(|error| panic!("read {}: {error}", library.display()));
    let sha256 = sha2_hex(&bytes);
    let compiler_version = first_line(
        &run(&compiler, &["--version".to_owned()], &out, "clang++ --version"),
        "clang++",
    );
    let hipconfig = rocm.join("bin").join("hipconfig");
    let hip_version = first_line(
        &run(&hipconfig, &["--version".to_owned()], &out, "hipconfig --version"),
        "hipconfig",
    );
    println!("cargo:rustc-env=QWEN4_BUILD_SHA256={sha256}");
    println!("cargo:rustc-env=QWEN4_BUILD_COMPILER={compiler_version}");
    println!("cargo:rustc-env=QWEN4_BUILD_HIP={hip_version}");

    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static:+whole-archive=qwen4engine");
    println!("cargo:rustc-link-search=native={}", rocm.join("lib").display());
    println!("cargo:rustc-link-lib=dylib=amdhip64");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}

fn stage_layout(manifest: &Path, out: &Path) {
    let def = manifest.join("hip").join("src").join("engine").join("stage_layout.def");
    let text = std::fs::read_to_string(&def).unwrap_or_else(|error| panic!("read {}: {error}", def.display()));
    let mut rust = String::from("// Made by build.rs from hip/src/engine/stage_layout.def. Do not edit.\n");
    for (index, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with("//") {
            continue;
        }
        let what = || format!("{}:{}: {line}", def.display(), index + 1);
        let (kind, rest) = line.split_once('(').unwrap_or_else(|| panic!("{}: no '('", what()));
        let arguments: Vec<&str> = rest
            .strip_suffix(')')
            .unwrap_or_else(|| panic!("{}: no ')' at the end", what()))
            .split(',')
            .map(str::trim)
            .collect();
        let field = |name: &str| {
            if name == "type" {
                "r#type".to_owned()
            } else {
                name.to_owned()
            }
        };
        match (kind, arguments.as_slice()) {
            ("STAGE_SIZE", [ty, bytes]) => rust.push_str(&format!(
                "const _: () = assert!(core::mem::size_of::<{ty}>() == {bytes}, \"{ty}: size\");\n"
            )),
            ("STAGE_FIELD", [ty, name, offset]) => rust.push_str(&format!(
                "const _: () = assert!(core::mem::offset_of!({ty}, {}) == {offset}, \"{ty}::{name}: offset\");\n",
                field(name)
            )),
            ("STAGE_UNION", [ty, name, mirror, offset]) => rust.push_str(&format!(
                "const _: () = assert!(core::mem::offset_of!({ty}, {mirror}) == {offset}, \"{ty}::{name}: offset\");\n"
            )),
            ("STAGE_CONST", [cxx, name, value]) => rust.push_str(&format!(
                "/// `{cxx}` of the engine.\npub(crate) const {name}: u32 = {value};\n"
            )),
            _ => panic!("{}: not a layout line", what()),
        }
    }
    let path = out.join("stage_layout.rs");
    std::fs::write(&path, rust).unwrap_or_else(|error| panic!("write {}: {error}", path.display()));
}

fn sha2_hex(bytes: &[u8]) -> String {
    use sha2::Digest;
    sha2::Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}
