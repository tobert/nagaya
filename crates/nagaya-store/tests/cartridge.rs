use nagaya_store::cartridge::{Artifact, Manifest, publish};
use std::io::Read;

#[test]
fn a_cartridge_is_content_addressed_and_refuses_corrupt_or_truncated_bytes() {
    let directory = tempfile::tempdir().unwrap();
    let manifest = Manifest::new([1; 32], 3, b"source", &[11, 12], &[2], 512);
    let publish_source = || {
        publish(directory.path(), &manifest, |out| {
            out.write_all(b"native state").map_err(|error| error.to_string())
        })
        .unwrap()
    };
    let id = publish_source();
    assert_eq!(publish_source(), id);
    let mut artifact = Artifact::open(directory.path(), id).unwrap();
    assert_eq!(artifact.manifest(), &manifest);
    let mut payload = Vec::new();
    artifact.payload().unwrap().read_to_end(&mut payload).unwrap();
    assert_eq!(payload, b"native state");

    let path = directory.path().join(id.hex());
    let mut bytes = std::fs::read(&path).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 1;
    std::fs::write(&path, &bytes).unwrap();
    assert!(Artifact::open(directory.path(), id).unwrap_err().contains("digest"));
    bytes.truncate(last);
    std::fs::write(&path, bytes).unwrap();
    assert!(Artifact::open(directory.path(), id).is_err());
}

#[test]
fn source_edits_and_compilation_settings_change_the_manifest() {
    let original = Manifest::new([1; 32], 3, b"alpha", &[11, 12], &[2], 512);
    assert_ne!(original, Manifest::new([1; 32], 3, b"beta", &[11, 12], &[2], 512));
    assert_ne!(original, Manifest::new([1; 32], 3, b"alpha", &[11, 12], &[3], 512));
    assert_ne!(original, Manifest::new([1; 32], 5, b"alpha", &[11, 12], &[2], 512));
}

#[test]
fn global_storage_format_defaults_to_f32_and_changes_the_artifact_id() {
    use nagaya_store::cartridge::GlobalFormat;

    let directory = tempfile::tempdir().unwrap();
    let mut manifest = Manifest::new([1; 32], 3, b"source", &[11, 12], &[2], 512);
    let bytes = serde_json::to_value(&manifest).unwrap();
    assert!(bytes.get("global_format").is_none());
    assert_eq!(
        serde_json::from_value::<Manifest>(bytes).unwrap().global_format,
        GlobalFormat::F32
    );
    let native = publish(directory.path(), &manifest, |_| Ok(())).unwrap();
    manifest.global_format = GlobalFormat::F16;
    let fp16 = publish(directory.path(), &manifest, |_| Ok(())).unwrap();
    manifest.global_format = GlobalFormat::Bf16;
    let bf16 = publish(directory.path(), &manifest, |_| Ok(())).unwrap();
    assert_ne!(native, fp16);
    assert_ne!(fp16, bf16);
    assert_eq!(
        Artifact::open(directory.path(), bf16).unwrap().manifest().global_format,
        GlobalFormat::Bf16
    );
}
