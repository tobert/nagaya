//! `Qwen4Config::parse` reads `QWEN4_KV_F16` from the process environment. This binary holds one test, so it can set
//! the variable without a race against other tests. Runs with no GPU and no ROCm toolchain.

use nagaya::qwen4::Qwen4Config;
use nagaya_mk_qwen4_gfx1151::KvFormat;

fn set(value: Option<&str>) {
    // SAFETY: this test binary has one test and the test has one thread, so no other thread reads the environment.
    unsafe {
        match value {
            Some(v) => std::env::set_var("QWEN4_KV_F16", v),
            None => std::env::remove_var("QWEN4_KV_F16"),
        }
    }
}

#[test]
fn config_follows_qwen4_kv_f16_of_the_process() {
    let empty = toml::Table::new();
    set(None);
    assert_eq!(Qwen4Config::parse(&empty).unwrap().kv, KvFormat::F32);
    set(Some("0"));
    assert_eq!(Qwen4Config::parse(&empty).unwrap().kv, KvFormat::F32);
    set(Some("1"));
    assert_eq!(Qwen4Config::parse(&empty).unwrap().kv, KvFormat::F16);
    set(Some("yes"));
    let error = Qwen4Config::parse(&empty).unwrap_err();
    assert!(error.message.contains("QWEN4_KV_F16=yes"), "{}", error.message);
    set(None);
}
