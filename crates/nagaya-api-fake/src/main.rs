//! `nagaya-api-fake [--listen ADDR] [--state-dir DIR] [--context-tokens N] [--seal-cut-heads] [--lose-plain-heads] [--model NAME]... [--embed-model NAME]...`

use nagaya_api_fake::{Config, FakeModel, Server};

fn main() {
    let mut cfg = Config {
        addr: "127.0.0.1:8091".into(),
        ..Config::default()
    };
    let mut models = Vec::new();
    let mut embeds = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = |name: &str| args.next().unwrap_or_else(|| usage(&format!("{} needs a value", name)));
        match a.as_str() {
            "--listen" => cfg.addr = value("--listen"),
            "--state-dir" => cfg.state_dir = Some(value("--state-dir").into()),
            "--context-tokens" => {
                cfg.context_tokens = value("--context-tokens")
                    .parse()
                    .unwrap_or_else(|_| usage("--context-tokens is a number"))
            }
            "--seal-cut-heads" => cfg.seal_cut_heads = true,
            "--lose-plain-heads" => cfg.lose_plain_heads = true,
            "--model" => {
                let name = value("--model");
                models.push(FakeModel::ready(&name, models.len() as u64));
            }
            "--embed-model" => {
                let name = value("--embed-model");
                embeds.push(FakeModel::embedding(&name, embeds.len() as u64));
            }
            _ => usage(&format!("unknown argument {}", a)),
        }
    }
    if !models.is_empty() {
        cfg.models = models;
    }
    cfg.models.extend(embeds);
    let server = Server::start(cfg).unwrap_or_else(|e| usage(&e));
    println!("nagaya-api-fake listening on {}", server.url());
    loop {
        std::thread::park();
    }
}

fn usage(msg: &str) -> ! {
    eprintln!(
        "nagaya-api-fake: {}\nusage: nagaya-api-fake [--listen ADDR] [--state-dir DIR] [--context-tokens N] [--seal-cut-heads] [--lose-plain-heads] [--model NAME]... [--embed-model NAME]...\n\n  --model NAME      serve a model named NAME, ready; repeat it to serve more than one. Default: nagaya-toy-1, alias toy\n  --embed-model NAME  also serve a model named NAME that only embeds, ready\n  --seal-cut-heads  hold a cut reply's head sealed, so a continuation from it reads a rounded model state\n  --lose-plain-heads  hold no head after a reply to an unmarked message, which breaks the contract, to test a suite",
        msg
    );
    std::process::exit(2)
}
