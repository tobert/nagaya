# Cartridge and swarm demos (Inkling 2 on B70)

Three scripts drive a nagaya through its HTTP routes only (milestone 29 steps 5 and 6, `docs/lab.md` "cartridges").
They need a nagaya that serves Inkling 2 Mini on the B70 engine (`mk-inkling2-bmg`); demos 2 and 3 use two engines,
one on each card, so the members run at once. The cartridges of one card mount on the other: the identity names the
device ids of the card, not its PCI address.

| Script | What it shows |
|---|---|
| `demo_cartridges.py` | Compile a source file into a cartridge, inspect it, answer from it against the raw text, reuse it, mount it on the other card, the refusals, and the keeps. |
| `demo_swarm.py` | Two members, each with a private observation, write notes at once. A summarizer reads the notes as cartridges: their K and V rows, not their text. Controls: the notes as text, and no notes. |
| `demo_swarm_cartridges.py` | Two members each read another source file as a cartridge and write a note; the notes merge into a summarizer. Controls: the notes as text, and one context with both files. |

Each script prints its steps and writes a JSON record to `--out` (default `demo-out`). `NAGAYA_URL` names the nagaya
(default `http://127.0.0.1:8191`).

A nagaya for the demos, beside nothing else on the cards (spec 3.1: one compute client per card). Stop
`nagaya.service` first. The bootstrap config binds loopback and names its own store directory:

```toml
http_bind = "127.0.0.1:8191"
gossip_bind = "127.0.0.1:8192"
store_dir = "/srv/nagaya-demo/store"
seed_peers = []
ignore_devices = ["0000:80:00.0"]   # the display GPU of your machine
```

The profile (`<store_dir>/profile.toml`) holds one engine of the kind `mk-inkling2-bmg` on each card, named
`inkling2-mini` (device 0) and `inkling2-mini-b` (device 1), each with `slots = 4` and the `model_dir` of Inkling 2
Mini in `[engines.config]` and `[engines.family]`, plus the budgets and the `[store]` of `deploy/b70-pair/profile.toml`.
Build with `cargo build --release -p nagaya --features xe` into a separate `CARGO_TARGET_DIR`, and run the binary
with `NAGAYA_CONFIG` set to that config.

What the scripts learned (2026-11-29):

- A span of a whole message carries the template's header and end marker. Mounted inside another message, the end
  marker made the model read the span as empty. `drop_start: 2, drop_end: 1` keeps the content alone
  (`CONTENT_DROP` in `nagaya_client.py`).
- Inkling 2 reasons before it replies even with `thinking: false` (effort "none"). Give a member a budget of
  1,000 to 3,000 tokens.
