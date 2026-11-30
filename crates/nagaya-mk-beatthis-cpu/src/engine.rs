//! The Beat This! engine of the CPU group (spec 3.2c, 11.19; engine-abi "Beats").

use std::collections::{BTreeMap, HashMap};
use std::io::Read;
use std::path::{Path, PathBuf};

use nagaya_abi::{
    Beats, BitClass, BitSetting, Capability, ChainLimits, Determinism, Engine, Identity, Inputs, Lifetime, Limits,
    MandatoryTerm, MemoryLimits, PassError, PassErrorKind, PassOut, Segment, Tap, Tier,
};
use nagaya_family_beatthis::chunks::CHUNK;
use nagaya_family_beatthis::mel::MELS;
use nagaya_family_beatthis::plan::{self, Config, Plan, Task};
use nagaya_family_beatthis::weights::{self, Tensors};
use sha2::{Digest, Sha256};

/// The bound of one chunk. A whole chunk of `final0` took 0.23 to 0.31 s on 8 threads with AVX-512, and 0.64 s with
/// SSE, in a release build on `gfx1151host` (Zen 5), measured 2026-11-26 (spec 11.19).
pub const MAX_QUANTUM_MS: u32 = 10_000;

/// The host bytes of the engine on `threads` workers: the weights, the buffers of a plan of one whole chunk, and the
/// largest scratch of a task. An attention has its rows in their order of work, a table of cos and sin, and keys,
/// values and scores for each worker (`kernels::attention_scratch`). A conv has a copy of its kernel. `SMALL` holds
/// the rest.
pub fn host_bytes_for(config: &Config, threads: usize) -> u64 {
    let p = plan::build(config, CHUNK);
    let weights: usize = p.weights.iter().map(|w| w.prep.len()).sum();
    let buffers: usize = p.buffers.iter().sum();
    let scratch = p
        .tasks
        .iter()
        .map(|t| match *t {
            Task::Attention {
                a,
                b,
                along,
                heads,
                head_dim,
                ..
            } => {
                let len = match along {
                    plan::Axis::A => a,
                    plan::Axis::B => b,
                };
                let (shared, worker) = crate::kernels::attention_scratch(a * b, len, heads, head_dim);
                shared + threads.max(1) * worker
            }
            Task::Conv { cin, cout, kf, kt, .. } => cout * kf * kt * cin,
            _ => 0,
        })
        .max()
        .unwrap_or(0);
    4 * (weights + buffers + scratch) as u64 + SMALL
}

/// The bytes of the small allocations of a run: the list of the buffers and the like.
const SMALL: u64 = 4096;

/// The limits of the engine for a checkpoint of `config` on `threads` workers (`[cpu] threads`, spec 3.2c). It runs in
/// the CPU group, so it names no device. The bytes come from the thread budget alone, never from the CPUs of the
/// calling thread: the plan runs on a control thread and the open on the group thread, which the process pins to other
/// CPU sets (spec 3.2a), and the two must declare the same limits.
pub fn limits(config: &Config, threads: usize) -> Limits {
    Limits {
        capabilities: vec![Capability::Beats, Capability::Close],
        parts: Vec::new(),
        inputs: Inputs::Rows,
        devices: Vec::new(),
        stages: Vec::new(),
        max_segments: 0,
        max_pass_inputs: 0,
        max_logit_rows: 0,
        slots: Vec::new(),
        max_quantum_ms: MAX_QUANTUM_MS,
        max_long_quantum_ms: None,
        memory: MemoryLimits {
            mandatory: vec![MandatoryTerm {
                name: "weights-and-scratch".to_owned(),
                tier: Tier::Host,
                bytes: host_bytes_for(config, threads),
                lifetime: Lifetime::Engine,
                kinds: Vec::new(),
            }],
            elastic: Vec::new(),
        },
        chain: ChainLimits {
            max_depth: 0,
            delta_fraction: 0.0,
        },
        segments_exact: false,
        determinism: Determinism::Always,
        bit_dependence: Vec::new(),
        taps: Vec::new(),
        checkpoint_grain: None,
        residual_row_bytes: 0,
        control: None,
        feed: None,
        layer_loops: None,
        cycles: None,
        drafts: None,
    }
}

/// The config of a converted checkpoint from its header.
pub fn config_of(path: &Path) -> Result<Config, String> {
    let hp = weights::read_hyper_parameters(path).map_err(|e| e.to_string())?;
    Config::from_json(&hp).map_err(|e| e.to_string())
}

/// The engine: the prepared weights of a checkpoint, and a plan for each chunk length that it met.
pub struct BeatThisEngine {
    path: PathBuf,
    config: Config,
    weights: Vec<Vec<f32>>,
    plans: HashMap<usize, Plan>,
    threads: usize,
    digest: String,
    last_error: Option<String>,
}

pub use nagaya_family_beatthis::canary::OpenFailure;

impl BeatThisEngine {
    /// Read and prepare the checkpoint at `path`, run with `threads` threads, and check the canary against its record
    /// (`crate::canary`). A checkpoint with no record, or other bits, does not open.
    pub fn open(path: &Path, threads: u32) -> Result<Self, OpenFailure> {
        let mut engine = Self::open_unchecked(path, threads).map_err(OpenFailure::Other)?;
        let measured = engine.measure_canary().map_err(OpenFailure::Other)?;
        nagaya_family_beatthis::canary::verify(crate::canary::TABLE, crate::canary::TARGET, &engine.digest, &measured)
            .map_err(OpenFailure::Canary)?;
        Ok(engine)
    }

    /// The SHA-256 of the weights file, as the key of the canary records.
    pub fn checkpoint_digest(&self) -> &str {
        &self.digest
    }

    /// Run the canary chunks through the engine and give their hash.
    pub fn measure_canary(&mut self) -> Result<String, String> {
        use nagaya_family_beatthis::canary;
        let mut outs = Vec::with_capacity(canary::FRAMES.len());
        for (i, &frames) in canary::FRAMES.iter().enumerate() {
            let out = Beats::beats(self, &canary::input(i), frames as u32).map_err(|e| e.message)?;
            outs.push(out);
        }
        Ok(canary::hash(&outs))
    }

    /// Read and prepare the checkpoint at `path`, and run with `threads` threads, with no canary. Only the tests that
    /// measure a record use it; a server opens with `open`.
    pub fn open_unchecked(path: &Path, threads: u32) -> Result<Self, String> {
        let mut bytes = Vec::new();
        std::fs::File::open(path)
            .and_then(|mut f| f.read_to_end(&mut bytes))
            .map_err(|e| format!("cannot read the weights {}: {e}", path.display()))?;
        let hp = Tensors::hyper_parameters(&bytes).map_err(|e| e.to_string())?;
        let config = Config::from_json(&hp).map_err(|e| e.to_string())?;
        let tensors = Tensors::parse(&bytes).map_err(|e| e.to_string())?;
        let weights = weights::prepare(&plan::build(&config, CHUNK).weights, &tensors).map_err(|e| e.to_string())?;
        let digest = format!("sha256:{:x}", Sha256::digest(&bytes));
        // The workers of the kernels start here, on the thread of the open (the group thread), and get its mask.
        crate::kernels::start_workers(threads.max(1) as usize);
        Ok(Self {
            path: path.to_owned(),
            config,
            weights,
            plans: HashMap::new(),
            threads: threads.max(1) as usize,
            digest,
            last_error: None,
        })
    }

    fn refuse(&mut self, message: String) -> PassError {
        self.last_error = Some(message.clone());
        PassError {
            kind: PassErrorKind::Refused,
            message,
        }
    }
}

impl Beats for BeatThisEngine {
    fn beats_max_frames(&self) -> u32 {
        CHUNK as u32
    }

    fn beats(&mut self, rows: &[f32], frames: u32) -> Result<Vec<f32>, PassError> {
        let t = frames as usize;
        if t == 0 || t > CHUNK {
            return Err(self.refuse(format!(
                "nothing ran: a chunk has {t} frames, and the engine takes 1 to {CHUNK}"
            )));
        }
        if rows.len() != t * MELS {
            return Err(self.refuse(format!(
                "nothing ran: {t} frames need {} log-mel values, and the call has {}",
                t * MELS,
                rows.len()
            )));
        }
        let config = self.config;
        let p = self.plans.entry(t).or_insert_with(|| plan::build(&config, t));
        // A plan of each length has the weights of every other, in the same order (plan::build).
        Ok(crate::run(p, &self.weights, rows, self.threads, |_, _| {}))
    }
}

impl Engine for BeatThisEngine {
    fn identity(&self) -> Identity {
        let mut numbers = BTreeMap::new();
        for (k, v) in [
            ("stem_dim", self.config.stem_dim),
            ("transformer_dim", self.config.transformer_dim),
            ("n_layers", self.config.n_layers),
            ("head_dim", self.config.head_dim),
            ("ff_mult", self.config.ff_mult),
        ] {
            numbers.insert(k.to_owned(), v.to_string());
        }
        // The canary holds the bits (spec 8.1), so the build facts stay out of the digest (12.1).
        let mut build = BTreeMap::new();
        build.insert(
            "source_sha256".to_owned(),
            env!("NAGAYA_BEATTHIS_SOURCE_SHA256").to_owned(),
        );
        Identity {
            model: self
                .path
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default(),
            family: "beatthis".to_owned(),
            checkpoint_digest: self.digest.clone(),
            tokenizer_hash: String::new(),
            template: "logmel:22050:1024:441:128".to_owned(),
            numbers,
            plan_table: "nagaya-family-beatthis::plan".to_owned(),
            bit_settings: vec![BitSetting {
                name: "threads".to_owned(),
                value: self.threads.to_string(),
                class: BitClass::Policy,
            }],
            canary_hash: nagaya_family_beatthis::canary::record(crate::canary::TABLE, &self.digest)
                .unwrap_or_default()
                .to_owned(),
            build,
        }
    }

    fn limits(&self) -> Limits {
        limits(&self.config, self.threads)
    }

    /// A beats engine takes no pass (engine-abi "Beats").
    fn pass(&mut self, _segments: &[Segment], _taps: &[Tap]) -> Result<PassOut, PassError> {
        Err(self.refuse("a beats engine takes no pass; use beats".to_owned()))
    }

    fn last_error(&self) -> Option<String> {
        self.last_error.clone()
    }

    fn beats(&mut self) -> Option<&mut dyn Beats> {
        Some(self)
    }
}
