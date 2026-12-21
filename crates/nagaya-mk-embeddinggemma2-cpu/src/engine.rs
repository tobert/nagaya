//! CPU-group `Engine` and `Embedding` implementation for `google/embeddinggemma-2` (spec 3.2c, 8.1, 11.10).

use std::collections::BTreeMap;

use nagaya_abi::{
    BitClass, BitSetting, Embedding, Engine, Identity, Limits, PassError, PassErrorKind, PassOut, Segment, Tap,
};
use sha2::{Digest, Sha256};

use crate::canary::{self, OpenFailure};
use crate::kernels::{self, Bufs};
use crate::plan::limits;
use crate::safetensors::MappedSafeTensors;
use crate::spec::*;
use crate::weights::{self, Weights};

/// Hidden-state probes for oracle validation (spec 8.3).
pub struct Probes {
    /// Scaled embeddings `[n, HIDDEN]`.
    pub embed: Vec<f32>,
    /// Normed per-layer inputs `[n, LAYERS, PER_LAYER]`.
    pub ple: Vec<f32>,
    /// Residual stream after each layer: 24 vectors of `[n, HIDDEN]`.
    pub layers: Vec<Vec<f32>>,
    /// Final projected token embeddings `[n, DIMENSION]`.
    pub out: Vec<f32>,
}

/// The EmbeddingGemma 2 CPU-group engine.
pub struct EmbeddingGemma2CpuEngine {
    limits: Limits,
    identity: Identity,
    last_error: Option<String>,
    weights: Weights,
    bufs: Bufs,
    threads: usize,
    digest: String,
}

fn refused(message: String) -> PassError {
    PassError {
        kind: PassErrorKind::Refused,
        message,
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

/// Computes the same chunked BLAKE3 checkpoint digest as `nagaya-mk-embeddinggemma2-bmg`.
fn checkpoint_digest(map: &MappedSafeTensors) -> String {
    let chunks: Vec<&[u8]> = map.as_bytes().chunks(256 << 20).collect();
    let hashes: Vec<blake3::Hash> = std::thread::scope(|scope| {
        let threads: Vec<_> = chunks
            .iter()
            .map(|chunk| scope.spawn(move || blake3::hash(chunk)))
            .collect();
        threads
            .into_iter()
            .map(|t| t.join().expect("a hash thread panicked"))
            .collect()
    });
    let mut all = blake3::Hasher::new();
    for hash in hashes {
        all.update(hash.as_bytes());
    }
    format!("blake3:{}", all.finalize().to_hex())
}

impl EmbeddingGemma2CpuEngine {
    /// Opens the checkpoint with `threads` workers and verifies the startup canary against `canary::RECORDS`.
    pub fn open(config: Config, threads: u32) -> Result<Self, OpenFailure> {
        let mut engine = Self::open_unchecked(config, threads).map_err(OpenFailure::Other)?;
        let measured = engine.measure_canary().map_err(OpenFailure::Other)?;
        canary::verify(canary::RECORDS, canary::TARGET, &engine.digest, &measured).map_err(OpenFailure::Canary)?;
        engine.identity.canary_hash = measured;
        Ok(engine)
    }

    /// Opens the checkpoint with `threads` workers without checking the canary. Intended for tests that record or
    /// compare canary hashes; servers must call `open`.
    pub fn open_unchecked(config: Config, threads: u32) -> Result<Self, String> {
        let threads = threads.max(1) as usize;
        check_config(&config.model_dir)?;
        let tok_path = config.model_dir.join("tokenizer.json");
        let tokenizer = std::fs::read(&tok_path).map_err(|e| format!("cannot read {}: {e}", tok_path.display()))?;
        let tokenizer_hash = format!("sha256:{}", sha256_hex(&tokenizer));

        let map = MappedSafeTensors::open(&config.model_dir.join(WEIGHTS_FILE))?;
        let header = map.header()?;
        let weights_bytes = weights::header_weight_bytes(&header)?;
        let digest = checkpoint_digest(&map);
        let weights = weights::load(&map, &header)?;

        // Start persistent workers on the calling thread (the CPU-group thread) so they inherit its affinity mask.
        kernels::start_workers(threads);

        let mut numbers = BTreeMap::new();
        numbers.insert(
            "kernel".to_owned(),
            "nagaya-mk-embeddinggemma2-cpu:bf16-f32-8lane-nofma-v1".to_owned(),
        );
        numbers.insert("reduction".to_owned(), "8lane-pairwise-nofma".to_owned());
        numbers.insert("transcendentals".to_owned(), "libm-0.2".to_owned());
        numbers.insert("weights_dtype".to_owned(), "bf16".to_owned());

        let mut build = BTreeMap::new();
        build.insert(
            "source_sha256".to_owned(),
            env!("NAGAYA_EG2_CPU_SOURCE_SHA256").to_owned(),
        );

        let identity = Identity {
            model: MODEL.to_owned(),
            checkpoint_digest: digest.clone(),
            family: FAMILY.to_owned(),
            tokenizer_hash,
            template: String::new(),
            numbers,
            plan_table: "nagaya-mk-embeddinggemma2-cpu::bf16-f32-nofma".to_owned(),
            bit_settings: vec![BitSetting {
                name: "threads".to_owned(),
                value: threads.to_string(),
                class: BitClass::Policy,
            }],
            canary_hash: canary::record(canary::RECORDS, &digest).unwrap_or_default().to_owned(),
            build,
        };

        Ok(Self {
            limits: limits(weights_bytes, threads),
            identity,
            last_error: None,
            weights,
            bufs: Bufs::new(MAX_TOKENS),
            threads,
            digest,
        })
    }

    /// Checkpoint BLAKE3 digest used as the key into `canary::RECORDS`.
    pub fn checkpoint_digest(&self) -> &str {
        &self.digest
    }

    /// Runs the fixed canary sequences through `embed` and returns their SHA-256 hash.
    pub fn measure_canary(&mut self) -> Result<String, String> {
        let mut outputs = Vec::with_capacity(canary::LENGTHS.len());
        for i in 0..canary::LENGTHS.len() {
            let out = Embedding::embed(self, &canary::input(i)).map_err(|e| e.message)?;
            outputs.push(out);
        }
        Ok(canary::hash(&outputs))
    }

    /// Runs layer-by-layer probes for oracle comparison (spec 8.3).
    pub fn probes(&mut self, ids: &[u32]) -> Result<Probes, String> {
        if let Some(problem) = ids_problem(ids) {
            return Err(problem);
        }
        let n = ids.len();
        let nx = n * HIDDEN;
        let nple = n * LAYERS * PER_LAYER;
        let nout = n * DIMENSION;

        kernels::forward(&self.weights, &mut self.bufs, ids, 0, false, self.threads);
        let embed = self.bufs.x[..nx].to_vec();
        let ple = self.bufs.ple[..nple].to_vec();

        let mut layers = Vec::with_capacity(LAYERS);
        for l in 1..=LAYERS {
            kernels::forward(&self.weights, &mut self.bufs, ids, l, false, self.threads);
            layers.push(self.bufs.x[..nx].to_vec());
        }

        kernels::forward(&self.weights, &mut self.bufs, ids, LAYERS, true, self.threads);
        let out = self.bufs.out[..nout].to_vec();

        Ok(Probes {
            embed,
            ple,
            layers,
            out,
        })
    }

    fn fail(&mut self, error: PassError) -> PassError {
        self.last_error = Some(error.message.clone());
        error
    }
}

impl Embedding for EmbeddingGemma2CpuEngine {
    fn embedding_max_tokens(&self) -> u32 {
        MAX_TOKENS as u32
    }

    fn embedding_dimension(&self) -> u32 {
        DIMENSION as u32
    }

    fn embed(&mut self, ids: &[u32]) -> Result<Vec<f32>, PassError> {
        if let Some(problem) = ids_problem(ids) {
            return Err(self.fail(refused(format!("nothing ran: {problem}"))));
        }
        kernels::forward(&self.weights, &mut self.bufs, ids, LAYERS, true, self.threads);
        Ok(kernels::mean(&self.bufs.out[..ids.len() * DIMENSION], ids.len()))
    }
}

impl Engine for EmbeddingGemma2CpuEngine {
    fn identity(&self) -> Identity {
        self.identity.clone()
    }

    fn limits(&self) -> Limits {
        self.limits.clone()
    }

    fn pass(&mut self, _segments: &[Segment], _taps: &[Tap]) -> Result<PassOut, PassError> {
        Err(self.fail(refused("an embedding engine takes no pass; use embed".to_owned())))
    }

    fn last_error(&self) -> Option<String> {
        self.last_error.clone()
    }

    fn embedding(&mut self) -> Option<&mut dyn Embedding> {
        Some(self)
    }
}
