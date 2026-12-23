//! Wire types for `/v1/nagaya/*` extension routes.
//!
//! Shapes match the handlers in `crates/nagaya/src/http/` (`extensions`, `beats`, `loads`,
//! `devices`, `cluster`, `lab`, `compose`). Request structs keep `#[serde(deny_unknown_fields)]`
//! where the existing handlers enforce it.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::context::Context;
use crate::decision::Signals;
use crate::identity::Class;

// --- Text extensions: render, tokenize, detokenize ---

/// The body of `POST /v1/nagaya/render`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RenderRequest {
    pub model: String,
    pub context: Context,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generation_prompt: Option<bool>,
}

/// Token boundary of one rendered message.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Boundary {
    pub message: usize,
    pub tokens: usize,
}

/// The response to `POST /v1/nagaya/render`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rendered {
    pub model: String,
    pub template: String,
    pub text: String,
    pub tokens: Vec<u32>,
    pub n_tokens: usize,
    pub end: usize,
    pub boundaries: Vec<Boundary>,
    pub signals: Signals,
}

/// The body of `POST /v1/nagaya/tokenize`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TokenizeRequest {
    pub model: String,
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub special: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pieces: Option<bool>,
}

/// The response to `POST /v1/nagaya/tokenize`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tokenized {
    pub model: String,
    pub tokens: Vec<u32>,
    pub n_tokens: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pieces: Option<Vec<String>>,
}

/// The body of `POST /v1/nagaya/detokenize`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DetokenizeRequest {
    pub model: String,
    /// An array of unsigned 32-bit integers. Handlers validate elements so bad IDs name `tokens`.
    pub tokens: Value,
}

/// The response to `POST /v1/nagaya/detokenize`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Detokenized {
    pub model: String,
    pub text: String,
}

// --- Beat analysis ---

/// The body of `POST /v1/nagaya/analysis/beats`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BeatsRequest {
    pub model: String,
    pub audio: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub class: Option<Class>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub priority: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
    #[serde(default)]
    pub logits: bool,
}

/// Framewise beat and downbeat logits returned when `logits: true`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BeatsLogits {
    pub beat: Vec<f32>,
    pub downbeat: Vec<f32>,
}

/// Execution counts reported by `POST /v1/nagaya/analysis/beats`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BeatsUsage {
    pub chunks: usize,
    pub ms: u64,
}

/// The response to `POST /v1/nagaya/analysis/beats`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BeatsReply {
    pub model: String,
    pub beats: Vec<f64>,
    pub downbeats: Vec<f64>,
    pub frames: usize,
    pub fps: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logits: Option<BeatsLogits>,
    pub usage: BeatsUsage,
}

// --- Engine loads and device status ---

/// The body of `POST /v1/nagaya/engines/{name}/load`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoadBody {
    #[serde(default)]
    pub unload: Vec<String>,
}

/// A long pass running on a device (`docs/spec.md` 7.4).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LongPass {
    pub group: usize,
    pub devices: Vec<u32>,
    pub bound_ms: u32,
    pub elapsed_ms: u64,
    pub overdue: bool,
}

/// The response to `GET /v1/nagaya/devices/{id}/busy`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceBusy {
    pub device: u32,
    pub long_pass: Option<LongPass>,
}

// --- Cluster view ---

/// The response to `GET /v1/nagaya/cluster`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClusterReply {
    pub node: String,
    pub nodes: Vec<ClusterNode>,
    pub dead: Vec<String>,
}

/// One live node entry inside [`ClusterReply`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClusterNode {
    pub name: String,
    pub id: String,
    #[serde(rename = "self")]
    pub is_self: bool,
    pub gossip: String,
    pub http: Value,
    pub engines: Vec<ClusterEngine>,
    pub conflicts: ClusterConflicts,
    pub refused: Value,
}

/// One engine summary advertised by a live cluster node.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClusterEngine {
    pub name: String,
    pub state: Value,
    pub models: Vec<Value>,
}

/// Conflict announcements advertised by a live cluster node.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClusterConflicts {
    pub name: Value,
    pub models: Vec<Value>,
}

// --- Lab routes: project, compose, cartridge export ---

/// The body of `POST /v1/nagaya/lab/project`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectRequest {
    pub model: String,
    pub vector: Value,
    pub through: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layers: Option<Vec<u32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u64>,
}

/// The response to `POST /v1/nagaya/lab/project`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Projected {
    pub model: String,
    pub through: String,
    pub layers: Vec<ProjectedLayer>,
}

/// One layer projection inside [`Projected`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProjectedLayer {
    /// The layer of the vector, or `None` for a list with no `layers`.
    pub layer: Option<u32>,
    pub up: Vec<ProjectedScored>,
    pub down: Vec<ProjectedScored>,
    pub end: Vec<ProjectedRanked>,
}

/// One scored token from a projection.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProjectedScored {
    pub id: u32,
    pub token: Option<String>,
    pub score: f32,
}

/// One ranked token from a projection.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProjectedRanked {
    pub id: u32,
    pub token: Option<String>,
    pub score: f32,
    pub rank: usize,
}

/// The body of `POST /v1/nagaya/lab/compose`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComposeRequest {
    pub model: String,
    pub parts: Vec<Value>,
}

/// The response to `POST /v1/nagaya/lab/compose`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Composed {
    pub model: String,
    pub vector: String,
    pub layers: Vec<u32>,
    /// The norm of each layer of the result, keyed by its layer number in decimal.
    pub norms: BTreeMap<String, f64>,
    /// The token IDs of each text of each `words` part, in part order.
    pub words: Vec<ComposedWord>,
}

/// Tokenized word entry reported by [`Composed`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComposedWord {
    pub text: String,
    pub ids: Vec<u32>,
}

/// The body of `POST /v1/nagaya/lab/cartridges`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CartridgeExportRequest {
    pub model: String,
    pub snapshot: String,
    pub after: String,
    #[serde(default)]
    pub drop_start: u64,
    #[serde(default)]
    pub drop_end: u64,
}

/// The response to `POST /v1/nagaya/lab/cartridges`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CartridgeExported {
    pub id: String,
    pub source_digest: String,
    pub from: u64,
    pub to: u64,
    pub tokens: u64,
    pub bytes: u64,
    pub created: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn text_and_beats_types_round_trip() {
        let tok_req = json!({"model": "gemma-4", "text": "hello", "special": true, "pieces": true});
        let parsed: TokenizeRequest = serde_json::from_value(tok_req.clone()).unwrap();
        assert_eq!(serde_json::to_value(&parsed).unwrap(), tok_req);

        let beats_val = json!({
            "model": "beat-this",
            "beats": [0.5, 1.0],
            "downbeats": [0.5],
            "frames": 100,
            "fps": 50,
            "usage": {"chunks": 1, "ms": 42}
        });
        let reply: BeatsReply = serde_json::from_value(beats_val.clone()).unwrap();
        assert_eq!(serde_json::to_value(&reply).unwrap(), beats_val);
    }

    #[test]
    fn load_device_and_cluster_types_round_trip() {
        let load: LoadBody = serde_json::from_value(json!({})).unwrap();
        assert!(load.unload.is_empty());
        assert!(serde_json::from_value::<LoadBody>(json!({"extra": 1})).is_err());

        let busy_val = json!({
            "device": 1,
            "long_pass": {
                "group": 0,
                "devices": [1],
                "bound_ms": 5000,
                "elapsed_ms": 120,
                "overdue": false
            }
        });
        let busy: DeviceBusy = serde_json::from_value(busy_val.clone()).unwrap();
        assert_eq!(serde_json::to_value(&busy).unwrap(), busy_val);

        let cluster_val = json!({
            "node": "node-a",
            "nodes": [{
                "name": "node-a",
                "id": "node-a:1:192.0.2.1:7777",
                "self": true,
                "gossip": "192.0.2.1:7777",
                "http": "http://192.0.2.1:8080",
                "engines": [{"name": "e0", "state": "ready", "models": ["m0"]}],
                "conflicts": {"name": null, "models": []},
                "refused": null
            }],
            "dead": []
        });
        let cluster: ClusterReply = serde_json::from_value(cluster_val.clone()).unwrap();
        assert_eq!(serde_json::to_value(&cluster).unwrap(), cluster_val);
    }

    #[test]
    fn lab_types_round_trip() {
        let export_req: CartridgeExportRequest = serde_json::from_value(json!({
            "model": "gemma-4",
            "snapshot": "blake3:0000000000000000000000000000000000000000000000000000000000000000",
            "after": "blake3:1111111111111111111111111111111111111111111111111111111111111111"
        }))
        .unwrap();
        assert_eq!((export_req.drop_start, export_req.drop_end), (0, 0));

        let exported_val = json!({
            "id": "blake3:2222222222222222222222222222222222222222222222222222222222222222",
            "source_digest": "blake3:3333333333333333333333333333333333333333333333333333333333333333",
            "from": 10,
            "to": 50,
            "tokens": 40,
            "bytes": 4096,
            "created": true
        });
        let exported: CartridgeExported = serde_json::from_value(exported_val.clone()).unwrap();
        assert_eq!(serde_json::to_value(&exported).unwrap(), exported_val);

        let composed_val = json!({
            "model": "lfm3",
            "vector": "blake3:4444444444444444444444444444444444444444444444444444444444444444",
            "layers": [4],
            "norms": {"4": 1.0},
            "words": [{"text": "calm", "ids": [12]}]
        });
        let composed: Composed = serde_json::from_value(composed_val.clone()).unwrap();
        assert_eq!(serde_json::to_value(&composed).unwrap(), composed_val);
    }
}
