//! Pure unit tests for summarize schema validation, context flattening, chunking, and `rendition_id`.

use gogi_proto::context::Context;
use gogi_proto::identity::{Capability, Class, Media, ModelLimits, ModelStatus, ServedModel};
use gogi_proto::layer_loop::{LayerLoops, Loop as LayerLoop};
use gogi_proto::message::{Content, Message, Part, Role, ToolCall};
use nagaya_council::summarize::{
    ChunkItem, DEFAULT_LFM3_LOOP, DEFAULT_TIMEOUT_MS, FlatPart, LoopSpec, MAX_CHUNK_TOKENS, MAX_FOCUS_BYTES,
    MAX_INPUTS, MAX_WINDOW_S, MIN_WINDOW_S, PROMPT_SCHEMA_VERSION, RenditionInput, RenditionSpec, SINGLE_PASS_HEADROOM,
    SummarizeInput, SummarizeReply, SummarizeRequest, SummarizeShape, SummarizeUsage, chunk_budget,
    derive_rendition_id, fits_single_pass, flatten_context, is_text_object_mime, plan_chunks, read_text_object,
    split_text_paragraphs, validate_request,
};
use serde_json::{Map, json};

fn valid_id(ch: char) -> String {
    format!("blake3:{}", std::iter::repeat_n(ch, 64).collect::<String>())
}

fn lfm3_omni() -> ServedModel {
    ServedModel {
        model: "lfm3-omni".into(),
        aliases: vec![],
        status: ModelStatus::Ready,
        weight_hash: "w".into(),
        tokenizer_hash: "t".into(),
        template: "p".into(),
        engine: "e".into(),
        device: None,
        text_stop: None,
        limits: ModelLimits {
            context_tokens: 32_768,
            decision_context_tokens: 4_096,
            snapshot_bytes: 1_024,
            contexts_per_decision: 4,
            default_timeout_ms: 30_000,
            text_tokens: Some(512),
            control_vector_contexts: None,
            replies_per_generation: Some(4),
        },
        capabilities: vec![
            Capability::Reads,
            Capability::Generate,
            Capability::Describe,
            Capability::LayerLoops,
        ],
        media: Some(Media {
            inputs: vec![
                "image/png".into(),
                "image/jpeg".into(),
                "audio/wav".into(),
                "video/mp4".into(),
            ],
            outputs: vec!["audio/wav".into()],
            text_replies: true,
        }),
        embeddings: None,
        layer_loops: Some(LayerLoops {
            layers: 24,
            bounds: vec![2, 6, 10, 14, 18, 22],
            count: 4,
            extra_runs: 16,
        }),
        cycles: None,
    }
}

fn text_only_model() -> ServedModel {
    let mut m = lfm3_omni();
    m.model = "plain".into();
    m.capabilities.retain(|c| *c != Capability::LayerLoops);
    m.layer_loops = None;
    m.media = None;
    m
}

fn base_request() -> SummarizeRequest {
    SummarizeRequest {
        model: "lfm3-omni".into(),
        inputs: vec![SummarizeInput::Text {
            text: "hello".into(),
            label: None,
        }],
        shape: SummarizeShape::Bullets,
        focus: None,
        max_tokens: None,
        window_s: None,
        beats: None,
        layer_loop: None,
        cite: false,
        audio_out: false,
        keep_record: false,
        class: None,
        priority: None,
        timeout_ms: None,
    }
}

#[test]
fn shape_defaults_and_serde_roundtrip() {
    assert_eq!(SummarizeShape::Brief.default_max_tokens(), 160);
    assert_eq!(SummarizeShape::Bullets.default_max_tokens(), 384);
    assert_eq!(SummarizeShape::Sections.default_max_tokens(), 512);
    assert_eq!(SummarizeShape::default(), SummarizeShape::Bullets);

    let req: SummarizeRequest = serde_json::from_value(json!({
        "model": "lfm3-omni",
        "inputs": [{"type": "text", "text": "notes", "label": "l1"}],
        "loop": true
    }))
    .unwrap();
    assert_eq!(req.layer_loop, Some(LoopSpec::Bool(true)));
    assert_eq!(req.shape, SummarizeShape::Bullets);

    let explicit: SummarizeRequest = serde_json::from_value(json!({
        "model": "lfm3-omni",
        "inputs": [{"type": "text", "text": "notes"}],
        "loop": {"start": 6, "end": 10, "count": 2}
    }))
    .unwrap();
    assert_eq!(
        explicit.layer_loop,
        Some(LoopSpec::Explicit {
            start: 6,
            end: 10,
            count: 2
        })
    );

    assert!(
        serde_json::from_value::<SummarizeRequest>(json!({
            "model": "lfm3-omni",
            "inputs": [{"type": "text", "text": "notes"}],
            "unknown": 1
        }))
        .is_err()
    );

    let reply = SummarizeReply {
        model: "lfm3-omni".into(),
        rendition_id: valid_id('a'),
        shape: SummarizeShape::Brief,
        summary: "ok".into(),
        sections: None,
        claims: None,
        audio: None,
        record_id: None,
        usage: SummarizeUsage {
            windows: 1,
            chunks: 1,
            prompt_tokens: 10,
            completion_tokens: 2,
            ms: 5,
        },
    };
    let v = serde_json::to_value(&reply).unwrap();
    for omitted in ["sections", "claims", "audio", "record_id"] {
        assert!(v.get(omitted).is_none(), "{omitted} should be omitted");
    }
}

#[test]
fn validate_request_enforces_all_contract_rules() {
    let model = lfm3_omni();
    let v = validate_request(&base_request(), &model).unwrap();
    assert_eq!(v.max_tokens, 384);
    assert_eq!(v.resolved_loop, None);
    assert_eq!(v.class, Class::Batch);
    assert_eq!(v.timeout_ms, DEFAULT_TIMEOUT_MS);

    // Empty and > 64 inputs.
    let mut r = base_request();
    r.inputs.clear();
    assert_eq!(
        validate_request(&r, &model).unwrap_err().param.as_deref(),
        Some("inputs")
    );
    r.inputs = vec![
        SummarizeInput::Text {
            text: "a".into(),
            label: None
        };
        MAX_INPUTS + 1
    ];
    assert_eq!(
        validate_request(&r, &model).unwrap_err().param.as_deref(),
        Some("inputs")
    );

    // Invalid content id and mime.
    let mut r = base_request();
    r.inputs = vec![
        SummarizeInput::Text {
            text: "a".into(),
            label: None,
        },
        SummarizeInput::Object {
            id: "bad".into(),
            mime: "image/png".into(),
            label: None,
        },
    ];
    assert_eq!(
        validate_request(&r, &model).unwrap_err().param.as_deref(),
        Some("inputs[1].id")
    );
    r.inputs = vec![SummarizeInput::Object {
        id: valid_id('b'),
        mime: "application/pdf".into(),
        label: None,
    }];
    assert_eq!(
        validate_request(&r, &model).unwrap_err().param.as_deref(),
        Some("inputs[0].mime")
    );
    // Text object mimes allowed even without media.inputs.
    r.inputs = vec![SummarizeInput::Object {
        id: valid_id('b'),
        mime: "text/markdown".into(),
        label: None,
    }];
    assert!(validate_request(&r, &text_only_model()).is_ok());
    assert!(is_text_object_mime("text/plain"));
    assert!(is_text_object_mime("text/markdown"));
    assert!(is_text_object_mime("application/json"));
    assert!(!is_text_object_mime("audio/wav"));

    // Invalid context id.
    r.inputs = vec![SummarizeInput::Context {
        id: "blake3:12".into(),
        label: None,
    }];
    assert_eq!(
        validate_request(&r, &model).unwrap_err().param.as_deref(),
        Some("inputs[0].id")
    );

    // focus > 512 bytes.
    let mut r = base_request();
    r.focus = Some("x".repeat(MAX_FOCUS_BYTES + 1));
    assert_eq!(
        validate_request(&r, &model).unwrap_err().param.as_deref(),
        Some("focus")
    );
    r.focus = Some("x".repeat(MAX_FOCUS_BYTES));
    assert!(validate_request(&r, &model).is_ok());

    // window_s bounds and finiteness.
    for bad in [MIN_WINDOW_S - 0.1, MAX_WINDOW_S + 0.1, f64::NAN, f64::INFINITY] {
        let mut r = base_request();
        r.window_s = Some(bad);
        assert_eq!(
            validate_request(&r, &model).unwrap_err().param.as_deref(),
            Some("window_s")
        );
    }

    // beats: finite, >= 0.0, strictly rising (equal adjacent beats MUST fail).
    for bad in [vec![-0.1], vec![f64::NAN], vec![1.0, 1.0], vec![2.0, 1.5]] {
        let mut r = base_request();
        r.beats = Some(bad);
        assert_eq!(
            validate_request(&r, &model).unwrap_err().param.as_deref(),
            Some("beats")
        );
    }
    let mut r = base_request();
    r.beats = Some(vec![0.0, 0.5, 1.0]);
    assert!(validate_request(&r, &model).is_ok());

    // max_tokens.
    for bad in [0, 32_769] {
        let mut r = base_request();
        r.max_tokens = Some(bad);
        assert_eq!(
            validate_request(&r, &model).unwrap_err().param.as_deref(),
            Some("max_tokens")
        );
    }

    // audio_out.
    let mut r = base_request();
    r.audio_out = true;
    assert!(validate_request(&r, &model).is_ok());
    assert_eq!(
        validate_request(&r, &text_only_model()).unwrap_err().param.as_deref(),
        Some("audio_out")
    );

    // loop.
    let mut r = base_request();
    r.layer_loop = Some(LoopSpec::Bool(true));
    assert_eq!(
        validate_request(&r, &model).unwrap().resolved_loop,
        Some(DEFAULT_LFM3_LOOP)
    );
    assert_eq!(
        validate_request(&r, &text_only_model()).unwrap_err().param.as_deref(),
        Some("loop")
    );
    r.layer_loop = Some(LoopSpec::Explicit {
        start: 10,
        end: 6,
        count: 2,
    });
    assert!(
        validate_request(&r, &model)
            .unwrap_err()
            .param
            .as_deref()
            .unwrap()
            .starts_with("loop")
    );
}

#[test]
fn read_text_object_names_failing_input_index() {
    assert_eq!(
        read_text_object(b"valid utf-8 \xf0\x9f\x8e\xb5", 0).unwrap(),
        "valid utf-8 \u{1f3b5}"
    );
    let err = read_text_object(&[0xff, 0xfe], 2).unwrap_err();
    assert_eq!(err.param.as_deref(), Some("inputs[2]"));
}

#[test]
fn flatten_context_is_deterministic_and_preserves_media_order() {
    let mut args = Map::new();
    args.insert("city".into(), json!("Portland"));
    let ctx = Context {
        thinking: false,
        tools: vec![],
        queue: None,
        control: vec![],
        layer_loop: None,
        cycles: None,
        messages: vec![
            Message::user("hello"),
            Message {
                role: Role::Assistant,
                content: Some(Content::Parts(vec![
                    Part::Text { text: "look:".into() },
                    Part::Object {
                        id: valid_id('c'),
                        mime: "image/png".into(),
                    },
                    Part::Cartridge {
                        id: valid_id('d'),
                        source_digest: valid_id('e'),
                    },
                ])),
                reasoning: None,
                tool_calls: vec![ToolCall {
                    id: "call_1".into(),
                    name: "weather".into(),
                    input: args,
                }],
                tool_call_id: None,
                is_error: false,
                snap: false,
                open: false,
            },
            Message::tool_error("call_1", "timeout"),
        ],
    };

    let parts = flatten_context(&ctx);
    assert_eq!(parts, flatten_context(&ctx));
    assert!(matches!(&parts[1], FlatPart::Object { id, mime } if id == &valid_id('c') && mime == "image/png"));
    let joined: String = parts
        .iter()
        .filter_map(|p| match p {
            FlatPart::Text(t) => Some(t.as_str()),
            FlatPart::Object { .. } => None,
        })
        .collect();
    assert!(joined.contains("[user]"));
    assert!(joined.contains("[assistant]"));
    assert!(joined.contains("weather"));
    assert!(joined.contains("Portland"));
    assert!(joined.contains(&format!("[cartridge {}]", valid_id('d'))));
    assert!(joined.contains("[tool_error"));
}

#[test]
fn token_budget_and_chunker_respect_headroom_and_boundaries() {
    assert_eq!(SINGLE_PASS_HEADROOM, 256);
    assert!(fits_single_pass(1_000, 200, 1_000 + 200 + 256));
    assert!(!fits_single_pass(1_000, 200, 1_000 + 200 + 255));
    assert_eq!(chunk_budget(65_536), MAX_CHUNK_TOKENS);
    assert_eq!(chunk_budget(8_192), 4_096);
    assert_eq!(chunk_budget(0), 1);

    let count_chars = |s: &str| s.chars().count();
    let text = "para one\n\npara two\nline b\n\nunbreakablewordhere\n\n\u{1f3b5}\u{1f3b6}\u{1f3b7}\u{1f3b8}\u{1f3b9}";
    let items = split_text_paragraphs(3, text, 10, &count_chars);
    assert!(items.len() >= 5);
    for item in &items {
        assert_eq!(item.input_index, 3);
        assert!(item.tokens <= 10, "item too large: {:?}", item);
    }
    let mb_items = split_text_paragraphs(3, "\u{1f3b5}\u{1f3b6}\u{1f3b7}\u{1f3b8}\u{1f3b9}", 2, &count_chars);
    assert_eq!(mb_items.len(), 3);
    assert_eq!(mb_items[0].text.as_deref(), Some("\u{1f3b5}\u{1f3b6}"));
    assert_eq!(mb_items[1].text.as_deref(), Some("\u{1f3b7}\u{1f3b8}"));
    assert_eq!(mb_items[2].text.as_deref(), Some("\u{1f3b9}"));

    let plan_items = vec![
        ChunkItem {
            input_index: 0,
            start_s: Some(0.0),
            end_s: Some(10.0),
            tokens: 6,
            text: None,
        },
        ChunkItem {
            input_index: 0,
            start_s: Some(10.0),
            end_s: Some(20.0),
            tokens: 4,
            text: None,
        },
        ChunkItem {
            input_index: 1,
            start_s: None,
            end_s: None,
            tokens: 15,
            text: None,
        }, // oversized solo
        ChunkItem {
            input_index: 2,
            start_s: Some(5.0),
            end_s: Some(12.0),
            tokens: 5,
            text: None,
        },
    ];
    let chunks = plan_chunks(&plan_items, 10);
    assert_eq!(chunks.len(), 3);
    assert_eq!((chunks[0].tokens, chunks[0].inputs.as_slice()), (10, &[0][..]));
    assert_eq!((chunks[0].start_s, chunks[0].end_s), (Some(0.0), Some(20.0)));
    assert_eq!((chunks[1].tokens, chunks[1].inputs.as_slice()), (15, &[1][..]));
    assert_eq!((chunks[2].tokens, chunks[2].inputs.as_slice()), (5, &[2][..]));
}

#[test]
fn derive_rendition_id_is_sensitive_to_every_field_and_normalizes_neg_zero() {
    let inputs = [
        RenditionInput::text("notes", Some("n1".into())),
        RenditionInput::object(valid_id('a'), "audio/wav", Some("mix".into())),
    ];
    let beats = [0.5, 1.0];
    let ff = ["avformat=61.0.0", "swresample=5.0.0"];
    let base = RenditionSpec {
        engine_identity_digest: "blake3:engine",
        prompt_schema_version: PROMPT_SCHEMA_VERSION,
        shape: SummarizeShape::Bullets,
        focus: Some("arrangement"),
        resolved_loop: Some(DEFAULT_LFM3_LOOP),
        window_s: Some(30.0),
        beats: Some(&beats),
        inputs: &inputs,
        max_tokens: 384,
        cite: false,
        audio_out: false,
        ffmpeg_versions: &ff,
    };

    let id = derive_rendition_id(&base);
    assert!(id.starts_with("blake3:"));
    assert_eq!(id.len(), 7 + 64);
    assert_eq!(id, derive_rendition_id(&base));

    // -0.0 normalizes to +0.0.
    let beats_pos = [0.0, 1.0];
    let beats_neg = [-0.0, 1.0];
    let pos = RenditionSpec {
        beats: Some(&beats_pos),
        window_s: Some(0.0),
        ..base
    };
    let neg = RenditionSpec {
        beats: Some(&beats_neg),
        window_s: Some(-0.0),
        ..base
    };
    assert_eq!(derive_rendition_id(&pos), derive_rendition_id(&neg));

    // Every single field changes the rendition id.
    assert_ne!(
        id,
        derive_rendition_id(&RenditionSpec {
            engine_identity_digest: "blake3:other",
            ..base
        })
    );
    assert_ne!(
        id,
        derive_rendition_id(&RenditionSpec {
            prompt_schema_version: "v2",
            ..base
        })
    );
    assert_ne!(
        id,
        derive_rendition_id(&RenditionSpec {
            shape: SummarizeShape::Sections,
            ..base
        })
    );
    assert_ne!(
        id,
        derive_rendition_id(&RenditionSpec {
            focus: Some("tempo"),
            ..base
        })
    );
    assert_ne!(id, derive_rendition_id(&RenditionSpec { focus: None, ..base }));
    assert_ne!(
        id,
        derive_rendition_id(&RenditionSpec {
            resolved_loop: Some(LayerLoop {
                start: 6,
                end: 14,
                count: 2
            }),
            ..base
        })
    );
    assert_ne!(
        id,
        derive_rendition_id(&RenditionSpec {
            resolved_loop: None,
            ..base
        })
    );
    assert_ne!(
        id,
        derive_rendition_id(&RenditionSpec {
            window_s: Some(25.0),
            ..base
        })
    );
    assert_ne!(id, derive_rendition_id(&RenditionSpec { window_s: None, ..base }));
    let other_beats = [0.5, 1.1];
    assert_ne!(
        id,
        derive_rendition_id(&RenditionSpec {
            beats: Some(&other_beats),
            ..base
        })
    );
    assert_ne!(id, derive_rendition_id(&RenditionSpec { beats: None, ..base }));
    assert_ne!(
        id,
        derive_rendition_id(&RenditionSpec {
            max_tokens: 385,
            ..base
        })
    );
    assert_ne!(id, derive_rendition_id(&RenditionSpec { cite: true, ..base }));
    assert_ne!(
        id,
        derive_rendition_id(&RenditionSpec {
            audio_out: true,
            ..base
        })
    );
    let other_ff = ["avformat=61.0.1", "swresample=5.0.0"];
    assert_ne!(
        id,
        derive_rendition_id(&RenditionSpec {
            ffmpeg_versions: &other_ff,
            ..base
        })
    );
    assert_ne!(
        id,
        derive_rendition_id(&RenditionSpec {
            ffmpeg_versions: &[],
            ..base
        })
    );

    // Changing input label, mime, text, or context changes the rendition id.
    let diff_label = [RenditionInput::text("notes", Some("n2".into())), inputs[1].clone()];
    assert_ne!(
        id,
        derive_rendition_id(&RenditionSpec {
            inputs: &diff_label,
            ..base
        })
    );

    let diff_mime = [
        inputs[0].clone(),
        RenditionInput::object(valid_id('a'), "audio/flac", Some("mix".into())),
    ];
    assert_ne!(
        id,
        derive_rendition_id(&RenditionSpec {
            inputs: &diff_mime,
            ..base
        })
    );

    let ctx_a = Context {
        thinking: false,
        tools: vec![],
        queue: None,
        control: vec![],
        layer_loop: None,
        cycles: None,
        messages: vec![Message::user("a")],
    };
    let ctx_b = Context {
        messages: vec![Message::user("b")],
        ..ctx_a.clone()
    };
    let ca = [RenditionInput::context(&ctx_a, None)];
    let cb = [RenditionInput::context(&ctx_b, None)];
    assert_ne!(
        derive_rendition_id(&RenditionSpec { inputs: &ca, ..base }),
        derive_rendition_id(&RenditionSpec { inputs: &cb, ..base })
    );
}
