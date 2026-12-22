//! Pure unit tests for summarize schema validation, context flattening, chunking, and `rendition_id`.

use gogi_proto::context::Context;
use gogi_proto::identity::{Capability, Class, Media, ModelLimits, ModelStatus, ServedModel};
use gogi_proto::layer_loop::{LayerLoops, Loop as LayerLoop};
use gogi_proto::message::{Content, Message, Part, Role, ToolCall};
use nagaya_council::summarize::{
    AUDIO_OUT_FRAMES_PER_WORD, AUDIO_OUT_PAD_FRAMES, ChunkItem, DEFAULT_LFM3_LOOP, DEFAULT_TIMEOUT_MS, FlatPart,
    LoopSpec, MAX_AUDIO_OUT_FRAMES, MAX_CHUNK_TOKENS, MAX_CLAIMS, MAX_FOCUS_BYTES, MAX_INPUTS, MAX_SOURCES_PER_CLAIM,
    MAX_WINDOW_S, MIN_AUDIO_OUT_FRAMES, MIN_GROUNDED_SCORE, MIN_WINDOW_S, POSTERIOR_YES_LOGPROB_FLOOR,
    PROMPT_SCHEMA_VERSION, RenditionInput, RenditionSpec, SINGLE_PASS_HEADROOM, SourceSpan, SummarizeInput,
    SummarizeReply, SummarizeRequest, SummarizeSections, SummarizeShape, SummarizeUsage, audio_out_max_frames,
    binary_yes_logprob, build_attributed_claim, chunk_budget, clean_section_body, derive_rendition_id, extract_claims,
    fits_single_pass, flatten_context, is_text_object_mime, parse_sections_markdown, plan_chunks, read_text_object,
    render_sections, split_text_paragraphs, validate_request,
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
        context_tokens: 32_768,
        decision_context_tokens: 32_768,
        text_tokens: 256,
        questions_per_spec: 16,
    };

    assert_eq!(PROMPT_SCHEMA_VERSION, "v4");
    assert_eq!(POSTERIOR_YES_LOGPROB_FLOOR, -std::f64::consts::LN_2);
    assert_eq!(MIN_GROUNDED_SCORE, 0.05);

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
            prompt_schema_version: "v1",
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
    assert_ne!(
        id,
        derive_rendition_id(&RenditionSpec {
            context_tokens: 16_384,
            ..base
        })
    );
    assert_ne!(
        id,
        derive_rendition_id(&RenditionSpec {
            decision_context_tokens: 4_096,
            ..base
        })
    );
    assert_ne!(
        id,
        derive_rendition_id(&RenditionSpec {
            text_tokens: 512,
            ..base
        })
    );
    assert_ne!(
        id,
        derive_rendition_id(&RenditionSpec {
            questions_per_spec: 8,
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

#[test]
fn extract_claims_splits_bullets_sections_and_brief_preserving_timestamps_and_cap() {
    // Bullets: strips -, *, +, and numbered markers; deduplicates exact matches preserving order.
    let bullets = "\
- 00:00-00:31.2 sparse pad intro.
* Bass enters at 00:31.2.
+ Synth lead doubles melody
1. Breakdown drops percussion.
2) Outro fades cleanly.
- 00:00-00:31.2 sparse pad intro.
";
    assert_eq!(
        extract_claims(SummarizeShape::Bullets, bullets, None),
        vec![
            "00:00-00:31.2 sparse pad intro.",
            "Bass enters at 00:31.2.",
            "Synth lead doubles melody",
            "Breakdown drops percussion.",
            "Outro fades cleanly.",
        ]
    );

    // Bullets fallback when no bullet markers exist.
    assert_eq!(
        extract_claims(
            SummarizeShape::Bullets,
            "First sentence at 00:12.5. Second sentence e.g. chorus hits!",
            None
        ),
        vec!["First sentence at 00:12.5.", "Second sentence e.g. chorus hits!",]
    );

    // Brief: preserves timestamps and abbreviations (e.g., i.e., vs.) without splitting mid-sentence.
    let brief = "Track runs at 124 BPM from 00:00.0 to 03:15.4. Compare verse vs. chorus dynamics! Ends softly? Yes.";
    assert_eq!(
        extract_claims(SummarizeShape::Brief, brief, None),
        vec![
            "Track runs at 124 BPM from 00:00.0 to 03:15.4.",
            "Compare verse vs. chorus dynamics!",
            "Ends softly?",
            "Yes.",
        ]
    );

    // Sections: extracts across overview, key_points, timeline, open_questions in order, ignoring headings.
    let sections = SummarizeSections {
        overview: "## Overview\nBrief overview text. Second sentence.".into(),
        key_points: "- Point one\n- Point two".into(),
        timeline: "00:00-00:10 intro".into(),
        open_questions: "None open.".into(),
    };
    assert_eq!(
        extract_claims(SummarizeShape::Sections, "", Some(&sections)),
        vec![
            "Brief overview text.",
            "Second sentence.",
            "Point one",
            "Point two",
            "00:00-00:10 intro",
            "None open.",
        ]
    );

    // Cap at MAX_CLAIMS (32).
    let many: String = (0..40).map(|i| format!("- claim {i}\n")).collect();
    let capped = extract_claims(SummarizeShape::Bullets, &many, None);
    assert_eq!(capped.len(), MAX_CLAIMS);
    assert_eq!(capped[0], "claim 0");
    assert_eq!(capped[MAX_CLAIMS - 1], format!("claim {}", MAX_CLAIMS - 1));

    // Punctuation/symbol-only lines are ignored across all shapes while alphanumeric claims stay.
    let junk_bullets = "- **\n- ---\n- ...\n- *\n- **Tempo:** 120 BPM\n";
    assert_eq!(
        extract_claims(SummarizeShape::Bullets, junk_bullets, None),
        vec!["**Tempo:** 120 BPM"]
    );
    let junk_sections = SummarizeSections {
        overview: "**\n---\n00:00–00:30: Analog pad intro.".into(),
        key_points: "- **\n- ...".into(),
        timeline: "***".into(),
        open_questions: "*".into(),
    };
    assert_eq!(
        extract_claims(SummarizeShape::Sections, "", Some(&junk_sections)),
        vec!["00:00–00:30: Analog pad intro."]
    );
    let junk_brief = "**\n...\n---\nBrief claim here.";
    assert_eq!(
        extract_claims(SummarizeShape::Brief, junk_brief, None),
        vec!["Brief claim here."]
    );
}

#[test]
fn binary_yes_logprob_and_build_attributed_claim_rank_dedup_and_flag_ungrounded() {
    // Log-space normalization is numerically stable and invariant to additive constant shifts.
    let lp1 = binary_yes_logprob(-1.0, -3.0);
    let lp2 = binary_yes_logprob(-1001.0, -1003.0);
    assert!((lp1 - lp2).abs() < 1e-12);
    assert!((lp1.exp() - (1.0 / (1.0 + (-2.0f64).exp()))).abs() < 1e-12);
    assert_eq!(
        binary_yes_logprob(f64::NEG_INFINITY, f64::NEG_INFINITY),
        f64::NEG_INFINITY
    );

    // Deduplicate identical (input, start_s, end_s) by max gain, filter gain > 0.0, sort desc score then input/start/end, cap at MAX_SOURCES_PER_CLAIM.
    let prior = -2.0;
    let span_a = SourceSpan {
        input: 0,
        start_s: Some(-0.0),
        end_s: Some(10.0),
    };
    let span_b = SourceSpan {
        input: 1,
        start_s: None,
        end_s: None,
    };
    let span_c = SourceSpan {
        input: 2,
        start_s: Some(5.0),
        end_s: Some(15.0),
    };
    let span_d = SourceSpan {
        input: 0,
        start_s: Some(10.0),
        end_s: Some(20.0),
    };
    let claim = build_attributed_claim(
        "pad intro".into(),
        prior,
        &[
            (span_a.clone(), -1.5), // gain 0.5
            (span_a.clone(), -0.5), // gain 1.5 (max for span_a!)
            (span_b.clone(), -2.0), // gain 0.0 (must be filtered out!)
            (span_c.clone(), -0.5), // gain 1.5 (tie with span_a; span_a wins by lower input index)
            (span_d.clone(), -0.2), // gain 1.8 (highest)
            (
                SourceSpan {
                    input: 3,
                    start_s: Some(0.0),
                    end_s: Some(5.0),
                },
                -1.9, // gain 0.1 (4th -> dropped by MAX_SOURCES_PER_CLAIM=3)
            ),
            (
                SourceSpan {
                    input: 4,
                    start_s: None,
                    end_s: None,
                },
                f64::NAN, // non-finite -> ignored
            ),
        ],
    );
    assert!(claim.grounded);
    assert_eq!(claim.sources.len(), MAX_SOURCES_PER_CLAIM);
    assert_eq!(claim.sources[0].input, 0);
    assert_eq!(claim.sources[0].start_s, Some(10.0));
    assert!((claim.sources[0].score - 1.8).abs() < 1e-12);
    assert_eq!(claim.sources[1].input, 0);
    assert_eq!(claim.sources[1].start_s.unwrap().to_bits(), 0.0f64.to_bits());
    assert!((claim.sources[1].score - 1.5).abs() < 1e-12);
    assert_eq!(claim.sources[2].input, 2);
    assert!((claim.sources[2].score - 1.5).abs() < 1e-12);

    // Zero or negative gain produces ungrounded claim with empty sources.
    let ungrounded = build_attributed_claim(
        "unsupported claim".into(),
        -1.0,
        &[(span_b.clone(), -1.0), (span_c.clone(), -2.5)],
    );
    assert!(!ungrounded.grounded);
    assert!(ungrounded.sources.is_empty());

    // Positive gain whose posterior is still "no" (<= -ln 2) must be rejected.
    let posterior_no = build_attributed_claim("rejected claim".into(), -4.0, &[(span_b.clone(), -1.0)]);
    assert!(!posterior_no.grounded);
    assert!(posterior_no.sources.is_empty());

    // Positive gain above -ln 2 but below MIN_GROUNDED_SCORE (0.05) must be rejected.
    let tiny_gain = build_attributed_claim("noisy claim".into(), -0.20, &[(span_b.clone(), -0.17)]);
    assert!(!tiny_gain.grounded);
    assert!(tiny_gain.sources.is_empty());

    // Gain >= MIN_GROUNDED_SCORE and posterior > -ln 2 is accepted.
    let strong_enough = build_attributed_claim("supported claim".into(), -0.50, &[(span_b, -0.40)]);
    assert!(strong_enough.grounded);
    assert_eq!(strong_enough.sources.len(), 1);
    assert!((strong_enough.sources[0].score - 0.10).abs() < 1e-12);
}

#[test]
fn section_cleaning_and_markdown_rendering_strip_doubled_headings() {
    assert_eq!(
        clean_section_body("overview", "\n## Overview\n\nBody text.\n### Detail\nkept"),
        "Body text.\n### Detail\nkept"
    );
    assert_eq!(clean_section_body("overview", "# Overview:\nBody"), "Body");
    assert_eq!(clean_section_body("key_points", "### Key Points\n- one"), "- one");
    assert_eq!(clean_section_body("key_points", "## key_points\n- one"), "- one");
    assert_eq!(
        clean_section_body("timeline", "## Timeline:\n00:00 start"),
        "00:00 start"
    );
    assert_eq!(
        clean_section_body("open_questions", "#### Open Questions\nNone."),
        "None."
    );
    // Non-matching leading heading stays intact.
    assert_eq!(
        clean_section_body("overview", "## Background\nBody"),
        "## Background\nBody"
    );

    let doubled = "## Overview\n## Overview\nBody\n## Key Points\n## Key Points\n- a\n## Timeline\n# Timeline:\n00:00 intro\n## Open Questions\n### Open Questions\nNone.";
    let parsed = parse_sections_markdown(doubled);
    assert_eq!(parsed.overview, "Body");
    assert_eq!(parsed.key_points, "- a");
    assert_eq!(parsed.timeline, "00:00 intro");
    assert_eq!(parsed.open_questions, "None.");

    let rendered = render_sections(&SummarizeSections {
        overview: "## Overview\nBody".into(),
        key_points: "### Key Points\n- a".into(),
        timeline: "## Timeline\n00:00 intro".into(),
        open_questions: "## Open Questions\nNone.".into(),
    });
    assert_eq!(
        rendered,
        "## Overview\nBody\n\n## Key Points\n- a\n\n## Timeline\n00:00 intro\n\n## Open Questions\nNone."
    );

    // Closing ATX hashes and fenced code blocks containing heading-like lines.
    assert_eq!(clean_section_body("overview", "## Overview ##\nBody"), "Body");
    assert_eq!(clean_section_body("key_points", "### Key Points ###:\n- a"), "- a");
    assert_eq!(clean_section_body("overview", "###\nBody"), "###\nBody");
    let fenced = "## Overview ##\nIntro text.\n```\n## Timeline\nfake heading inside fence\n```\nAfter fence.\n## Key Points ###\n- real point\n## Timeline\n00:00 real\n## Open Questions\nNone.";
    let parsed_fenced = parse_sections_markdown(fenced);
    assert!(
        parsed_fenced
            .overview
            .contains("## Timeline\nfake heading inside fence"),
        "heading inside fenced code block must stay in overview: {:?}",
        parsed_fenced
    );
    assert_eq!(parsed_fenced.key_points, "- real point");
    assert_eq!(parsed_fenced.timeline, "00:00 real");
    assert_eq!(parsed_fenced.open_questions, "None.");
}

#[test]
fn audio_out_max_frames_scales_with_word_count_and_clamps() {
    assert_eq!(MIN_AUDIO_OUT_FRAMES, 100);
    assert_eq!(MAX_AUDIO_OUT_FRAMES, 500);
    assert_eq!(AUDIO_OUT_FRAMES_PER_WORD, 8);
    assert_eq!(AUDIO_OUT_PAD_FRAMES, 50);
    assert_eq!(audio_out_max_frames(""), MIN_AUDIO_OUT_FRAMES);
    assert_eq!(audio_out_max_frames("ok"), MIN_AUDIO_OUT_FRAMES);
    let medium = vec!["word"; 25].join(" ");
    assert_eq!(audio_out_max_frames(&medium), 25 * 8 + 50);
    let long = vec!["word"; 100].join(" ");
    assert_eq!(audio_out_max_frames(&long), MAX_AUDIO_OUT_FRAMES);
}
