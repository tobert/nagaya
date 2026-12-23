use std::sync::{Arc, Mutex};

use nagaya_api_conformance::{Opts, Restart, Status, run};
use nagaya_api_fake::{Config, FakeModel, ModelStatus, Server};

fn failures(r: &nagaya_api_conformance::Report) -> Vec<String> {
    r.checks
        .iter()
        .filter(|c| c.status == Status::Fail)
        .map(|c| format!("{}: {}", c.name, c.detail))
        .collect()
}

#[test]
fn the_fake_passes_every_check() {
    let server = Server::start(Config::default()).unwrap();
    let r = run(
        Opts {
            url: server.url(),
            restart: None,
            model: None,
        },
        false,
    );
    assert!(failures(&r).is_empty(), "{:#?}", failures(&r));
    assert!(r.checks.len() > 150, "{}", r.checks.len());
    for name in [
        "a build refuses a context without thinking with a 400 naming thinking",
        "a build refuses a context whose thinking is not a boolean with a 400 naming thinking",
        "a generation refuses a context without thinking with a 400 naming thinking",
        "a context with thinking true builds on a model that declares thinking",
        "thinking is part of the context",
        "an object reads back bit for bit",
        "a range reads its bytes",
        "a keep list names the held objects only",
        "an object past object_bytes is a 413",
        "another object is another context",
        "a decision reads its case_media",
        "a keep set past keep_bytes is a 413",
        "a PUT replaces the owner's whole keep set",
        "GET of a sealed pending id is a 308 to its content id",
        "HEAD of a sealed pending id is a 308 to its content id",
        "usage.media counts the output written",
        "usage.media counts the object read",
        "a reply's message holds its output as an object part",
        "usage.media counts an object named twice once",
        "case_media is read in order",
        "an object part of another media type than its put is a 400 naming the part",
        "an unheld part in a decision's context is a 404 naming it under contexts",
        "a text part that spells a template token is the same context as that string",
        "a stream's progress and preview events follow their rules",
        "a stream with previews: true sends previews",
        "a preview object reads back with its media type",
        "usage.media does not count previews",
        "previews with no stream is a 400 naming previews",
        "a stream with no previews sends no preview, and its steps count up",
    ] {
        assert!(
            r.checks.iter().any(|c| c.name == name && c.status == Status::Ok),
            "{name} did not pass"
        );
    }
}

#[test]
fn the_fake_passes_each_check_of_context_records() {
    let server = Server::start(Config::default()).unwrap();
    let r = run(
        Opts {
            url: server.url(),
            restart: None,
            model: None,
        },
        false,
    );
    assert!(failures(&r).is_empty(), "{:#?}", failures(&r));
    for name in [
        "a build names the record of its context",
        "the context id is the content id of the record's text",
        "identity names context_records, at least 1",
        "a record reads back as its context",
        "a record reads back with its id and no parent",
        "an unknown record is a 404",
        "a record id that is not whole names id",
        "a parent alone is the same context",
        "a build from a parent starts from the parent's snapshots",
        "a context sent with a parent and sent whole is one context",
        "a member beside parent replaces the parent's",
        "a dry run names no record",
        "a dry run holds no record",
        "a parent the server does not hold names context.parent and quotes the id",
        "a parent that is not a whole content id is a 400 naming context.parent",
        "a parent that is not text is a 400 naming context.parent",
        "a member that does not stand beside parent is a 400 naming it",
        "messages beside parent that are not a list are a 400 naming context.messages",
        "a bad new message names its place in the whole context",
        "a decision names the parent under contexts",
        "a decision from a parent gives the numbers of the whole context",
        "a decision holds the record of its context",
        "a pin reports each record with whether it is held",
        "a pin list names the held records only",
        "a pin of a record id that is not whole names contexts",
        "a generation names the record of its context and its reply",
        "the reply in a record is the reply as a client sends it back, marked",
        "the record of a reply builds to the head of the generation",
        "a generation from a parent is the generation from the whole context",
        "a cut reply is an open message in its record",
        "a continuation from a record starts with the cut reply",
        "a build reads the record of a cut reply closed",
    ] {
        assert!(
            r.checks.iter().any(|c| c.name == name && c.status == Status::Ok),
            "{name} did not pass: {:?}",
            r.checks
                .iter()
                .filter(|c| c.name == name)
                .map(|c| (&c.status, &c.detail))
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn the_fake_passes_each_check_of_several_replies() {
    let server = Server::start(Config::default()).unwrap();
    let r = run(
        Opts {
            url: server.url(),
            restart: None,
            model: None,
        },
        false,
    );
    assert!(failures(&r).is_empty(), "{:#?}", failures(&r));
    for name in [
        "a served model with replies names replies_per_generation, at least 1",
        "forks give one reply for each fork, in order",
        "the seed of reply i is the seed of the request plus i",
        "a response with replies has no reply of its own",
        "a fork is the reply that the same request gives alone",
        "usage counts the context of forks once and the replies together",
        "a fork's usage has its own completion and no prompt",
        "replies ids leave the text out",
        "replies ids name the records of the same replies",
        "a reply reads back later as the last message of its record",
        "a fork of a list takes the sample of its entry",
        "a fork of a list keeps a seed of its own",
        "one fork still has replies",
        "contexts give one reply after each, and each is the reply of its context alone",
        "a reply of contexts has the usage of its own context",
        "usage counts each context of contexts",
        "an unheld parent of contexts names its context",
        "a bad message of contexts names its context and its place",
        "context beside contexts names contexts",
        "forks beside contexts names forks",
        "forks of 0 is a 400 naming forks",
        "forks past replies_per_generation is a 400 naming forks",
        "forks that is not a count or a list is a 400 naming forks",
        "replies with no forks is a 400 naming replies",
        "a stream with forks is a 400 naming stream",
        "replies that is not full or ids is a 400 naming replies",
    ] {
        assert!(
            r.checks.iter().any(|c| c.name == name && c.status == Status::Ok),
            "{name} did not pass: {:?}",
            r.checks
                .iter()
                .filter(|c| c.name == name)
                .map(|c| (&c.status, &c.detail))
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn the_fake_passes_the_restart_checks_when_it_keeps_its_state() {
    let dir = std::env::temp_dir().join(format!("nagaya-conf-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let server = Arc::new(Mutex::new(
        Server::start(Config {
            state_dir: Some(dir.clone()),
            ..Config::default()
        })
        .unwrap(),
    ));
    let url = server.lock().unwrap().url();
    let hook = server.clone();
    let r = run(
        Opts {
            url,
            restart: Some(Restart::Hook(Box::new(move || hook.lock().unwrap().restart()))),
            model: None,
        },
        false,
    );
    assert!(failures(&r).is_empty(), "{:#?}", failures(&r));
    assert!(
        r.checks
            .iter()
            .any(|c| c.name == "a pinned snapshot survives a restart" && c.status == Status::Ok)
    );
    assert!(
        r.checks
            .iter()
            .any(|c| c.name == "a kept object survives a restart bit for bit" && c.status == Status::Ok)
    );
    assert!(
        r.checks
            .iter()
            .any(|c| c.name == "a context record survives a restart" && c.status == Status::Ok)
    );
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_restart_that_loses_state_fails_the_restart_checks() {
    // No state directory: specs and pins are gone after the restart.
    let server = Arc::new(Mutex::new(Server::start(Config::default()).unwrap()));
    let url = server.lock().unwrap().url();
    let hook = server.clone();
    let r = run(
        Opts {
            url,
            restart: Some(Restart::Hook(Box::new(move || hook.lock().unwrap().restart()))),
            model: None,
        },
        false,
    );
    let failed = failures(&r);
    assert!(
        failed.iter().any(|f| f.starts_with("restart: spec get succeeds")),
        "{failed:#?}"
    );
    assert!(
        failed.iter().any(|f| f.starts_with("restart: pins list succeeds")),
        "{failed:#?}"
    );
}

#[test]
fn a_server_that_is_not_there_fails_loudly() {
    let r = run(
        Opts {
            url: "http://127.0.0.1:1".into(),
            restart: None,
            model: None,
        },
        false,
    );
    assert_eq!(r.failures(), 1);
}

#[test]
fn the_fake_passes_with_three_served_models_in_three_statuses() {
    let models = vec![
        FakeModel::ready("nagaya-toy-day", 0),
        FakeModel {
            aliases: vec!["night".into()],
            ..FakeModel::ready("nagaya-toy-night", 1)
        },
        FakeModel {
            status: ModelStatus::Loading,
            ..FakeModel::ready("nagaya-toy-big", 2)
        },
    ];
    let server = Server::start(Config {
        models,
        ..Config::default()
    })
    .unwrap();
    let r = run(
        Opts {
            url: server.url(),
            restart: None,
            model: Some("night".into()),
        },
        false,
    );
    assert!(failures(&r).is_empty(), "{:#?}", failures(&r));
    for name in [
        "a build without model is a 400 naming model",
        "nagaya-toy-big, Loading in identity, is a 503 model_unavailable naming it and its status",
        "nagaya-toy-day builds the same context into a snapshot of its own",
    ] {
        assert!(
            r.checks.iter().any(|c| c.name == name && c.status == Status::Ok),
            "{name}"
        );
    }
}

#[test]
fn a_model_that_is_not_ready_cannot_be_checked() {
    let server = Server::start(Config {
        models: vec![FakeModel {
            status: ModelStatus::Unloaded,
            ..FakeModel::ready("nagaya-toy-1", 0)
        }],
        ..Config::default()
    })
    .unwrap();
    let r = run(
        Opts {
            url: server.url(),
            restart: None,
            model: None,
        },
        false,
    );
    assert_eq!(failures(&r).len(), 1, "{:#?}", failures(&r));
    assert!(failures(&r)[0].starts_with("a served model to check is ready"));
}

#[test]
fn the_fake_passes_the_continuation_checks() {
    let server = Server::start(Config::default()).unwrap();
    let r = run(
        Opts {
            url: server.url(),
            restart: None,
            model: None,
        },
        false,
    );
    assert!(failures(&r).is_empty(), "{:#?}", failures(&r));
    for name in [
        "a cut reply names the phase of its next token",
        "a cut reply's head is listed last in snapshots",
        "a dry run of a cut reply sent back open keeps its head",
        "a cut reply is the start of the whole reply",
        "a cut reply's phase agrees with its text and the whole reply",
        "a cut reply keeps its trailing whitespace",
        "a continuation's usage relations hold",
        "a continuation starts in the phase its open message sets",
        "a continuation's stream returns an event stream",
        "a continuation's stream events decode as the contract's events",
        "a continuation's stream ends with exactly one done",
        "a continuation's stream done equals the response without stream",
        "a continuation's stream usage relations hold",
        "snap: true on the open message is allowed",
        "open content with thinking true is allowed",
        "continue: false on the last message is a closed message",
        "a build without dry_run refuses an open message, naming continue",
        "a continuation's done starts with the open text",
        "a continuation resumed from the head feeds at most the last sampled token",
        "a continuation's completion counts only the sampled tokens",
        "a continuation's stream counts n from 1 over the sampled tokens",
        "a continuation's stream sends one token event for each completion token",
        "a continuation's pieces join to done's text after the open text",
        "an empty content after reasoning closes the thinking",
        "a continuation of open content the client wrote starts with it",
        "a dry run of an open message the client wrote reports what it would feed",
        "an open message that is not last is a 400 naming continue",
        "an open user message is a 400 naming continue",
        "an open message with tool_calls is a 400 naming continue",
        "an open message with no text is a 400 naming continue",
        "an open message with reasoning and thinking false is a 400 naming continue",
        "continue that is a string is a 400 naming continue",
        "continue that is null is a 400 naming continue",
        "a decision with an open context is a 400 naming continue",
        "raw reads of an open context are a 400 naming continue",
        "continue: false on earlier messages changes nothing",
        "a build past context_tokens is a 413 too_large naming context_tokens",
        "raw reads past context_tokens are a 413 too_large naming context_tokens",
    ] {
        assert!(
            r.checks.iter().any(|c| c.name == name && c.status == Status::Ok),
            "{name}: {:?}",
            r.checks.iter().find(|c| c.name == name)
        );
    }
    assert!(
        r.checks
            .iter()
            .any(|c| c.name == "a riding decision rides with a continuation" && c.status == Status::Skip),
        "the fake does not declare ride"
    );
    let whole = r
        .checks
        .iter()
        .find(|c| c.name == "a continuation writes what the whole reply wrote");
    assert!(
        whole.is_some_and(|c| c.status == Status::Skip && c.detail.contains("head")),
        "the fake's continuation starts from the cut reply's head: {whole:?}"
    );
}

#[test]
fn the_fake_passes_with_sealed_cut_heads() {
    let server = Server::start(Config {
        seal_cut_heads: true,
        ..Config::default()
    })
    .unwrap();
    let r = run(
        Opts {
            url: server.url(),
            restart: None,
            model: None,
        },
        false,
    );
    assert!(failures(&r).is_empty(), "{:#?}", failures(&r));
    for name in [
        "a continuation's done starts with the open text",
        "a continuation resumed from the head feeds at most the last sampled token",
        "a cut reply keeps its trailing whitespace",
        "a continuation's stream done equals the response without stream",
    ] {
        assert!(
            r.checks.iter().any(|c| c.name == name && c.status == Status::Ok),
            "{name}: {:?}",
            r.checks.iter().find(|c| c.name == name)
        );
    }
}

#[test]
fn the_fake_passes_as_a_model_that_reads_text_only() {
    let server = Server::start(Config {
        media_inputs: vec![],
        media_outputs: vec![],
        ..Config::default()
    })
    .unwrap();
    let r = run(
        Opts {
            url: server.url(),
            restart: None,
            model: None,
        },
        false,
    );
    assert!(failures(&r).is_empty(), "{:#?}", failures(&r));
    assert!(r.checks.iter().any(|c| c.name
        == "an object part to a model that reads text only is a 400 naming the part"
        && c.status == Status::Ok));
    assert!(r.checks.iter().any(|c| c.name
        == "an output to a model that writes text only is a 400 naming output.mime"
        && c.status == Status::Ok));
    assert!(
        r.checks.iter().any(
            |c| c.name == "case_media to a model that reads text only is a 400 naming it" && c.status == Status::Ok
        )
    );
}

#[test]
fn the_fake_passes_as_a_model_that_only_embeds() {
    let embed = FakeModel {
        aliases: vec!["toy-embed".into()],
        ..FakeModel::embedding("nagaya-toy-embed-1", 0)
    };
    let server = Server::start(Config {
        models: vec![FakeModel::ready("nagaya-toy-1", 0), embed],
        ..Config::default()
    })
    .unwrap();
    let r = run(
        Opts {
            url: server.url(),
            restart: None,
            model: Some("toy-embed".into()),
        },
        false,
    );
    assert!(failures(&r).is_empty(), "{:#?}", failures(&r));
    for name in [
        "a build naming a model that only embeds is a 400 naming model",
        "a generation naming a model that only embeds is a 400 naming model",
        "each vector has an L2 norm of 1",
        "the same request gives the same vectors bit for bit",
        "an input's vector does not depend on the other inputs",
        "an input's vector does not depend on the order of the inputs",
        "the task changes the vector: query and document",
        "a vector of 32 dimensions is the whole vector cut and normalized again",
        "a vector of 16 dimensions is the whole vector cut and normalized again",
        "a dry run counts each input's tokens and embeds nothing",
        "a dry run counts an input past context_tokens",
        "an input past context_tokens is a 413 too_large naming context_tokens, with both counts",
        "embeddings with an empty input is a 400 naming inputs[1]",
        "embeddings with more than inputs_per_request inputs is a 400 naming inputs",
        "embeddings without model is a 400 naming model",
        "an object part to a model that embeds text only is a 400 naming inputs[0][0]",
        "nagaya-toy-embed-1: its embeddings list tasks, dimensions largest first, and inputs_per_request",
    ] {
        assert!(
            r.checks.iter().any(|c| c.name == name && c.status == Status::Ok),
            "{name} did not pass"
        );
    }
}

#[test]
fn a_chat_model_beside_one_that_only_embeds_refuses_embeddings() {
    let embed = FakeModel::embedding("nagaya-toy-embed-1", 0);
    let server = Server::start(Config {
        models: vec![FakeModel::ready("nagaya-toy-1", 0), embed],
        ..Config::default()
    })
    .unwrap();
    let r = run(
        Opts {
            url: server.url(),
            restart: None,
            model: Some("nagaya-toy-1".into()),
        },
        false,
    );
    assert!(failures(&r).is_empty(), "{:#?}", failures(&r));
    for name in [
        "embeddings to a served model without embed is a 400 naming model",
        "a build naming nagaya-toy-embed-1, which has no text replies, is a 400 naming model",
    ] {
        assert!(
            r.checks.iter().any(|c| c.name == name && c.status == Status::Ok),
            "{name} did not pass"
        );
    }
}

#[test]
fn the_fake_passes_as_a_model_without_thinking() {
    let server = Server::start(Config {
        models: vec![
            FakeModel::ready("nagaya-toy-1", 0),
            FakeModel::without_thinking("nagaya-toy-plain", 3),
        ],
        ..Config::default()
    })
    .unwrap();
    let r = run(
        Opts {
            url: server.url(),
            restart: None,
            model: Some("nagaya-toy-plain".into()),
        },
        false,
    );
    assert!(failures(&r).is_empty(), "{:#?}", failures(&r));
    for name in [
        "a build with thinking true to a model without thinking is a 400 naming thinking",
        "a generation with thinking true to a model without thinking is a 400 naming thinking",
        "a build refuses a context without thinking with a 400 naming thinking",
        "a context with thinking false builds",
        "an open message with reasoning and thinking false is a 400 naming continue",
    ] {
        assert!(
            r.checks.iter().any(|c| c.name == name && c.status == Status::Ok),
            "{name}: {:?}",
            r.checks.iter().find(|c| c.name == name)
        );
    }
    assert!(
        r.checks
            .iter()
            .any(|c| c.name == "thinking is part of the context" && c.status == Status::Skip),
        "a model without thinking has no thinking to compare"
    );
}

#[test]
fn the_fake_passes_as_a_model_that_thinks_beside_one_that_does_not() {
    let server = Server::start(Config {
        models: vec![
            FakeModel::ready("nagaya-toy-1", 0),
            FakeModel::without_thinking("nagaya-toy-plain", 3),
        ],
        ..Config::default()
    })
    .unwrap();
    let r = run(
        Opts {
            url: server.url(),
            restart: None,
            model: Some("nagaya-toy-1".into()),
        },
        false,
    );
    assert!(failures(&r).is_empty(), "{:#?}", failures(&r));
    assert!(r.checks.iter().any(
        |c| c.name == "nagaya-toy-plain builds the same context into a snapshot of its own" && c.status == Status::Ok
    ));
}

#[test]
fn the_fake_passes_the_control_vector_checks() {
    let server = Server::start(Config::default()).unwrap();
    let r = run(
        Opts {
            url: server.url(),
            restart: None,
            model: None,
        },
        false,
    );
    assert!(failures(&r).is_empty(), "{:#?}", failures(&r));
    for name in [
        "a control vector response names its served model and counts each side",
        "a control vector response carries the served model's identity",
        "the same contexts give the same vector",
        "the control vector reads back with its media type",
        "the control vector's bytes hash to its id",
        "the control vector names its served model and weights",
        "the control vector has the layers and width the response names",
        "add and ablate at strength 0 give the numbers of no control",
        "a list that changes nothing still has model state of its own",
        "a list that changes the model never reuses the plain model state",
        "a build with an unknown op in control is a 400 naming control[1].op",
        "a build with a strength that is not a number in control is a 400 naming control[0].strength",
        "a build with a short vector id in control is a 400 naming control[0].vector",
        "raw reads with an unknown op are a 400 naming contexts[1].control[0].op",
        "a control vector the server does not hold is a 404 naming control[0].vector",
        "a control vector for other weights is a 400 naming control[0].vector",
        "a control vector of another width is a 400 naming control[0].vector",
        "a control vector request with a context with a control of its own is a 400 naming negative[1].control",
        "a side past control_vector_contexts is a 400 naming it",
        "a dry run of a control vector request makes no vector",
    ] {
        assert!(
            r.checks.iter().any(|c| c.name == name && c.status == Status::Ok),
            "{name}: {:?}",
            r.checks.iter().find(|c| c.name == name)
        );
    }
}

#[test]
fn the_fake_passes_as_a_model_without_control_vectors() {
    let server = Server::start(Config {
        models: vec![
            FakeModel::ready("nagaya-toy-1", 0),
            FakeModel::without_control_vectors("nagaya-toy-plain", 3),
        ],
        ..Config::default()
    })
    .unwrap();
    let r = run(
        Opts {
            url: server.url(),
            restart: None,
            model: Some("nagaya-toy-plain".into()),
        },
        false,
    );
    assert!(failures(&r).is_empty(), "{:#?}", failures(&r));
    for name in [
        "a build with control to a model without control_vectors is a 400 naming control",
        "a generation with control to a model without control_vectors is a 400 naming control",
        "a control vector from a model without control_vectors is a 400 naming model",
    ] {
        assert!(
            r.checks.iter().any(|c| c.name == name && c.status == Status::Ok),
            "{name}: {:?}",
            r.checks.iter().find(|c| c.name == name)
        );
    }
    assert!(
        r.checks
            .iter()
            .any(|c| c.name == "control vectors" && c.status == Status::Skip)
    );
}

const PLAIN: [&str; 3] = [
    "a reply to an unmarked message holds a head",
    "the next turn by `parent` feeds only its new message",
    "the next turn sent whole feeds only its new message",
];

#[test]
fn the_fake_passes_each_check_of_a_plain_turn() {
    let server = Server::start(Config::default()).unwrap();
    let r = run(
        Opts {
            url: server.url(),
            restart: None,
            model: None,
        },
        false,
    );
    assert!(failures(&r).is_empty(), "{:#?}", failures(&r));
    for name in PLAIN {
        assert!(
            r.checks.iter().any(|c| c.name == name && c.status == Status::Ok),
            "{name} did not pass: {:?}",
            r.checks
                .iter()
                .filter(|c| c.name == name)
                .map(|c| (&c.status, &c.detail))
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn a_server_that_loses_the_head_of_an_unmarked_reply_fails_the_plain_turn_checks() {
    let server = Server::start(Config {
        lose_plain_heads: true,
        ..Config::default()
    })
    .unwrap();
    let r = run(
        Opts {
            url: server.url(),
            restart: None,
            model: None,
        },
        false,
    );
    let failed = failures(&r);
    for name in PLAIN {
        assert!(
            failed.iter().any(|f| f.starts_with(name)),
            "{name} did not fail: {failed:#?}"
        );
    }
    // The message says what the server did and what the contract asks.
    let head = failed.iter().find(|f| f.starts_with(PLAIN[0])).unwrap();
    assert!(
        head.contains("returned head null")
            && head.contains("no snap")
            && head.contains("the contract asks for a snapshot id"),
        "{head}"
    );
    let next = failed.iter().find(|f| f.starts_with(PLAIN[1])).unwrap();
    assert!(
        next.contains("fed the first reply") && next.contains("the contract asks it to keep at least"),
        "{next}"
    );
    // Nothing else fails: the fault is one fault.
    assert_eq!(failed.len(), 3, "{failed:#?}");
}

#[test]
fn the_fake_passes_the_checks_of_layer_loops() {
    let server = Server::start(Config::default()).unwrap();
    let r = run(
        Opts {
            url: server.url(),
            restart: None,
            model: None,
        },
        false,
    );
    assert!(failures(&r).is_empty(), "{:#?}", failures(&r));
    for name in [
        "a loop with count 1 gives the numbers of no loop",
        "a loop with count 1 still has model state of its own",
        "a loop with count 2 never reuses the plain model state",
        "an equal loop shares its model state",
        "loop: null beside parent drops the parent's loop",
        "a build with a count of 5 is a 400 naming loop.count",
        "a build with more extra runs than extra_runs is a 400 naming loop",
        "raw reads with a count of 0 are a 400 naming contexts[1].loop.count",
        "a control vector request with a looped context is a 400 naming positive[0].loop",
    ] {
        assert!(
            r.checks.iter().any(|c| c.name == name && c.status == Status::Ok),
            "{name}: {:?}",
            r.checks.iter().find(|c| c.name == name)
        );
    }
}

#[test]
fn the_fake_passes_as_a_model_without_layer_loops() {
    let server = Server::start(Config {
        models: vec![
            FakeModel::ready("nagaya-toy-1", 0),
            FakeModel::without_layer_loops("nagaya-toy-plain", 3),
        ],
        ..Config::default()
    })
    .unwrap();
    let r = run(
        Opts {
            url: server.url(),
            restart: None,
            model: Some("nagaya-toy-plain".into()),
        },
        false,
    );
    assert!(failures(&r).is_empty(), "{:#?}", failures(&r));
    let name = "a build with a loop to a model without layer_loops is a 400 naming loop";
    assert!(
        r.checks.iter().any(|c| c.name == name && c.status == Status::Ok),
        "{name}: {:?}",
        r.checks.iter().find(|c| c.name == name)
    );
    assert!(
        r.checks
            .iter()
            .any(|c| c.name == "layer loops" && c.status == Status::Skip)
    );
}

#[test]
fn the_fake_passes_the_checks_of_cycles() {
    let server = Server::start(Config::default()).unwrap();
    let r = run(
        Opts {
            url: server.url(),
            restart: None,
            model: None,
        },
        false,
    );
    assert!(failures(&r).is_empty(), "{:#?}", failures(&r));
    for name in [
        "cycles has 1 <= min <= default <= max and a span with start below end",
        "cycles at the default gives the numbers of no cycles",
        "a context at another count gives other numbers",
        "cycles at the default shares the model state of no cycles",
        "a context with cycles and one without are two records",
        "another count never shares model state with the default",
        "an equal count shares its model state",
        "cycles: null beside parent drops the parent's count",
        "a build with a count of 6, above the most is a 400 naming cycles",
        "a build with a count of 0, below the least is a 400 naming cycles",
        "a build with cycles that is not a whole number is a 400 naming cycles",
        "raw reads with a count above the most are a 400 naming contexts[1].cycles",
        "a control vector request with cycles is a 400 naming positive[0].cycles",
        "a build with a loop and cycles is a 400 naming cycles",
        "a build with a bad loop and cycles is a 400 naming loop.count, the member's own check first",
    ] {
        assert!(
            r.checks.iter().any(|c| c.name == name && c.status == Status::Ok),
            "{name}: {:?}",
            r.checks.iter().find(|c| c.name == name)
        );
    }
}

#[test]
fn the_fake_passes_as_a_model_without_cycles() {
    let server = Server::start(Config {
        models: vec![
            FakeModel::ready("nagaya-toy-1", 0),
            FakeModel::without_cycles("nagaya-toy-plain", 3),
        ],
        ..Config::default()
    })
    .unwrap();
    let r = run(
        Opts {
            url: server.url(),
            restart: None,
            model: Some("nagaya-toy-plain".into()),
        },
        false,
    );
    assert!(failures(&r).is_empty(), "{:#?}", failures(&r));
    for name in [
        "a build with cycles to a model without cycles is a 400 naming cycles",
        "a count of 0 to a model without cycles is refused for the capability first",
    ] {
        assert!(
            r.checks.iter().any(|c| c.name == name && c.status == Status::Ok),
            "{name}: {:?}",
            r.checks.iter().find(|c| c.name == name)
        );
    }
    assert!(r.checks.iter().any(|c| c.name == "cycles" && c.status == Status::Skip));
}
