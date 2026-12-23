use std::time::{Duration, Instant};

use nagaya_api::spec_id_of;
use serde_json::{Value, json};

use crate::{Restart, Suite, num};

impl Suite {
    /// Restarts the server and checks that held specs and pinned snapshots survive.
    pub(crate) fn restart(&mut self, restart: &mut Restart) {
        let name = "specs and pins survive a restart";
        let spec = self.gate_spec("restart");
        let Some(held) = self.expect(
            "restart: spec post succeeds",
            "POST",
            "/v1/nagaya/specs",
            Some(spec.clone()),
            200,
        ) else {
            return;
        };
        let spec_id = held["spec_id"].as_str().unwrap_or("").to_string();
        let ctx = self.ctx(self.opening("restart"));
        let Some(b) = self.build("restart: build succeeds", &ctx, false) else {
            return;
        };
        let head = b["head"].as_str().unwrap_or("").to_string();
        let owner = format!("nagaya-api-conformance-restart-{}", self.nonce);
        let pinned = self.has(nagaya_api::identity::Capability::Pins);
        if pinned
            && self
                .expect(
                    "restart: pin succeeds",
                    "PUT",
                    &format!("/v1/nagaya/pins/{}", owner),
                    Some(json!({"snapshots": [head], "ttl_s": 600})),
                    200,
                )
                .is_none()
        {
            return;
        }
        let objects = self.has(nagaya_api::identity::Capability::Objects);
        let object = self.object_bytes("restart");
        let keeper = format!("nagaya-api-conformance-restart-{}", self.nonce);
        if objects {
            let Some(id) = self.put_object("restart: object put succeeds", &object, "audio/wav") else {
                return;
            };
            if self
                .expect(
                    "restart: keep succeeds",
                    "PUT",
                    &format!("/v1/nagaya/keeps/{}", keeper),
                    Some(json!({"objects": [id], "ttl_s": 600})),
                    200,
                )
                .is_none()
            {
                return;
            }
        }
        let req = json!({"spec_id": spec_id, "case": "git push origin main", "contexts": [ctx]});
        let before = self.expect(
            "restart: decision succeeds",
            "POST",
            "/v1/nagaya/decisions",
            Some(req.clone()),
            200,
        );
        let identity_before = self
            .identity
            .as_ref()
            .and_then(|i| serde_json::to_value(i).ok())
            .map(without_status);
        let model = self.model_name();

        let result = match restart {
            Restart::Command(cmd) => match std::process::Command::new("sh").arg("-c").arg(&*cmd).status() {
                Ok(s) if s.success() => Ok(()),
                Ok(s) => Err(format!("`{}` exited with {}", cmd, s)),
                Err(e) => Err(format!("`{}`: {}", cmd, e)),
            },
            Restart::Hook(f) => f(),
        };
        if let Err(e) = result {
            self.r.fail(name, format!("the restart command failed: {}", e));
            return;
        }
        let deadline = Instant::now() + Duration::from_secs(300);
        // The server is back when identity reports the checked served model ready.
        let back = loop {
            if let Ok((200, v)) = self.http.call("GET", "/v1/nagaya/identity", None) {
                let ready = v["models"]
                    .as_array()
                    .is_some_and(|ms| ms.iter().any(|m| m["model"] == json!(model) && m["status"] == "ready"));
                if ready {
                    break Some(without_status(v));
                }
            }
            if Instant::now() > deadline {
                break None;
            }
            std::thread::sleep(Duration::from_millis(500));
        };
        let Some(identity_after) = back else {
            self.r.fail(
                name,
                format!(
                    "the server did not report {} ready within 300 seconds of the restart",
                    model
                ),
            );
            return;
        };
        self.r.ok_with("the server answers again after the restart", "");
        self.r.check(
            "identity, apart from status, is unchanged by a restart",
            identity_before.as_ref() == Some(&identity_after),
            (&identity_before, &identity_after),
        );

        if let Some(g) = self.expect(
            "restart: spec get succeeds",
            "GET",
            &format!("/v1/nagaya/specs/{}", spec_id),
            None,
            200,
        ) {
            self.r.check(
                "a held spec survives a restart",
                g["spec"] == spec && Some(g["spec_id"].as_str().unwrap_or("")) == spec_id_of(&spec).ok().as_deref(),
                &g,
            );
        }
        if let Some(record) = b["context"].as_str()
            && let Some(g) = self.expect(
                "restart: record get succeeds",
                "GET",
                &format!("/v1/nagaya/contexts/{}", record),
                None,
                200,
            )
        {
            self.r.check(
                "a context record survives a restart",
                g["id"] == b["context"] && g["context"]["messages"] == ctx["messages"],
                &g,
            );
        }
        if pinned {
            if let Some(p) = self.expect(
                "restart: pins list succeeds",
                "GET",
                &format!("/v1/nagaya/pins/{}", owner),
                None,
                200,
            ) {
                let ids: Vec<&str> = p["snapshots"]
                    .as_array()
                    .map(|a| {
                        a.iter()
                            .filter_map(|e| e.as_str().or_else(|| e["id"].as_str()))
                            .collect()
                    })
                    .unwrap_or_default();
                self.r.check(
                    "an owner's pins survive a restart",
                    ids == [head.as_str()] && num(&p["expires_in_s"]) > 0,
                    &p,
                );
            }
            if let Some(s) = self.expect(
                "restart: snapshot info succeeds",
                "GET",
                &format!("/v1/nagaya/snapshots/{}", head),
                None,
                200,
            ) {
                self.r.check(
                    "a pinned snapshot survives a restart",
                    num(&s["tokens"]) == num(&b["usage"]["prompt"]),
                    &s,
                );
            }
            if let Some(again) = self.build(
                "restart: build again succeeds",
                &self.ctx(self.opening("restart")),
                false,
            ) {
                self.r.check(
                    "a context whose head is pinned feeds 0 tokens after a restart",
                    num(&again["usage"]["fed"]) == 0 && again["head"] == b["head"],
                    &again,
                );
            }
        } else {
            self.r.skip(
                "pins survive a restart",
                "the server does not declare the pins capability",
            );
        }
        if objects {
            let id = nagaya_api::content_id(&object);
            if let Some(g) = self.send_bytes(
                "restart: kept object get succeeds",
                "GET",
                &format!("/v1/nagaya/objects/{}", id),
                None,
                &[],
            ) {
                self.r.check(
                    "a kept object survives a restart bit for bit",
                    g.status == 200 && g.body == object && g.header("content-type") == Some("audio/wav"),
                    (g.status, g.body.len()),
                );
            }
            if let Some(k) = self.expect(
                "restart: keep list succeeds",
                "GET",
                &format!("/v1/nagaya/keeps/{}", keeper),
                None,
                200,
            ) {
                self.r.check(
                    "an owner's keeps survive a restart",
                    k["objects"] == json!([id]) && num(&k["expires_in_s"]) > 0,
                    &k,
                );
            }
            self.expect(
                "restart: keep cleanup",
                "DELETE",
                &format!("/v1/nagaya/keeps/{}", keeper),
                None,
                204,
            );
        } else {
            self.r.skip(
                "kept objects survive a restart",
                "the server does not declare the objects capability",
            );
        }
        if let (Some(before), Some(after)) = (
            before,
            self.expect(
                "restart: decision again succeeds",
                "POST",
                "/v1/nagaya/decisions",
                Some(req),
                200,
            ),
        ) {
            self.r.check(
                "a decision replays bit for bit across a restart",
                before["reads"][0]["answers"] == after["reads"][0]["answers"] && before["answers"] == after["answers"],
                (&before["answers"], &after["answers"]),
            );
        }
        if pinned {
            self.expect(
                "restart: unpin succeeds",
                "DELETE",
                &format!("/v1/nagaya/pins/{}", owner),
                None,
                204,
            );
        }
        self.expect(
            "restart: spec cleanup",
            "DELETE",
            &format!("/v1/nagaya/specs/{}", spec_id),
            None,
            204,
        );
    }
}

/// Identity with each served model's status removed, which a restart may change.
fn without_status(mut v: Value) -> Value {
    for m in v["models"].as_array_mut().into_iter().flatten() {
        if let Some(o) = m.as_object_mut() {
            o.remove("status");
        }
    }
    v
}
