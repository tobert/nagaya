"""A small client of the nagaya's council v2 and lab routes, for the cartridge and swarm demos (milestone 29 steps 5
and 6). It uses the standard library only. Each call returns the decoded JSON body, or raises `Refused` with the
status and the error body of the server.

The demos talk to one nagaya at `NAGAYA_URL` (default `http://127.0.0.1:8191`) that serves Inkling 2 on a B70.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

CARTRIDGE_MIME = "application/vnd.nagaya.cartridge"
DEFAULT_URL = "http://127.0.0.1:8191"


class Refused(Exception):
    """A response that is not a 2xx: the status and the error object of the body."""

    def __init__(self, status: int, body: object):
        self.status = status
        self.body = body
        error = body.get("error", {}) if isinstance(body, dict) else {}
        super().__init__(f"{status} {error.get('param') or ''}: {error.get('message') or body}")


@dataclass
class Call:
    """One request and the seconds that it took, for the report of a demo."""

    route: str
    seconds: float


@dataclass
class Client:
    url: str = field(default_factory=lambda: os.environ.get("NAGAYA_URL", DEFAULT_URL))
    timeout: float = 3600.0
    calls: list[Call] = field(default_factory=list)

    def _send(self, method: str, route: str, body: bytes | None, mime: str) -> object:
        request = urllib.request.Request(self.url + route, data=body, method=method, headers={"content-type": mime})
        started = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as reply:
                raw = reply.read()
        except urllib.error.HTTPError as error:
            raw = error.read()
            try:
                decoded = json.loads(raw)
            except ValueError:
                decoded = raw.decode(errors="replace")
            raise Refused(error.code, decoded) from None
        finally:
            self.calls.append(Call(route, time.monotonic() - started))
        return json.loads(raw) if raw else None

    def post(self, route: str, body: dict) -> dict:
        return self._send("POST", route, json.dumps(body).encode(), "application/json")

    def get(self, route: str) -> dict:
        return self._send("GET", route, None, "application/json")

    def put(self, route: str, body: dict) -> dict:
        return self._send("PUT", route, json.dumps(body).encode(), "application/json")

    def delete(self, route: str) -> object:
        return self._send("DELETE", route, None, "application/json")

    # ---- council v2

    def build(self, model: str, context: dict, dry_run: bool = False) -> dict:
        """Build and hold a context. The response names its `head` snapshot and its `usage`."""
        return self.post("/council/v2/contexts", {"model": model, "dry_run": dry_run, "context": context})

    def generate(self, model: str, context: dict, max_tokens: int, temperature: float = 0.0, seed: int | None = None) -> dict:
        sample: dict = {"temperature": temperature}
        if seed is not None:
            sample["seed"] = seed
        body: dict = {"model": model, "context": context, "max_tokens": max_tokens, "sample": sample}
        return self.post("/council/v2/generations", body)

    def snapshot(self, snapshot_id: str) -> dict:
        return self.get(f"/council/v2/snapshots/{snapshot_id}")

    def keep(self, owner: str, ids: list[str], expires_in_s: int = 3600) -> dict:
        return self.put(f"/council/v2/keeps/{owner}", {"objects": ids, "ttl_s": expires_in_s})

    def keeps(self, owner: str) -> dict:
        return self.get(f"/council/v2/keeps/{owner}")

    def drop_keep(self, owner: str) -> object:
        return self.delete(f"/council/v2/keeps/{owner}")

    def object_head(self, object_id: str) -> int:
        """The status of a ranged GET of one byte: 206 or 200 while the store holds the object."""
        request = urllib.request.Request(
            self.url + f"/council/v2/objects/{object_id}", headers={"range": "bytes=0-0"}, method="GET"
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as reply:
                return reply.status
        except urllib.error.HTTPError as error:
            return error.code

    # ---- the lab

    def export(self, model: str, snapshot: str, after: str) -> dict:
        """Seal the positions of `snapshot` after `after` as a cartridge object (`docs/lab.md`)."""
        return self.post("/nagaya/v1/lab/cartridges", {"model": model, "snapshot": snapshot, "after": after})


def user(text: str, snap: bool = False) -> dict:
    message: dict = {"role": "user", "content": text}
    if snap:
        message["snap"] = True
    return message


def assistant(text: str, snap: bool = False) -> dict:
    message: dict = {"role": "assistant", "content": text}
    if snap:
        message["snap"] = True
    return message


def cartridge(exported: dict) -> dict:
    """The cartridge part of an export, for the content of a message."""
    return {"type": "cartridge", "id": exported["id"], "source_digest": exported["source_digest"]}


def text(value: str) -> dict:
    return {"type": "text", "text": value}


def context(messages: list[dict], thinking: bool = False) -> dict:
    return {"thinking": thinking, "messages": messages}


def reply_text(generated: dict) -> str:
    """The content of a generation, or its reasoning when the content is empty (the budget ended in the thought)."""
    return generated.get("content") or ""


# The header and the end marker that the chat template writes around a message of one text part
# (docs/lab.md, "drop_start and drop_end"). An export drops them, so the cartridge holds the content alone.
CONTENT_DROP = {"drop_start": 2, "drop_end": 1}


def export_content(client: Client, model: str, child: dict, parent: dict) -> dict:
    """The cartridge of the content of the last message of `child`, the build after `parent`."""
    return client.post(
        "/nagaya/v1/lab/cartridges",
        {"model": model, "snapshot": child["head"], "after": parent["head"], **CONTENT_DROP},
    )


def compile_text(client: Client, model: str, header: str, body: str) -> tuple[dict, dict]:
    """A cartridge of `body`, read after the line `header`: two held builds and one export. It returns the export
    and the seconds of each part."""
    first = context([user(header, snap=True)])
    started = time.monotonic()
    parent = client.build(model, first)
    child = client.build(model, context([user(header, snap=True), user(body, snap=True)]))
    built = time.monotonic()
    exported = export_content(client, model, child, parent)
    done = time.monotonic()
    return exported, {"prefill_s": round(built - started, 2), "export_s": round(done - built, 2),
                      "positions": child["usage"]["prompt"]}


def member_note(client: Client, model: str, messages: list[dict], max_tokens: int, temperature: float,
                seed: int) -> tuple[str, dict, dict]:
    """One member of a swarm: it generates a note after `messages`, then the nagaya holds the context with the note as
    the reply, and the note's content is exported as a cartridge. It returns the note, the export and the seconds."""
    started = time.monotonic()
    generated = client.generate(model, context(messages), max_tokens, temperature=temperature, seed=seed)
    note = reply_text(generated).strip()
    if not note:
        raise RuntimeError(f"{model}: the member wrote no note within {max_tokens} tokens: {generated.get('finish')}")
    thought = time.monotonic()
    held = [dict(m, snap=True) for m in messages]
    parent = client.build(model, context(held))
    child = client.build(model, context(held + [assistant(note, snap=True)]))
    exported = export_content(client, model, child, parent)
    done = time.monotonic()
    return note, exported, {
        "generate_s": round(thought - started, 2),
        "hold_and_export_s": round(done - thought, 2),
        "reasoning_tokens": generated["usage"].get("reasoning", 0),
        "completion_tokens": generated["usage"].get("completion", 0),
    }
