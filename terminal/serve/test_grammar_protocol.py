"""Unit and HTTP protocol tests for Strata's XGrammar constrained decoding integration."""
from __future__ import annotations

import base64
import json
import os
import socket
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import (  # noqa: E402
    ChatTemplate,
    Hy4OutputParser,
    InklingOutputParser,
    JsonOutputParser,
    Ling32OutputParser,
    OutputParser,
)
from serve.grammar_dialect import (  # noqa: E402
    JsonToolDialect,
    PlainJsonDialect,
    QwenXmlDialect,
    XmlKvDialect,
    dialect_for_name,
    dialect_for_service,
)
from serve.server import ByteTokenizer, Service, StrataEngine, _grammar_enabled, serve  # noqa: E402
from serve.structured import build_grammar_spec, prepare_format  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _b64url_decode(s: str) -> str:
    pad = "=" * ((4 - len(s) % 4) % 4)
    return base64.urlsafe_b64decode((s + pad).encode("ascii")).decode("utf-8")


class GrammarTokenizer(ByteTokenizer):
    """ByteTokenizer with single-token Qwen4 thinking and tool-call specials."""
    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>", "<tool_call>", "</tool_call>"]
    ALWAYS = tuple(getattr(ByteTokenizer, "ALWAYS", ())) + ("<think>", "</think>", "<tool_call>", "</tool_call>")


class GrammarMockEngine:
    """In-memory mock engine mimicking READY ... grammar, streaming, truncation, and ERR grammar."""

    def __init__(self, tok: GrammarTokenizer, tokens: list[int] | None = None, *, err: str | None = None):
        self.tok = tok
        self.max_context = 4096
        self.can_grammar = True
        self.can_hold = False
        self.can_hold_batch = False
        self.batch = 0
        self.tokens = list(tokens or [])
        self.err = err
        self.last: dict = {}
        self.calls: list[dict] = []
        self.end = set(tok.encode("<|im_end|>", parse_special=True))

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        prompt = list(ids)
        self.calls.append({
            "prompt": prompt,
            "decoded_prompt": self.tok.decode(prompt),
            "max_new": max_new,
            "sampling": sampling,
        })
        if self.err is not None:
            raise ValueError(self.err)
        sent: list[int] = []
        finish = "length"
        for t in self.tokens[:max_new]:
            sent.append(t)
            yield t
            if t in self.end:
                finish = "stop"
                break
        self.last = {
            "finish": finish,
            "reused": 0,
            "prompt_read": len(prompt),
            "generated": len(sent),
        }

    def check_grammar(self, sampling, cancel=None):
        del cancel
        if getattr(self, "can_grammar", False) and sampling.get("_strata_grammar") and self.err is not None:
            raise ValueError(self.err)


class StructuredGrammarHelpersTest(unittest.TestCase):
    def test_prepare_format_allow_any_root_and_inject_prompt(self):
        msgs = [{"role": "user", "content": "hi"}]
        rf_array = {
            "type": "json_schema",
            "json_schema": {"name": "items", "schema": {"type": "array", "items": {"type": "integer"}}},
        }
        with self.assertRaises(ValueError):
            prepare_format(rf_array, msgs)

        for root_schema in (
            {"type": "array", "items": {"type": "integer"}},
            {"type": "string", "minLength": 1},
            {"enum": ["red", "green"]},
            {"type": "integer"},
        ):
            rf = {"type": "json_schema", "json_schema": {"name": "root", "schema": root_schema}}
            out_msgs, _ = prepare_format(rf, msgs, allow_any_root=True, inject_prompt=False)
            self.assertEqual(out_msgs, msgs)

        out_inj, _ = prepare_format(rf_array, msgs, allow_any_root=True, inject_prompt=True)
        self.assertEqual(out_inj[0]["role"], "system")
        self.assertIn("OUTPUT FORMAT REQUIREMENT", out_inj[0]["content"])

    def test_build_grammar_spec_modes_and_tool_choices(self):
        spec_obj = build_grammar_spec({"type": "json_object"}, think_end_id=248069)
        self.assertEqual(spec_obj, {"grammar_mode": "json_object", "grammar_after": 248069})

        schema = {"type": "array", "items": {"type": "string"}}
        spec_schema = build_grammar_spec(
            {"type": "json_schema", "json_schema": {"name": "arr", "schema": schema}},
            think_end_id=248069,
        )
        self.assertEqual(spec_schema["grammar_after"], 248069)
        self.assertEqual(json.loads(_b64url_decode(spec_schema["grammar_schema"])), schema)

        tools = [
            {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}},
            {"name": "get_time", "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}}},
        ]
        rf = {"type": "json_schema", "json_schema": {"name": "ans", "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}}}}

        # tool_choice="none" -> pure JSON, no tool tag
        spec_none = build_grammar_spec(rf, tools, ("none", None), think_end_id=248069, tool_call_id=248058, tool_call_end_id=248059)
        self.assertIn("grammar_schema", spec_none)
        self.assertNotIn("grammar_tag", spec_none)

        # tool_choice="required" -> strict qwen_xml StructuralTag (plus, no unbounded trailing ws), no JSON union
        spec_req = build_grammar_spec(rf, tools, ("required", None), think_end_id=248069, tool_call_id=248058, tool_call_end_id=248059)
        tag_req = json.loads(_b64url_decode(spec_req["grammar_tag"]))
        self.assertEqual(tag_req["type"], "structural_tag")
        self.assertEqual(tag_req["format"]["type"], "plus")
        tag_req_str = json.dumps(tag_req)
        self.assertIn("qwen_xml", tag_req_str)
        self.assertIn("<function=get_weather>", tag_req_str)
        self.assertIn("[ \\\\t\\\\n\\\\r]{0,4}", tag_req_str)
        self.assertNotIn("\\n<function=get_weather>\\n", tag_req_str)
        self.assertIn("<function=get_time>", tag_req_str)
        self.assertIn("248058", tag_req_str)

        # tool_choice="named" -> only selected tool; unknown tool name raises ValueError
        spec_named = build_grammar_spec(rf, tools, ("named", "get_weather"), think_end_id=248069, tool_call_id=248058, tool_call_end_id=248059)
        tag_named_str = _b64url_decode(spec_named["grammar_tag"])
        self.assertIn("<function=get_weather>", tag_named_str)
        self.assertNotIn("<function=get_time>", tag_named_str)
        with self.assertRaises(ValueError):
            build_grammar_spec(rf, tools, ("named", "missing_tool"), think_end_id=248069)

        # tool_choice="auto" -> union (<tool_call>+ OR [lead_ws, json_schema])
        spec_auto = build_grammar_spec(rf, tools, ("auto", None), think_end_id=248069, tool_call_id=248058, tool_call_end_id=248059)
        tag_auto = json.loads(_b64url_decode(spec_auto["grammar_tag"]))
        self.assertEqual(tag_auto["format"]["type"], "or")
        self.assertEqual(len(tag_auto["format"]["elements"]), 2)
        self.assertEqual(tag_auto["format"]["elements"][0]["type"], "plus")
        json_branch_els = tag_auto["format"]["elements"][1]["elements"]
        self.assertEqual(len(json_branch_els), 2)
        self.assertEqual(json_branch_els[0]["pattern"], "[ \\t\\n\\r]{0,4}")
        self.assertEqual(json_branch_els[1]["type"], "json_schema")
        self.assertEqual(json_branch_els[1]["style"], "json")

    def test_sampling_keys_serialization(self):
        gram = {
            "grammar_mode": "json_object",
            "grammar_after": 248069,
            "grammar_from": 42,
        }
        keys = StrataEngine.sampling_keys({"temperature": 0.6, "_strata_grammar": gram})
        self.assertIn(" grammar_mode=json_object", keys)
        self.assertIn(" grammar_after=248069", keys)
        self.assertIn(" grammar_from=42", keys)

        for flag in ("hy4", "inkling", "ling32", "split", "nemochonk"):
            emitted = StrataEngine.sampling_keys({"temperature": 0.6, "_strata_grammar": gram}, **{flag: True})
            self.assertIn(" grammar_mode=json_object", emitted, f"grammar key missing when {flag}=True")
            self.assertIn(" grammar_after=248069", emitted, f"grammar_after missing when {flag}=True")
            self.assertIn(" grammar_from=42", emitted, f"grammar_from missing when {flag}=True")
            omitted = StrataEngine.sampling_keys({"temperature": 0.6}, **{flag: True})
            self.assertNotIn("grammar_", omitted, f"unexpected grammar key when _strata_grammar absent ({flag}=True)")


class GrammarHttpProtocolTest(unittest.TestCase):
    def _start_server(self, reply_text: str | None = None, *, err: str | None = None,
                      can_grammar: bool = True, finish_override: str | None = None):
        tok = GrammarTokenizer()
        toks = tok.encode((reply_text or "") + "<|im_end|>", parse_special=True) if reply_text is not None else []
        engine = GrammarMockEngine(tok, toks, err=err)
        engine.can_grammar = can_grammar
        if finish_override is not None:
            orig_gen = engine.generate
            def _wrapped(ids, max_new, sampling, cancel, embeddings=None):
                for t in orig_gen(ids, max_new, sampling, cancel, embeddings):
                    yield t
                engine.last["finish"] = finish_override
            engine.generate = _wrapped
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        return engine, svc, base

    def _post(self, base: str, path: str, body: dict):
        req = urllib.request.Request(
            base + path,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                return resp.status, resp.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode("utf-8")

    def test_chat_prompt_cache_default_and_opt_in_inject(self):
        engine, _, base = self._start_server("</think>\n\n[1,2]")
        payload = {
            "model": "m",
            "messages": [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": "list"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "nums", "schema": {"type": "array", "items": {"type": "integer"}}},
            },
            "max_tokens": 64,
        }
        code, raw = self._post(base, "/v1/chat/completions", payload)
        self.assertEqual(code, 200, raw)
        body = json.loads(raw)
        self.assertEqual(body["choices"][0]["message"]["content"], "[1,2]")
        self.assertNotIn("OUTPUT FORMAT REQUIREMENT", engine.calls[-1]["decoded_prompt"])
        gram = engine.calls[-1]["sampling"].get("_strata_grammar")
        self.assertIsInstance(gram, dict)
        self.assertIn("grammar_schema", gram)

        # Opt-in via request flag
        code, raw = self._post(base, "/v1/chat/completions", {**payload, "strata_grammar_prompt_inject": True})
        self.assertEqual(code, 200, raw)
        self.assertIn("OUTPUT FORMAT REQUIREMENT", engine.calls[-1]["decoded_prompt"])

        # Opt-in via env var
        old = os.environ.get("STRATA_GRAMMAR_PROMPT_INJECT")
        os.environ["STRATA_GRAMMAR_PROMPT_INJECT"] = "1"
        try:
            code, raw = self._post(base, "/v1/chat/completions", payload)
            self.assertEqual(code, 200, raw)
            self.assertIn("OUTPUT FORMAT REQUIREMENT", engine.calls[-1]["decoded_prompt"])
        finally:
            if old is None:
                os.environ.pop("STRATA_GRAMMAR_PROMPT_INJECT", None)
            else:
                os.environ["STRATA_GRAMMAR_PROMPT_INJECT"] = old

    def test_true_streaming_and_truncation_chat_and_responses(self):
        # Reply with NO closing brace / long output cut cleanly at max_tokens=4 (after </think>)
        engine, _, base = self._start_server("</think>{\"a\":123456}")

        # Chat streaming + truncation -> content deltas streamed, finish_reason="length", HTTP 200 (not 502)
        code, raw = self._post(base, "/v1/chat/completions", {
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "json_object"},
            "max_tokens": 5,
            "stream": True,
        })
        self.assertEqual(code, 200, raw)
        events = []
        for line in raw.splitlines():
            if line.startswith("data: ") and line != "data: [DONE]":
                events.append(json.loads(line[6:]))
        content_chunks = [e["choices"][0]["delta"].get("content", "") for e in events if e["choices"]]
        self.assertTrue("".join(content_chunks).startswith("{\"a\""))
        self.assertGreater(sum(1 for c in content_chunks if c), 1, "expected true incremental deltas")
        self.assertEqual(events[-1]["choices"][0]["finish_reason"], "length")

        # Responses non-streaming truncation -> status="incomplete" (not 502)
        code, raw = self._post(base, "/v1/responses", {
            "model": "m",
            "input": "hi",
            "text": {"format": {"type": "json_object"}},
            "max_output_tokens": 5,
            "stream": False,
        })
        self.assertEqual(code, 200, raw)
        resp_obj = json.loads(raw)
        self.assertEqual(resp_obj["status"], "incomplete")

        # Responses streaming truncation -> deltas streamed + response.incomplete
        code, raw = self._post(base, "/v1/responses", {
            "model": "m",
            "input": "hi",
            "text": {"format": {"type": "json_object"}},
            "max_output_tokens": 5,
            "stream": True,
        })
        self.assertEqual(code, 200, raw)
        self.assertIn("event: response.output_text.delta", raw)
        self.assertIn("event: response.incomplete", raw)
        self.assertNotIn("structured_output_failed", raw)

    def test_err_grammar_returns_http_400_everywhere(self):
        _, _, base = self._start_server(err="grammar: invalid structural tag")
        for stream in (False, True):
            code, raw = self._post(base, "/v1/chat/completions", {
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "response_format": {"type": "json_object"},
                "stream": stream,
            })
            self.assertEqual(code, 400, f"chat stream={stream}: {raw}")
            self.assertIn("grammar:", raw)

            code, raw = self._post(base, "/v1/responses", {
                "model": "m",
                "input": "hi",
                "text": {"format": {"type": "json_object"}},
                "stream": stream,
            })
            self.assertEqual(code, 400, f"responses stream={stream}: {raw}")
            self.assertIn("grammar:", raw)

        # Raw HTTP read until EOF must see only ONE HTTP status line (no trailing 200 SSE stream on error)
        port = int(base.rsplit(":", 1)[1])
        body_bytes = json.dumps({
            "model": "m",
            "input": "hi",
            "text": {"format": {"type": "json_object"}},
            "stream": True,
        }).encode("utf-8")
        req_bytes = (
            f"POST /v1/responses HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body_bytes)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii") + body_bytes
        chunks = []
        with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
            sock.sendall(req_bytes)
            while True:
                data = sock.recv(4096)
                if not data:
                    break
                chunks.append(data)
        wire = b"".join(chunks).decode("utf-8", errors="replace")
        self.assertEqual(wire.count("HTTP/1."), 1, f"unexpected multiple HTTP responses:\n{wire}")
        self.assertTrue(wire.startswith("HTTP/1.0 400") or wire.startswith("HTTP/1.1 400"), wire)
        self.assertNotIn("response.created", wire)

    def test_required_tool_choice_with_response_format_clears_raw_force(self):
        engine, _, base = self._start_server("</think><tool_call>\n<function=ping>\n</function>\n</tool_call>")
        code, raw = self._post(base, "/v1/chat/completions", {
            "model": "m",
            "messages": [{"role": "user", "content": "call ping"}],
            "tools": [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}],
            "tool_choice": "required",
            "response_format": {"type": "json_object"},
            "max_tokens": 64,
        })
        self.assertEqual(code, 200, raw)
        call = engine.calls[-1]
        assistant_tail = call["decoded_prompt"].rsplit("<|im_start|>assistant", 1)[-1]
        self.assertNotIn("<tool_call>", assistant_tail)
        self.assertIn("grammar_tag", call["sampling"]["_strata_grammar"])

        # Same check on /v1/responses
        code, raw = self._post(base, "/v1/responses", {
            "model": "m",
            "input": "call ping",
            "tools": [{"type": "function", "name": "ping", "parameters": {"type": "object"}}],
            "tool_choice": {"type": "function", "name": "ping"},
            "text": {"format": {"type": "json_object"}},
            "max_output_tokens": 64,
        })
        self.assertEqual(code, 200, raw)
        call = engine.calls[-1]
        assistant_tail = call["decoded_prompt"].rsplit("<|im_start|>assistant", 1)[-1]
        self.assertNotIn("<tool_call>", assistant_tail)
        self.assertIn("grammar_tag", call["sampling"]["_strata_grammar"])

    def test_non_thinking_omits_grammar_after(self):
        engine, _, base = self._start_server('{"ok":true}')
        for body in (
            {
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "response_format": {"type": "json_object"},
                "reasoning_effort": "none",
                "max_tokens": 32,
            },
            {
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "response_format": {"type": "json_object"},
                "chat_template_kwargs": {"enable_thinking": False},
                "max_tokens": 32,
            },
        ):
            code, raw = self._post(base, "/v1/chat/completions", body)
            self.assertEqual(code, 200, raw)
            gram = engine.calls[-1]["sampling"].get("_strata_grammar")
            self.assertIsInstance(gram, dict)
            self.assertNotIn("grammar_after", gram)

    def test_lazy_load_enables_grammar_before_format_check(self):
        tok = GrammarTokenizer()
        toks = tok.encode("</think>[1,2]<|im_end|>", parse_special=True)
        engine = GrammarMockEngine(tok, toks)
        engine.can_grammar = False
        engine.alive = lambda: engine.can_grammar
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.load = lambda: setattr(engine, "can_grammar", True)
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"

        # Non-object root would fail 400 if checked before svc.load()!
        code, raw = self._post(base, "/v1/chat/completions", {
            "model": "m",
            "messages": [{"role": "user", "content": "list"}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "arr", "schema": {"type": "array", "items": {"type": "integer"}}}},
            "max_tokens": 32,
        })
        self.assertEqual(code, 200, raw)
        self.assertEqual(json.loads(raw)["choices"][0]["message"]["content"], "[1,2]")

    def test_queue_ping_before_err_grammar_still_returns_400_on_stream(self):
        # With CHECK_GRAMMAR, bad grammars fail HTTP 400 immediately BEFORE SSE headers or FIFO wait.
        import threading, time
        import serve.server as srv_mod
        _, svc, base = self._start_server(err="grammar: bad grammar under contention")
        svc.fifo.acquire()
        def _release():
            time.sleep(0.15)
            svc.fifo.release()
        old_beat = srv_mod.QUEUE_BEAT_S
        srv_mod.QUEUE_BEAT_S = 0.02
        try:
            for path, body in (
                ("/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "hi"}],
                                          "response_format": {"type": "json_object"}, "stream": True}),
                ("/v1/responses", {"model": "m", "input": "hi", "text": {"format": {"type": "json_object"}},
                                   "stream": True}),
            ):
                t = threading.Thread(target=_release, daemon=True)
                t.start()
                code, raw = self._post(base, path, body)
                self.assertEqual(code, 400, f"{path}: {raw}")
                self.assertIn("grammar:", raw)
                svc.fifo.acquire()
        finally:
            if not svc.fifo.acquire(blocking=False):
                pass
            try:
                svc.fifo.release()
            except RuntimeError:
                pass
            srv_mod.QUEUE_BEAT_S = old_beat

    def test_check_grammar_wire_protocol_ok_and_err(self):
        import io, threading
        eng = object.__new__(StrataEngine)
        eng.can_grammar = True
        eng.ended = False
        eng._gchk_mu = threading.Lock()
        eng._gchk_seq = 0
        eng._gchk_waiters = {}
        sent = []
        class _FakeStdin:
            def write(self, s): sent.append(s)
            def flush(self): pass
        eng.wlock = threading.Lock()
        eng.proc = type("P", (), {"stdin": _FakeStdin(), "poll": lambda self: None})()

        def _respond(status, msg=""):
            import time
            while not sent:
                time.sleep(0.005)
            rid = sent[-1].split()[1]
            with eng._gchk_mu:
                w = eng._gchk_waiters[rid]
                w[1] = (status, msg)
                w[0].set()

        t1 = threading.Thread(target=_respond, args=("ok",), daemon=True)
        t1.start()
        eng.check_grammar({"_strata_grammar": {"grammar_mode": "json_object"}})
        self.assertTrue(sent[-1].startswith("CHECK_GRAMMAR g1 grammar_mode=json_object"))

        sent.clear()
        t2 = threading.Thread(target=_respond, args=("err", "bad schema"), daemon=True)
        t2.start()
        with self.assertRaisesRegex(ValueError, "grammar: bad schema"):
            eng.check_grammar({"_strata_grammar": {"grammar_mode": "json_object"}})

        sent.clear()
        from serve.server import EngineDied
        t3 = threading.Thread(target=_respond, args=("died", "engine exited"), daemon=True)
        t3.start()
        with self.assertRaises(EngineDied):
            eng.check_grammar({"_strata_grammar": {"grammar_mode": "json_object"}})

    def test_runtime_grammar_error_returns_502_and_degraded_fallback_works(self):
        from serve.server import StructuredOutputError
        tok = GrammarTokenizer()
        toks = tok.encode("</think>{", parse_special=True)
        engine = GrammarMockEngine(tok, toks)
        orig_gen = engine.generate
        def _fail_runtime(ids, max_new, sampling, cancel, embeddings=None):
            if False:
                yield 0
            raise StructuredOutputError("grammar decoding failed at runtime")
        engine.generate = _fail_runtime
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"

        code, raw = self._post(base, "/v1/responses", {
            "model": "m", "input": "hi", "text": {"format": {"type": "json_object"}}, "stream": False,
        })
        self.assertEqual(code, 502, raw)

        # Degraded mode (can_grammar=False): falls back to prompt injection without grammar_mode
        eng2, _, base2 = self._start_server('</think>{"a":1}', can_grammar=False)
        code2, raw2 = self._post(base2, "/v1/chat/completions", {
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "json_object"},
            "max_tokens": 32,
        })
        self.assertEqual(code2, 200, raw2)
        self.assertIn("OUTPUT FORMAT REQUIREMENT", eng2.calls[-1]["decoded_prompt"])
        self.assertNotIn("_strata_grammar", eng2.calls[-1]["sampling"] or {})

    def test_pure_tools_required_named_and_auto(self):
        tc_xml = "</think>\n<tool_call>\n<function=get_weather>\n<parameter=city>\ntokyo\n</parameter>\n</function>\n</tool_call>"
        engine, _, base = self._start_server(tc_xml)
        tools = [
            {"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "get_weather", "parameters": {
                "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
        ]
        # required (Chat + Responses) -> sends grammar_tag without response_format
        for path, body in (
            ("/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "w"}],
                                      "tools": tools, "tool_choice": "required", "max_tokens": 64}),
            ("/v1/responses", {"model": "m", "input": "w",
                               "tools": [{"type": "function", "name": t["function"]["name"],
                                          "parameters": t["function"]["parameters"]} for t in tools],
                               "tool_choice": "required", "max_output_tokens": 64}),
        ):
            code, raw = self._post(base, path, body)
            self.assertEqual(code, 200, f"{path}: {raw}")
            gram = engine.calls[-1]["sampling"].get("_strata_grammar")
            self.assertIsInstance(gram, dict)
            self.assertIn("grammar_tag", gram)

        # named -> restricts structural tag to named function
        code, raw = self._post(base, "/v1/chat/completions", {
            "model": "m", "messages": [{"role": "user", "content": "w"}],
            "tools": tools, "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
            "max_tokens": 64,
        })
        self.assertEqual(code, 200, raw)
        gram = engine.calls[-1]["sampling"].get("_strata_grammar")
        self.assertIn("grammar_tag", gram)
        tag = json.loads(_b64url_decode(gram["grammar_tag"]))
        self.assertIn("get_weather", json.dumps(tag))
        self.assertNotIn("ping", json.dumps(tag))

        # auto without response_format and without strict=True -> unconstrained (no grammar keys)
        code, raw = self._post(base, "/v1/chat/completions", {
            "model": "m", "messages": [{"role": "user", "content": "w"}],
            "tools": tools, "tool_choice": "auto", "max_tokens": 64,
        })
        self.assertEqual(code, 200, raw)
        self.assertNotIn("_strata_grammar", engine.calls[-1]["sampling"] or {})

    def test_vllm_standard_auto_strict_tools_spec_and_http(self):
        tools_mixed = [
            {
                "name": "ping",
                "parameters": {"type": "object", "properties": {}},
            },
            {
                "name": "get_weather",
                "strict": True,
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            },
        ]

        # 1. Default auto without strict -> None
        self.assertIsNone(
            build_grammar_spec(
                None,
                [{"name": "ping", "parameters": {"type": "object"}}],
                ("auto", None),
                think_end_id=248069,
                tool_call_id=248058,
                tool_call_end_id=248059,
            )
        )

        # 2. Default auto with mixed [non-strict, strict=True] -> token_triggered_tags, qwen_xml only on strict tool
        spec_mixed = build_grammar_spec(
            None,
            tools_mixed,
            ("auto", None),
            think_end_id=248069,
            tool_call_id=248058,
            tool_call_end_id=248059,
        )
        self.assertIsNotNone(spec_mixed)
        self.assertEqual(spec_mixed["grammar_after"], 248069)
        tag_mixed = json.loads(_b64url_decode(spec_mixed["grammar_tag"]))
        fmt_mixed = tag_mixed["format"]
        self.assertEqual(fmt_mixed["type"], "token_triggered_tags")
        self.assertEqual(fmt_mixed["trigger_tokens"], [248058])
        self.assertEqual(fmt_mixed["exclude_tokens"], [248059])
        self.assertFalse(fmt_mixed["at_least_one"])
        self.assertFalse(fmt_mixed["stop_after_first"])
        func_els = fmt_mixed["tags"][0]["content"]["elements"][1]["elements"]
        self.assertEqual(func_els[0]["begin"], "<function=ping>")
        self.assertEqual(func_els[0]["content"], {"type": "any_text"})
        self.assertEqual(func_els[1]["begin"], "<function=get_weather>")
        self.assertEqual(func_els[1]["content"]["type"], "json_schema")
        self.assertEqual(func_els[1]["content"]["style"], "qwen_xml")

        # 3. tool_strict="parameter" constrains all tools even when strict=True is omitted
        spec_param = build_grammar_spec(
            None,
            [{"name": "ping", "parameters": {"type": "object"}}],
            ("auto", None),
            tool_call_id=248058,
            tool_call_end_id=248059,
            tool_strict="parameter",
            parallel_tool_calls=False,
        )
        fmt_param = json.loads(_b64url_decode(spec_param["grammar_tag"]))["format"]
        self.assertTrue(fmt_param["stop_after_first"])
        self.assertEqual(fmt_param["tags"][0]["content"]["elements"][1]["content"]["style"], "qwen_xml")

        # 4. tool_strict="off" disables auto even when strict=True is set
        self.assertIsNone(
            build_grammar_spec(
                None,
                tools_mixed,
                ("auto", None),
                tool_call_id=248058,
                tool_call_end_id=248059,
                tool_strict="off",
            )
        )

        # 5. String fallback when token IDs are not available -> triggered_tags
        spec_str = build_grammar_spec(
            None,
            tools_mixed,
            ("auto", None),
            tool_call_id=None,
            tool_call_end_id=None,
        )
        fmt_str = json.loads(_b64url_decode(spec_str["grammar_tag"]))["format"]
        self.assertEqual(fmt_str["type"], "triggered_tags")
        self.assertEqual(fmt_str["triggers"], ["<tool_call>"])
        self.assertEqual(fmt_str["excludes"], ["</tool_call>"])

        # 6. HTTP end-to-end on /v1/chat/completions and /v1/responses
        tc_xml = "</think>\n<tool_call>\n<function=get_weather>\n<parameter=city>\ntokyo\n</parameter>\n</function>\n</tool_call>"
        engine, _, base = self._start_server(tc_xml)
        chat_tools_strict = [
            {"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}},
            {"type": "function", "function": {
                "name": "get_weather",
                "strict": True,
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            }},
        ]
        code, raw = self._post(base, "/v1/chat/completions", {
            "model": "m",
            "messages": [{"role": "user", "content": "w"}],
            "tools": chat_tools_strict,
            "tool_choice": "auto",
            "parallel_tool_calls": False,
            "max_tokens": 64,
        })
        self.assertEqual(code, 200, raw)
        gram = engine.calls[-1]["sampling"].get("_strata_grammar")
        self.assertIsInstance(gram, dict)
        fmt_http = json.loads(_b64url_decode(gram["grammar_tag"]))["format"]
        self.assertEqual(fmt_http["type"], "token_triggered_tags")
        self.assertTrue(fmt_http["stop_after_first"])

        # Responses API with strict: True
        code, raw = self._post(base, "/v1/responses", {
            "model": "m",
            "input": "w",
            "tools": [
                {"type": "function", "name": "get_weather", "strict": True,
                 "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}},
            ],
            "tool_choice": "auto",
            "max_output_tokens": 64,
        })
        self.assertEqual(code, 200, raw)
        gram_resp = engine.calls[-1]["sampling"].get("_strata_grammar")
        self.assertIsInstance(gram_resp, dict)
        self.assertEqual(json.loads(_b64url_decode(gram_resp["grammar_tag"]))["format"]["type"], "token_triggered_tags")

        # Env STRATA_GRAMMAR_TOOL_STRICT=parameter without strict=True in request
        old = os.environ.get("STRATA_GRAMMAR_TOOL_STRICT")
        os.environ["STRATA_GRAMMAR_TOOL_STRICT"] = "parameter"
        try:
            code, raw = self._post(base, "/v1/chat/completions", {
                "model": "m",
                "messages": [{"role": "user", "content": "w"}],
                "tools": [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}],
                "tool_choice": "auto",
                "max_tokens": 64,
            })
            self.assertEqual(code, 200, raw)
            gram_env = engine.calls[-1]["sampling"].get("_strata_grammar")
            self.assertIsInstance(gram_env, dict)
            fmt_env = json.loads(_b64url_decode(gram_env["grammar_tag"]))["format"]
            self.assertEqual(fmt_env["type"], "token_triggered_tags")
            self.assertEqual(fmt_env["tags"][0]["content"]["elements"][1]["content"]["style"], "qwen_xml")
        finally:
            if old is None:
                os.environ.pop("STRATA_GRAMMAR_TOOL_STRICT", None)
            else:
                os.environ["STRATA_GRAMMAR_TOOL_STRICT"] = old


class GrammarDialectV2Test(unittest.TestCase):
    TOOLS = [
        {
            "name": "get_weather",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                },
                "required": ["city"],
                "additionalProperties": False,
            },
        },
        {
            "name": "ping",
            "parameters": {"type": "object"},
        },
    ]

    def test_dialect_for_service_templates_and_fallback(self):
        class _Tmpl:
            def __init__(self, source):
                self.source = source

        class _Svc:
            def __init__(self, source=None, parser_cls=None, family=None, think_end="</think>"):
                self.template = _Tmpl(source) if source is not None else None
                self.parser_cls = parser_cls
                self.family = family
                self.think_end = think_end

        # Real Jinja templates -> toolformat auto detection
        self.assertIsInstance(
            dialect_for_service(_Svc("<tool_call><function=foo><parameter=x>1</parameter></function></tool_call>")),
            QwenXmlDialect,
        )
        self.assertIsInstance(
            dialect_for_service(_Svc('{% if tools %}<tool_call>{"name": t.name}</tool_call>{% endif %}')),
            JsonToolDialect,
        )
        ling_d = dialect_for_service(_Svc("<tool_call>{function-name}\n<arg_key>{arg-key-1}</arg_key>"))
        self.assertIsInstance(ling_d, XmlKvDialect)
        self.assertEqual(ling_d.name, "ling32")

        hy4_src = "{%- set HYTK = ':abc123' %}<tool_calls{{ HYTK }}><tool_call{{ HYTK }}>NAME<arg_key{{ HYTK }}>K</arg_key{{ HYTK }}>"
        hy4_d = dialect_for_service(_Svc(hy4_src, family="hy4-flash", think_end="</think:abc123>"))
        self.assertIsInstance(hy4_d, XmlKvDialect)
        self.assertEqual(hy4_d.name, "hy4")
        self.assertEqual(hy4_d.call_open, "<tool_call:abc123>")
        self.assertEqual(hy4_d.key_open, "<arg_key:abc123>")
        self.assertEqual(hy4_d.default_think_end, "</think:abc123>")

        ink_d = dialect_for_service(_Svc("<|content_invoke_tool_json|>"))
        self.assertIsInstance(ink_d, PlainJsonDialect)
        self.assertFalse(ink_d.supports_tools)

        # Fallback when template.source is absent (mock service)
        self.assertIsInstance(dialect_for_service(_Svc(None, JsonOutputParser)), JsonToolDialect)
        self.assertIsInstance(dialect_for_service(_Svc(None, Ling32OutputParser)), XmlKvDialect)
        self.assertIsInstance(dialect_for_service(_Svc(None, Hy4OutputParser)), XmlKvDialect)
        self.assertIsInstance(dialect_for_service(_Svc(None, InklingOutputParser)), PlainJsonDialect)
        self.assertIsInstance(dialect_for_service(_Svc(None, OutputParser)), QwenXmlDialect)

    def test_json_tool_dialect_specs(self):
        tok = GrammarTokenizer()
        rf = {"type": "json_schema", "json_schema": {"name": "ans", "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}}}}

        # required
        spec_req = build_grammar_spec(rf, self.TOOLS, ("required", None), dialect="json", tok=tok)
        tag_req = json.loads(_b64url_decode(spec_req["grammar_tag"]))
        self.assertEqual(tag_req["format"]["type"], "plus")
        s_req = json.dumps(tag_req)
        self.assertIn('"const": "get_weather"', s_req)
        self.assertIn('"const": "ping"', s_req)

        # named + non-parallel
        spec_named = build_grammar_spec(
            None, self.TOOLS, ("named", "get_weather"), dialect="json", tok=tok, parallel_tool_calls=False
        )
        tag_named = json.loads(_b64url_decode(spec_named["grammar_tag"]))
        self.assertEqual(tag_named["format"]["type"], "sequence")
        self.assertIn('"const": "get_weather"', json.dumps(tag_named))
        self.assertNotIn('"const": "ping"', json.dumps(tag_named))

        # auto with strict=True -> token_triggered_tags
        spec_auto = build_grammar_spec(None, self.TOOLS, ("auto", None), dialect="json", tok=tok, parallel_tool_calls=False)
        fmt_auto = json.loads(_b64url_decode(spec_auto["grammar_tag"]))["format"]
        self.assertEqual(fmt_auto["type"], "token_triggered_tags")
        self.assertTrue(fmt_auto["stop_after_first"])

        # auto + response_format -> union of tools_call OR json_branch
        spec_union = build_grammar_spec(rf, self.TOOLS, ("auto", None), dialect="json", tok=tok)
        fmt_union = json.loads(_b64url_decode(spec_union["grammar_tag"]))["format"]
        self.assertEqual(fmt_union["type"], "or")
        self.assertEqual(len(fmt_union["elements"]), 2)

    def test_xml_kv_dialect_ling32_and_hy4(self):
        spec_ling = build_grammar_spec(None, self.TOOLS, ("auto", None), dialect="ling32")
        fmt_ling = json.loads(_b64url_decode(spec_ling["grammar_tag"]))["format"]
        self.assertEqual(fmt_ling["type"], "triggered_tags")
        self.assertEqual(fmt_ling["triggers"], ["<tool_call>"])
        self.assertEqual(fmt_ling["excludes"], ["</tool_call>"])
        s_ling = json.dumps(fmt_ling)
        self.assertIn("<arg_key>city</arg_key>", s_ling)
        self.assertIn("<arg_value>", s_ling)

        hy4_d = dialect_for_name("hy4", hy4_suffix=":deadbeef")
        spec_hy4 = build_grammar_spec(None, self.TOOLS, ("required", None), dialect=hy4_d)
        s_hy4 = _b64url_decode(spec_hy4["grammar_tag"])
        self.assertIn("<tool_call:deadbeef>", s_hy4)
        self.assertIn("<arg_key:deadbeef>city</arg_key:deadbeef>", s_hy4)
        self.assertIn("<arg_value:deadbeef>", s_hy4)

        # Leading whitespace before tool name and free-form object (no "properties")
        free_tool = [{"name": "freeform", "parameters": {"type": "object"}}]
        spec_free = build_grammar_spec(None, free_tool, ("named", "freeform"), dialect="ling32", parallel_tool_calls=False)
        free_fmt = json.loads(_b64url_decode(spec_free["grammar_tag"]))["format"]
        tag_els = free_fmt["elements"][1]["content"]["elements"]
        self.assertEqual(tag_els[0]["pattern"], "[ \\t\\n\\r]{0,4}")
        self.assertEqual(tag_els[1], {"type": "const_string", "value": "freeform"})
        self.assertIn({"type": "any_text"}, tag_els)

        # Hy4OutputParser fallback without hardcoded :opensource when think_end is plain </think>
        class _Hy4Svc:
            parser_cls = Hy4OutputParser
            think_end = "</think>"
            template = None
        self.assertEqual(dialect_for_service(_Hy4Svc()).call_open, "<tool_call>")

    def test_plain_json_fallback_and_capability_driven_enable(self):
        rf = {"type": "json_schema", "json_schema": {"name": "arr", "schema": {"type": "array", "items": {"type": "integer"}}}}
        # Pure json_schema works on unknown/unsupported tool dialect
        spec = build_grammar_spec(rf, None, ("auto", None), dialect="other", think_end_id=248069)
        self.assertIn("grammar_schema", spec)
        self.assertEqual(spec["grammar_after"], 248069)

        # Pure tools without response_format gracefully disables grammar on unsupported dialect
        self.assertIsNone(build_grammar_spec(None, self.TOOLS, ("auto", None), dialect="other"))

        # tools + response_format raises clear ValueError on unsupported dialect
        with self.assertRaises(ValueError):
            build_grammar_spec(rf, self.TOOLS, ("auto", None), dialect="other")

        # _grammar_enabled trusts engine.can_grammar without blacklisting engine types
        class _Svc:
            pass
        class _Eng:
            can_grammar = True
            hy4_engine = True
            q4s_engine = True
            inkling_engine = True
            ling32_engine = True
            split_engine = True
        svc = _Svc()
        svc.engine = _Eng()
        self.assertTrue(_grammar_enabled(svc))
        svc.engine.can_grammar = False
        self.assertFalse(_grammar_enabled(svc))

    def test_output_parser_closing_quote_before_think_end(self):
        p = OutputParser(thinking=True)
        evs = p.feed('I will pick "m doing well, thanks. "</think>{"completion":"m doing well, thanks. "}')
        evs += p.finish("stop")
        reasoning = "".join(e.text for e in evs if e.kind == "reasoning")
        content = "".join(e.text for e in evs if e.kind == "content")
        self.assertIn("m doing well, thanks.", reasoning)
        self.assertEqual(content, '{"completion":"m doing well, thanks. "}')

        p2 = OutputParser(thinking=True)
        evs2 = p2.feed('I said "ok"</think>"hello"')
        evs2 += p2.finish("stop")
        self.assertEqual("".join(e.text for e in evs2 if e.kind == "content"), '"hello"')

        # Multi-line double-quoted string closing right before </think>"..." (single-chunk and streaming chunked)
        p3 = OutputParser(thinking=True)
        evs3 = p3.feed('I said "line 1\nline 2"</think>"hello"')
        evs3 += p3.finish("stop")
        self.assertEqual("".join(e.text for e in evs3 if e.kind == "content"), '"hello"')

        p4 = OutputParser(thinking=True)
        evs4 = []
        for ch in ('I said "line 1', '\n', 'line 2"', '</think>', '"hello"'):
            evs4 += p4.feed(ch)
        evs4 += p4.finish("stop")
        self.assertEqual("".join(e.text for e in evs4 if e.kind == "content"), '"hello"')

    def test_nemochonk_dialect_and_plain_json_tools_fallback(self):
        from serve.grammar_dialect import NemoChonkDialect
        from serve.server import _prepare_format_for_request

        d = dialect_for_name("nemochonk")
        self.assertIsInstance(d, NemoChonkDialect)
        self.assertTrue(d.supports_tools)
        spec = build_grammar_spec(None, self.TOOLS, ("auto", None), dialect=d)
        fmt = json.loads(_b64url_decode(spec["grammar_tag"]))["format"]
        self.assertEqual(fmt["type"], "triggered_tags")
        self.assertEqual(fmt["triggers"], ["[TOOL_CALLS]"])
        self.assertIn("get_weather", json.dumps(fmt))
        self.assertIn("[ARGS]", json.dumps(fmt))

        # PlainJsonDialect (e.g. Inkling) + tools + response_format degrades cleanly to prompt mode
        class _InkEng:
            can_grammar = True
        class _InkSvc:
            engine = _InkEng()
            parser_cls = InklingOutputParser
            template = None
            think_end = "</think>"
        rf = {"type": "json_schema", "json_schema": {"name": "s", "schema": {"type": "object", "properties": {"a": {"type": "string"}}}}}
        msgs, validator, use_grammar, force = _prepare_format_for_request(
            _InkSvc(), {}, rf, [{"role": "user", "content": "hi"}], self.TOOLS, None
        )
        self.assertFalse(use_grammar)
        self.assertIsNotNone(validator)
        self.assertIn("OUTPUT FORMAT REQUIREMENT", msgs[0]["content"])
        self.assertIsNone(force)

    def test_grammar_keys_rejects_wire_injection_and_http_strips_internal_key(self):
        # _grammar_keys drops newline/whitespace injection, invalid modes, non-url-safe base64, and bool ints
        bad = {
            "_strata_grammar": {
                "grammar_mode": "json_object\nQUIT",
                "grammar_schema": "abc+def/ghi",
                "grammar_tag": "eyJhIjoxfQ===",
                "grammar_after": True,
                "grammar_from": -1,
            }
        }
        self.assertEqual(StrataEngine._grammar_keys(bad), "")
        self.assertEqual(StrataEngine.sampling_keys(bad), "")
        self.assertEqual(StrataEngine.sampling_keys(bad, nemochonk=True), "")

        # Valid base64url + int pass cleanly
        good = {
            "_strata_grammar": {
                "grammar_mode": "json_object",
                "grammar_after": 248069,
                "grammar_from": 0,
            }
        }
        self.assertEqual(
            StrataEngine._grammar_keys(good),
            " grammar_mode=json_object grammar_after=248069 grammar_from=0",
        )


if __name__ == "__main__":
    unittest.main()
