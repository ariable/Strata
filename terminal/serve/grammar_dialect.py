"""Protocol-family grammar dialect abstractions for XGrammar constrained decoding.

Maps Strata's chat-template tool formats (`serve/toolformat.py`) and dynamic marker
configs (`serve/hytk.py`) to XGrammar `StructuralTag` specifications without hardcoding
per-model rules inside `structured.py` or `server.py`.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from serve import hytk, toolformat

DEFAULT_THINK_END = "</think>"
WS_NODE = {"type": "regex", "pattern": "[ \\t\\n\\r]{0,4}"}


def single_tok_id(tok, text: str) -> int | None:
    """Return the single token ID for `text`, or None if `tok` is absent or splits it."""
    if tok is None or not text:
        return None
    try:
        ids = tok.encode(text, parse_special=True)
    except Exception:  # noqa: BLE001
        return None
    if len(ids) == 1 and isinstance(ids[0], int) and ids[0] >= 0:
        return ids[0]
    return None


def _tag_boundary(tok, text: str, explicit_id: int | None = None):
    tid = explicit_id if (isinstance(explicit_id, int) and explicit_id >= 0) else single_tok_id(tok, text)
    if isinstance(tid, int) and tid >= 0:
        return {"type": "token", "token": tid}, tid
    return text, None


def _json_schema_node(schema: dict, *, style: str = "json") -> dict:
    return {"type": "json_schema", "style": style, "json_schema": schema}


def _normalize_object_schema(params) -> dict:
    if not isinstance(params, dict) or not params:
        return {"type": "object"}
    if "type" not in params and not any(k in params for k in ("anyOf", "oneOf", "allOf", "$ref", "enum", "const")):
        return {**params, "type": "object"}
    return params


class GrammarDialect(ABC):
    """Abstract base for a model protocol family's constrained-decoding grammar."""

    name: str = "unknown"
    supports_tools: bool = False
    default_think_end: str = DEFAULT_THINK_END
    call_open: str = "<tool_call>"
    call_close: str = "</tool_call>"

    def reasoning_after_token(self, tok, *, thinking: bool = True, think_end: str | None = None) -> int | None:
        if not thinking:
            return None
        return single_tok_id(tok, think_end or self.default_think_end)

    @abstractmethod
    def build_tool_tag(
        self,
        tool: dict,
        tok=None,
        *,
        strict_params: bool = True,
        tool_call_id: int | None = None,
        tool_call_end_id: int | None = None,
    ) -> dict:
        """Build a single XGrammar `tag` node matching one tool call."""

    def _triggered_inner(self, tools: list[dict], *, strict_all: bool) -> dict:
        raise ValueError(f"structured grammar with tools is not supported for tool dialect {self.name!r}")

    def build_triggered_tools(
        self,
        tools: list[dict],
        tok=None,
        *,
        strict_all: bool,
        parallel_tool_calls: bool = True,
        tool_call_id: int | None = None,
        tool_call_end_id: int | None = None,
    ) -> dict:
        """Build an XGrammar `triggered_tags` / `token_triggered_tags` node for `tool_choice='auto'`."""
        if not self.supports_tools:
            raise ValueError(f"structured grammar with tools is not supported for tool dialect {self.name!r}")
        inner = self._triggered_inner(tools, strict_all=strict_all)
        begin, bid = _tag_boundary(tok, self.call_open, tool_call_id)
        end, eid = _tag_boundary(tok, self.call_close, tool_call_end_id)
        tag = {"type": "tag", "begin": begin, "content": inner, "end": end}
        if bid is not None and eid is not None:
            return {
                "type": "token_triggered_tags",
                "trigger_tokens": [bid],
                "tags": [tag],
                "exclude_tokens": [eid],
                "at_least_one": False,
                "stop_after_first": not parallel_tool_calls,
            }
        return {
            "type": "triggered_tags",
            "triggers": [self.call_open],
            "tags": [tag],
            "excludes": [self.call_close],
            "at_least_one": False,
            "stop_after_first": not parallel_tool_calls,
        }


class PlainJsonDialect(GrammarDialect):
    """Fallback dialect for models without tools or without a StructuralTag tool grammar.

    Pure `response_format` (`json_object` / `json_schema`) remains fully supported.
    """

    def __init__(self, name: str = "none", *, default_think_end: str = DEFAULT_THINK_END):
        self.name = name
        self.supports_tools = False
        self.default_think_end = default_think_end

    def build_tool_tag(
        self,
        tool: dict,
        tok=None,
        *,
        strict_params: bool = True,
        tool_call_id: int | None = None,
        tool_call_end_id: int | None = None,
    ) -> dict:
        raise ValueError(f"structured grammar with tools is not supported for tool dialect {self.name!r}")


class QwenXmlDialect(GrammarDialect):
    """Qwen3.6 / Qwen3.8 / Qwen4 XML tool dialect (`<tool_call><function=NAME><parameter=K>...`)."""

    name = "xml"
    supports_tools = True
    call_open = "<tool_call>"
    call_close = "</tool_call>"

    @staticmethod
    def _function_tag(tool: dict, *, strict_params: bool) -> dict:
        name = tool.get("name") or ""
        if strict_params:
            params = _normalize_object_schema(tool.get("parameters"))
            content: dict = _json_schema_node(params, style="qwen_xml")
        else:
            content = {"type": "any_text"}
        return {
            "type": "tag",
            "begin": f"<function={name}>",
            "content": content,
            "end": "</function>",
        }

    def build_tool_tag(
        self,
        tool: dict,
        tok=None,
        *,
        strict_params: bool = True,
        tool_call_id: int | None = None,
        tool_call_end_id: int | None = None,
    ) -> dict:
        begin, _ = _tag_boundary(tok, self.call_open, tool_call_id)
        end, _ = _tag_boundary(tok, self.call_close, tool_call_end_id)
        inner = {
            "type": "sequence",
            "elements": [
                WS_NODE,
                self._function_tag(tool, strict_params=strict_params),
                WS_NODE,
            ],
        }
        return {"type": "tag", "begin": begin, "content": inner, "end": end}

    def _triggered_inner(self, tools: list[dict], *, strict_all: bool) -> dict:
        func_tags = [
            self._function_tag(t, strict_params=(strict_all or t.get("strict") is True))
            for t in tools
        ]
        func_choice = func_tags[0] if len(func_tags) == 1 else {"type": "or", "elements": func_tags}
        return {"type": "sequence", "elements": [WS_NODE, func_choice, WS_NODE]}


class JsonToolDialect(GrammarDialect):
    """Hermes / Qwen3 / Llama-style `<tool_call>{"name": ..., "arguments": {...}}</tool_call>` dialect."""

    name = "json"
    supports_tools = True

    def __init__(self, call_open: str = "<tool_call>", call_close: str = "</tool_call>"):
        self.call_open = call_open
        self.call_close = call_close

    @staticmethod
    def _call_json_schema_node(tool: dict, *, strict_params: bool) -> dict:
        name = tool.get("name") or ""
        params = _normalize_object_schema(tool.get("parameters")) if strict_params else {"type": "object"}
        schema = {
            "type": "object",
            "properties": {
                "name": {"const": name},
                "arguments": params,
            },
            "required": ["name", "arguments"],
            "additionalProperties": False,
        }
        return _json_schema_node(schema, style="json")

    def build_tool_tag(
        self,
        tool: dict,
        tok=None,
        *,
        strict_params: bool = True,
        tool_call_id: int | None = None,
        tool_call_end_id: int | None = None,
    ) -> dict:
        begin, _ = _tag_boundary(tok, self.call_open, tool_call_id)
        end, _ = _tag_boundary(tok, self.call_close, tool_call_end_id)
        inner = {
            "type": "sequence",
            "elements": [
                WS_NODE,
                self._call_json_schema_node(tool, strict_params=strict_params),
                WS_NODE,
            ],
        }
        return {"type": "tag", "begin": begin, "content": inner, "end": end}

    def _triggered_inner(self, tools: list[dict], *, strict_all: bool) -> dict:
        call_nodes = [
            self._call_json_schema_node(t, strict_params=(strict_all or t.get("strict") is True))
            for t in tools
        ]
        choice = call_nodes[0] if len(call_nodes) == 1 else {"type": "or", "elements": call_nodes}
        return {"type": "sequence", "elements": [WS_NODE, choice, WS_NODE]}


class NemoChonkDialect(GrammarDialect):
    """Mistral Tekken v15 (NemoChonk) tool dialect: `[TOOL_CALLS]NAME[ARGS]{json}`."""

    name = "nemochonk"
    supports_tools = True
    default_think_end = "[/THINK]"
    call_open = "[TOOL_CALLS]"
    call_close = ""

    @staticmethod
    def _call_content(tool: dict, tok=None, *, strict_params: bool) -> dict:
        name = tool.get("name") or ""
        params = _normalize_object_schema(tool.get("parameters")) if strict_params else {"type": "object"}
        args_boundary, _ = _tag_boundary(tok, "[ARGS]")
        args_node = (
            {"type": "const_string", "value": "[ARGS]"}
            if isinstance(args_boundary, str)
            else args_boundary
        )
        return {
            "type": "sequence",
            "elements": [
                {"type": "const_string", "value": name},
                args_node,
                _json_schema_node(params, style="json"),
            ],
        }

    def build_tool_tag(
        self,
        tool: dict,
        tok=None,
        *,
        strict_params: bool = True,
        tool_call_id: int | None = None,
        tool_call_end_id: int | None = None,
    ) -> dict:
        del tool_call_end_id
        begin, _ = _tag_boundary(tok, self.call_open, tool_call_id)
        return {
            "type": "tag",
            "begin": begin,
            "content": self._call_content(tool, tok, strict_params=strict_params),
            "end": "",
        }

    def build_triggered_tools(
        self,
        tools: list[dict],
        tok=None,
        *,
        strict_all: bool,
        parallel_tool_calls: bool = True,
        tool_call_id: int | None = None,
        tool_call_end_id: int | None = None,
    ) -> dict:
        del tool_call_end_id
        begin, bid = _tag_boundary(tok, self.call_open, tool_call_id)
        tags = [
            {
                "type": "tag",
                "begin": begin,
                "content": self._call_content(t, tok, strict_params=(strict_all or t.get("strict") is True)),
                "end": "",
            }
            for t in tools
        ]
        if bid is not None:
            return {
                "type": "token_triggered_tags",
                "trigger_tokens": [bid],
                "tags": tags,
                "exclude_tokens": [],
                "at_least_one": False,
                "stop_after_first": not parallel_tool_calls,
            }
        return {
            "type": "triggered_tags",
            "triggers": [self.call_open],
            "tags": tags,
            "excludes": [],
            "at_least_one": False,
            "stop_after_first": not parallel_tool_calls,
        }


class XmlKvDialect(GrammarDialect):
    """Parameterized `<call_open>NAME<key_open>K<key_close><val_open>V<val_close><call_close>` dialect.

    Covers Ling-3.2-Air / GLM (`<tool_call>`, `<arg_key>`, `<arg_value>`) and Hy4-Flash
    (`<tool_call:SUFFIX>`, `<arg_key:SUFFIX>`, `<arg_value:SUFFIX>`).
    """

    supports_tools = True

    def __init__(
        self,
        name: str,
        *,
        call_open: str,
        call_close: str,
        key_open: str,
        key_close: str,
        val_open: str,
        val_close: str,
        default_think_end: str = DEFAULT_THINK_END,
    ):
        self.name = name
        self.call_open = call_open
        self.call_close = call_close
        self.key_open = key_open
        self.key_close = key_close
        self.val_open = val_open
        self.val_close = val_close
        self.default_think_end = default_think_end

    @classmethod
    def ling32(cls) -> "XmlKvDialect":
        return cls(
            "ling32",
            call_open="<tool_call>",
            call_close="</tool_call>",
            key_open="<arg_key>",
            key_close="</arg_key>",
            val_open="<arg_value>",
            val_close="</arg_value>",
            default_think_end=DEFAULT_THINK_END,
        )

    @classmethod
    def hy4(cls, suffix: str = ":opensource") -> "XmlKvDialect":
        m = hytk.Markers(suffix)
        return cls(
            "hy4",
            call_open=m.call_open,
            call_close=m.call_close,
            key_open=m.key_open,
            key_close=m.key_close,
            val_open=m.val_open,
            val_close=m.val_close,
            default_think_end=m.think_close,
        )

    @staticmethod
    def _val_content_node(prop_schema) -> dict:
        if not isinstance(prop_schema, dict):
            return {"type": "any_text"}
        ptype = prop_schema.get("type")
        if ptype == "string":
            enum_vals = prop_schema.get("enum")
            if isinstance(enum_vals, list) and enum_vals:
                elems = [{"type": "const_string", "value": str(v)} for v in enum_vals]
                return elems[0] if len(elems) == 1 else {"type": "or", "elements": elems}
            return {"type": "any_text"}
        return _json_schema_node(prop_schema, style="json")

    def _tool_inner(self, tool: dict, *, strict_params: bool) -> dict:
        name = tool.get("name") or ""
        elements: list[dict] = [WS_NODE, {"type": "const_string", "value": name}]
        params = tool.get("parameters")
        if strict_params:
            props = params.get("properties") if isinstance(params, dict) else None
            req_set = set(params.get("required") or []) if isinstance(params, dict) else set()
            if isinstance(props, dict) and props:
                for pname, pschema in props.items():
                    prop_seq = {
                        "type": "sequence",
                        "elements": [
                            WS_NODE,
                            {"type": "const_string", "value": f"{self.key_open}{pname}{self.key_close}"},
                            WS_NODE,
                            {
                                "type": "tag",
                                "begin": self.val_open,
                                "content": self._val_content_node(pschema),
                                "end": self.val_close,
                            },
                        ],
                    }
                    if pname in req_set:
                        elements.append(prop_seq)
                    else:
                        elements.append({"type": "or", "elements": [prop_seq, {"type": "const_string", "value": ""}]})
            elif not isinstance(params, dict) or (props is None and params.get("additionalProperties") is not False):
                elements.append({"type": "any_text"})
        else:
            elements.append({"type": "any_text"})
        elements.append(WS_NODE)
        return elements[0] if len(elements) == 1 else {"type": "sequence", "elements": elements}

    def build_tool_tag(
        self,
        tool: dict,
        tok=None,
        *,
        strict_params: bool = True,
        tool_call_id: int | None = None,
        tool_call_end_id: int | None = None,
    ) -> dict:
        begin, _ = _tag_boundary(tok, self.call_open, tool_call_id)
        end, _ = _tag_boundary(tok, self.call_close, tool_call_end_id)
        return {
            "type": "tag",
            "begin": begin,
            "content": self._tool_inner(tool, strict_params=strict_params),
            "end": end,
        }

    def _triggered_inner(self, tools: list[dict], *, strict_all: bool) -> dict:
        tool_contents = [
            self._tool_inner(t, strict_params=(strict_all or t.get("strict") is True))
            for t in tools
        ]
        return tool_contents[0] if len(tool_contents) == 1 else {"type": "or", "elements": tool_contents}


def dialect_for_name(name: str, *, hy4_suffix: str | None = None) -> GrammarDialect:
    """Resolve a `GrammarDialect` from a canonical dialect name (`xml`, `json`, `ling32`, `hy4`, `nemochonk`, ...)."""
    norm = (name or "xml").strip().lower()
    if norm == "xml":
        return QwenXmlDialect()
    if norm == "json":
        return JsonToolDialect()
    if norm == "ling32":
        return XmlKvDialect.ling32()
    if norm == "hy4":
        return XmlKvDialect.hy4(hy4_suffix if hy4_suffix is not None else ":opensource")
    if norm == "nemochonk":
        return NemoChonkDialect()
    return PlainJsonDialect(norm or "none")


def _hy4_suffix_from_service(svc, src: str) -> str:
    suf = hytk.suffix_from_template(src) if src else None
    if suf is not None:
        return suf
    te = getattr(svc, "think_end", None) or ""
    if te.startswith("</think") and te.endswith(">"):
        return te[len("</think"):-1]
    return ""


def _resolve_dialect_for_service(svc) -> GrammarDialect:
    pcls = getattr(svc, "parser_cls", None)
    pname = getattr(pcls, "__name__", "")
    tmpl = getattr(svc, "template", None) or getattr(svc, "ct", None)
    src = getattr(tmpl, "source", None) if tmpl is not None else None

    if getattr(svc, "family", None) == "hy4-flash" or pname == "HyOutputParser":
        return XmlKvDialect.hy4(_hy4_suffix_from_service(svc, src or ""))
    if getattr(svc, "nemochonk", False) or pname == "NemochonkOutputParser":
        return NemoChonkDialect()

    if isinstance(src, str) and src:
        fmt = toolformat.tool_format(src)
        if fmt == "hy4":
            return XmlKvDialect.hy4(_hy4_suffix_from_service(svc, src))
        return dialect_for_name(fmt)

    if pname == "Hy4OutputParser":
        return XmlKvDialect.hy4(_hy4_suffix_from_service(svc, src or ""))
    if pname == "Ling32OutputParser":
        return XmlKvDialect.ling32()
    if pname == "InklingOutputParser":
        return PlainJsonDialect("inkling2")
    if pname == "JsonOutputParser":
        return JsonToolDialect()
    return QwenXmlDialect()


def dialect_for_service(svc) -> GrammarDialect:
    """Resolve the active `GrammarDialect` from a Strata `Service` (template first, parser_cls fallback)."""
    tmpl = getattr(svc, "template", None) or getattr(svc, "ct", None)
    cache_key = (
        id(tmpl),
        getattr(tmpl, "source", None) if tmpl is not None else None,
        getattr(svc, "parser_cls", None),
        getattr(svc, "family", None),
        getattr(svc, "nemochonk", False),
        getattr(svc, "think_end", None),
    )
    cached = getattr(svc, "_grammar_dialect_cache", None)
    if isinstance(cached, tuple) and len(cached) == 2 and cached[0] == cache_key:
        return cached[1]
    dialect = _resolve_dialect_for_service(svc)
    try:
        svc._grammar_dialect_cache = (cache_key, dialect)
    except AttributeError:
        pass
    return dialect
