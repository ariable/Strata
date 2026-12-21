"""JSON response formats at the HTTP boundary: prompt once, validate before delivery.

The native engine has no grammar decoder. Failed generations are errors, never
silently retried or returned as successful structured output.

`jsonschema` is optional (no new hard dependency of the server): json_object needs only the standard library, and
json_schema is checked against its schema when the package is installed - without it, only that the answer is one
JSON object, and the server says so once.
"""
import base64
import json
import os
import threading

from serve.grammar_dialect import (
    GrammarDialect,
    WS_NODE,
    dialect_for_name,
)


class StructuredOutputError(RuntimeError):
    pass


class _ObjectOnly:
    """The validator for json_object, and for json_schema without jsonschema: one JSON object."""

    def iter_errors(self, value):
        if not isinstance(value, dict):
            yield _ObjectError()


class _ObjectError:
    absolute_path = ()
    message = "the answer is not a JSON object"


class _Repairing:
    """A validator that also tells validated_json to retry once, after a strict parse failed, with the backslashes that
    are not valid JSON escapes doubled (response_format "repair_latex_escapes": true, #2893)."""
    repair_escapes = True

    def __init__(self, inner):
        self.inner = inner

    def iter_errors(self, value):
        return self.inner.iter_errors(value)


_HEX = "0123456789abcdefABCDEF"


def repair_latex_escapes(text: str) -> str:
    r"""Double every backslash that does not start a valid JSON escape, so \alpha and \gamma read as text.
    The valid escapes (\b \f \n \r \t \/ \" and a well-formed \uXXXX) stay as they are: a model cannot be told
    from LaTeX there, so a \beta next to a \alpha comes back with a backspace. Pairs of backslashes are skipped."""
    out = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch != "\\":
            out.append(ch)
            i += 1
            continue
        nxt = text[i + 1] if i + 1 < n else ""
        if nxt in ("\\", '"', "/", "b", "f", "n", "r", "t"):
            out.append(ch + nxt)
            i += 2
        elif nxt == "u" and len(text) >= i + 6 and all(c in _HEX for c in text[i + 2:i + 6]):
            out.append(text[i:i + 6])
            i += 6
        else:
            out.append("\\\\")
            i += 1
    return "".join(out)


_jsonschema = None                     # (validators, SchemaError, Registry, NoSuchResource), False when not installed
_jsonschema_lock = threading.Lock()


def jsonschema_modules():
    """jsonschema, imported on first use; None when it is not installed (said once, in the server window)."""
    global _jsonschema
    with _jsonschema_lock:
        if _jsonschema is None:
            try:
                from jsonschema import validators
                from jsonschema.exceptions import SchemaError
                from referencing import Registry
                from referencing.exceptions import NoSuchResource
                _jsonschema = (validators, SchemaError, Registry, NoSuchResource)
            except ImportError:
                _jsonschema = False
                print('[strata] response_format json_schema: the Python package jsonschema is not installed, so '
                      'answers are only checked to be one JSON object (python -m pip install "jsonschema>=4.23,<5")',
                      flush=True)
        return _jsonschema or None


def _only_objects(node, root, refs=()):
    """True when every value `node` accepts is a JSON object, so "return one JSON object" stays true.

    `type: object`, an anyOf/oneOf whose branches all qualify (e.g. a root union of object shapes, which llama.cpp's
    grammar path accepts and apps send), an allOf with a qualifying member, or a local `$ref` to one of these.
    Anything that can also be an array, string, number, boolean or null (including `type: ["object", "null"]`) is
    not, and a `$ref` cycle never qualifies.
    """
    if not isinstance(node, dict):
        return False
    if node.get("type") == "object":
        return True
    ref = node.get("$ref")
    if isinstance(ref, str) and ref.startswith("#") and ref not in refs:
        target = root
        for part in ref[1:].split("/")[1:]:
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, dict) or part not in target:
                return False
            target = target[part]
        return _only_objects(target, root, refs + (ref,))
    for key in ("anyOf", "oneOf"):
        branches = node.get(key)
        if isinstance(branches, list) and branches and all(_only_objects(b, root, refs) for b in branches):
            return True
    branches = node.get("allOf")
    return isinstance(branches, list) and any(_only_objects(b, root, refs) for b in branches)


def format_schema(response_format):
    """The schema a model that takes its response schema natively (NemoChonk's `[MODEL_SETTINGS]` `json_schema`) is given, as mistral_common's Tekken v15 builds it: the request's
    own `json_schema.schema` UNCHANGED (name, description and strict are not part of it), or for `json_object` {"anyOf": [{"type": "object"}, {"type": "array"}]}.  None for no format or
    text.  Call it after prepare_format has accepted the format."""
    if not isinstance(response_format, dict):
        return None
    kind = response_format.get("type")
    if kind == "json_object":
        return {"anyOf": [{"type": "object"}, {"type": "array"}]}
    if kind == "json_schema":
        spec = response_format.get("json_schema")
        schema = spec.get("schema") if isinstance(spec, dict) else None
        return schema if isinstance(schema, dict) else None
    return None


def prepare_format(response_format, messages, with_tools=False, *, allow_any_root=False, inject_prompt: bool = True):
    """The messages (with the format's directive written into the system turn) and the validator of the reply.  `inject_prompt=False` (native schema or engine grammar): the format is checked and the validator built, the messages come back as they are."""
    if response_format is None:
        return messages, None
    if not isinstance(response_format, dict):
        raise ValueError("response_format must be an object")
    kind = response_format.get("type")
    if kind == "text":
        return messages, None
    if kind == "json_object":
        schema = {"type": "object"}
        modules = None                 # the standard library is enough for "one JSON object"
    elif kind == "json_schema":
        spec = response_format.get("json_schema")
        if not isinstance(spec, dict) or not isinstance(spec.get("schema"), dict):
            raise ValueError("response_format.json_schema needs a schema object")
        if not isinstance(spec.get("name"), str) or not spec["name"]:
            raise ValueError("response_format.json_schema needs a name")
        if "strict" in spec and not isinstance(spec["strict"], bool):
            raise ValueError("response_format.json_schema.strict must be boolean")
        schema = spec["schema"]
        if not allow_any_root and not _only_objects(schema, schema):
            raise ValueError("response_format schema must accept only JSON objects at its root "
                             "(type object, or anyOf/oneOf of object schemas)")
        modules = jsonschema_modules()
    else:
        raise ValueError("response_format.type must be text, json_object or json_schema")

    def check_refs(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key in ("$ref", "$dynamicRef") and isinstance(value, str) and not value.startswith("#"):
                    raise ValueError("response_format supports only local schema references (#...)")
                check_refs(value)
        elif isinstance(node, list):
            for value in node:
                check_refs(value)
    check_refs(schema)
    if modules is None:
        validator = _ObjectOnly()
    else:
        validators, SchemaError, Registry, NoSuchResource = modules

        def no_remote(uri):
            raise NoSuchResource(ref=uri)

        try:
            cls = validators.validator_for(schema)
            cls.check_schema(schema)
            validator = cls(schema, registry=Registry(retrieve=no_remote))
        except SchemaError as exc:
            raise ValueError(f"invalid response_format schema: {exc.message}") from exc
    if response_format.get("repair_latex_escapes") is True:
        validator = _Repairing(validator)
    if not inject_prompt:
        return messages, validator
    directive = ("OUTPUT FORMAT REQUIREMENT: Return exactly one JSON object matching the JSON Schema below. "
                 "No Markdown, headings, code fences, commentary, or text outside the JSON. "
                 "Use every required field, correct types, and only allowed fields. "
                 "Put all requested writing inside the appropriate JSON string fields.\nJSON Schema:\n" +
                 json.dumps(schema, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    if with_tools:
        # /v1/responses (#782): the schema is for the final answer; a turn that calls a tool is not an answer
        directive += ("\nThis applies only to your final answer. To use a tool, call it as usual; the JSON object is "
                      "what you write once you are done with the tools.")
    messages = [dict(message) for message in messages]
    if messages and messages[0].get("role") == "system":
        content = messages[0].get("content") or ""
        if isinstance(content, list):
            messages[0]["content"] = content + [{"type": "text", "text": directive}]
        else:
            messages[0]["content"] = content + "\n\n" + directive
    else:
        messages.insert(0, {"role": "system", "content": directive})
    return messages, validator


MAX_GRAMMAR_PAYLOAD_BYTES = 1024 * 1024


def _b64url(text: str) -> str:
    raw = text.encode("utf-8")
    if len(raw) > MAX_GRAMMAR_PAYLOAD_BYTES:
        raise ValueError(f"grammar payload exceeds {MAX_GRAMMAR_PAYLOAD_BYTES} bytes")
    return base64.urlsafe_b64encode(raw).decode("ascii")


def tool_strict_level(env_val: str | None = None) -> str:
    """Normalize vLLM-compatible tool strictness floor (STRATA_GRAMMAR_TOOL_STRICT).

    - "auto" (default): constrain tool_choice="auto" only when >=1 tool has strict=True;
      non-strict sibling tools keep unconstrained argument text.
    - "function": constrain tool-call envelope/names under tool_choice="auto"; parameters
      are constrained only for tools with strict=True.
    - "parameter": constrain envelope and qwen_xml parameter schemas for all tools under auto.
    - "off": disable grammar constraints for pure tools + tool_choice="auto" (even if strict=True).
    """
    raw = os.environ.get("STRATA_GRAMMAR_TOOL_STRICT", "auto") if env_val is None else env_val
    norm = str(raw).strip().lower()
    if norm in ("", "auto"):
        return "auto"
    if norm == "function":
        return "function"
    if norm in ("parameter", "all", "1", "true", "yes", "on"):
        return "parameter"
    if norm in ("off", "none", "0", "false", "no"):
        return "off"
    return "auto"


def build_grammar_spec(
    response_format,
    tools: list[dict] | None = None,
    tool_choice: tuple[str, str | None] = ("auto", None),
    *,
    dialect: str | GrammarDialect = "xml",
    tok=None,
    think_end_id: int | None = None,
    tool_call_id: int | None = None,
    tool_call_end_id: int | None = None,
    tool_strict: str | None = None,
    parallel_tool_calls: bool = True,
) -> dict | None:
    """Build engine grammar keys for response_format and/or tool_choice via `GrammarDialect`."""
    dialect_obj = dialect if isinstance(dialect, GrammarDialect) else dialect_for_name(str(dialect or "xml"))
    tc_kind, tc_name = tool_choice
    active_tools = list(tools or []) if tc_kind != "none" else []

    kind = response_format.get("type") if isinstance(response_format, dict) else None
    has_structured_rf = kind in ("json_object", "json_schema")
    if not has_structured_rf:
        if not active_tools or not dialect_obj.supports_tools:
            return None
        if tc_kind == "auto":
            strict_lvl = tool_strict_level(tool_strict)
            any_strict = any(t.get("strict") is True for t in active_tools)
            if not ((strict_lvl in ("function", "parameter")) or (strict_lvl == "auto" and any_strict)):
                return None
            out: dict = {}
            if isinstance(think_end_id, int) and think_end_id >= 0:
                out["grammar_after"] = think_end_id
            fmt = dialect_obj.build_triggered_tools(
                active_tools,
                tok,
                strict_all=(strict_lvl == "parameter"),
                parallel_tool_calls=parallel_tool_calls,
                tool_call_id=tool_call_id,
                tool_call_end_id=tool_call_end_id,
            )
            tag_doc = {"type": "structural_tag", "format": fmt}
            out["grammar_tag"] = _b64url(json.dumps(tag_doc, ensure_ascii=False, separators=(",", ":")))
            return out
        if tc_kind not in ("required", "named"):
            return None
        schema = None
    else:
        schema = {"type": "object"} if kind == "json_object" else response_format["json_schema"]["schema"]

    out = {}
    if isinstance(think_end_id, int) and think_end_id >= 0:
        out["grammar_after"] = think_end_id

    if active_tools:
        if not dialect_obj.supports_tools:
            raise ValueError(
                f"structured grammar with tools is not supported for tool dialect {dialect_obj.name!r}"
            )
        if tc_kind == "named":
            selected = [t for t in active_tools if t.get("name") == tc_name]
            if not selected:
                raise ValueError(f"unknown tool_choice function: {tc_name}")
        else:
            selected = active_tools

        strict_lvl = tool_strict_level(tool_strict)
        tool_nodes = [
            {
                "type": "sequence",
                "elements": [
                    WS_NODE,
                    dialect_obj.build_tool_tag(
                        t,
                        tok,
                        strict_params=(True if (tc_kind in ("required", "named") or not has_structured_rf)
                                       else (strict_lvl == "parameter" or t.get("strict") is True)),
                        tool_call_id=tool_call_id,
                        tool_call_end_id=tool_call_end_id,
                    ),
                ],
            }
            for t in selected
        ]
        tool_choice_node = tool_nodes[0] if len(tool_nodes) == 1 else {"type": "or", "elements": tool_nodes}
        tools_call = {"type": "plus", "content": tool_choice_node} if parallel_tool_calls else tool_choice_node

        if tc_kind in ("required", "named") or not has_structured_rf:
            fmt = tools_call
        else:
            # tool_choice == "auto" with response_format: strict tool calls OR [lead_ws, json_schema]
            json_branch = {
                "type": "sequence",
                "elements": [WS_NODE, {"type": "json_schema", "style": "json", "json_schema": schema}],
            }
            fmt = {"type": "or", "elements": [tools_call, json_branch]}
        tag_doc = {"type": "structural_tag", "format": fmt}
        out["grammar_tag"] = _b64url(json.dumps(tag_doc, ensure_ascii=False, separators=(",", ":")))
        return out

    if kind == "json_object":
        out["grammar_mode"] = "json_object"
    else:
        out["grammar_schema"] = _b64url(json.dumps(schema, ensure_ascii=False, separators=(",", ":")))
    return out


def extract_json(text: str) -> str:
    """The first JSON object in `text`: a ```-fenced block's inside when there is one, else the text
    from its first `{`.  Empty when there is nothing to take.  The server's json_schema logprobs
    alignment reads the model's own JSON form with it."""
    s = (text or "").strip()
    if not s:
        return ""
    if s.startswith("```"):
        first = s.find("\n")
        if first != -1:
            end = s.find("```", first + 1)
            if end != -1:
                s = s[first + 1:end].strip()
    start = s.find("{")
    if start == -1:
        return s
    for i, ch in enumerate(s[:start]):
        if ch != "[":
            continue
        if not s[i + 1:start].replace("[", "").strip():
            return s[i:]
        try:
            value, end = json.JSONDecoder().raw_decode(s, i)
        except (ValueError, RecursionError):
            continue
        if isinstance(value, list) and end > start:
            return s[i:end]
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == "\"":
                in_str = False
        else:
            if ch == "\"":
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return s[start:i + 1]
    return s[start:]


def validated_json(text, validator, finish):
    def pairs(items):
        obj = {}
        for key, value in items:
            if key in obj:
                raise ValueError(f"duplicate JSON key: {key}")
            obj[key] = value
        return obj

    def constant(value):
        raise ValueError(f"invalid JSON constant: {value}")

    if finish != "stop":
        raise StructuredOutputError(f"structured output was incomplete (finish_reason={finish}); increase the output budget")
    try:
        value = json.loads(extract_json(text), object_pairs_hook=pairs, parse_constant=constant)
        canonical = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except (ValueError, TypeError) as exc:
        value = None
        if getattr(validator, "repair_escapes", False):      # opt-in (#2893); only after the strict parse failed
            try:
                value = json.loads(repair_latex_escapes(extract_json(text)), object_pairs_hook=pairs,
                                   parse_constant=constant)
                canonical = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                print("[strata] structured output: repaired backslashes that were not valid JSON escapes", flush=True)
            except (ValueError, TypeError):
                value = None
        if value is None:
            raise StructuredOutputError(f"model did not return valid JSON: {exc}") from exc
    try:
        error = next(validator.iter_errors(value), None)
    except Exception as exc:
        raise StructuredOutputError(f"could not validate structured output: {exc}") from exc
    if error is not None:
        path = "/" + "/".join(str(part) for part in error.absolute_path)
        raise StructuredOutputError(f"model output failed the JSON Schema at {path}: {error.message}")
    return canonical
