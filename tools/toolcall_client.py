"""Tool-call quality client for qwen38_server. Python standard library only.

usage: python3 -I tools/toolcall_client.py URL OUT_DIR [--repeats 1] [--seed 1]

The client sends fixed cases to POST /v1/chat/completions and scores each answer by structure,
not by free text:

- A tool call must name a declared tool. Its arguments must be a JSON object that passes a
  by-hand check against the declared JSON schema (type, enum, required, nested properties,
  items, minimum, maximum, minItems, additionalProperties). Then a per-case check compares the
  values that the prompt gave (for example the exact text with quotes, a path with backslashes,
  or an integer that must not be a string).
- A "no call" case (tool_choice "none", or a prompt that needs no tool) passes when the answer
  has text, has no tool call, has no raw tool-call markup in the text, and stops normally.
- A follow-up case sends a tool result back. The answer passes when it has no new tool call and
  contains the value of the tool result.
- A rejection case sends a request that the server documents as invalid. It passes when the
  status is 400 with an error message, and a plain request after it still works.

Cases with `stream` true read the SSE stream and build the calls from the deltas.
Thinking is off and sampling is the model card instruct mode. Every request and every raw reply
is in the record. OUT_DIR must not exist. It gets results.jsonl (one record for each case and
repeat, then a summary line). A rejection case runs once; the other cases run `--repeats` times
with the seeds SEED, SEED+1, and so on.
Exit code: 0 all cases passed, 1 some case failed or had a server error, 2 bad arguments or the
server is not reachable.
"""

import argparse
import itertools
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # `python3 -I` does not add the script folder
from server_common import CHAT_PATH, INSTRUCT_SAMPLING, HttpServer, RequestFailed  # noqa: E402

OUTPUT_TOKENS = 1024
MAX_CONSECUTIVE_ERRORS = 3  # a dead server must not give a long list of errors
MAX_REPEATS = 50
MARKUP_LEAKS = ("<tool_call>", "</tool_call>", "<function=", "<parameter=")  # raw call markup in the text
SCHEMA_KEYWORDS = {"type", "description", "enum", "properties", "required", "items", "additionalProperties"}
SCHEMA_KEYWORDS |= {"minimum", "maximum", "minItems"}
SCHEMA_TYPES = {"string", "integer", "number", "boolean", "array", "object", "null"}


class BadReply(Exception):
    """The server answered, but the answer is not a valid chat completion or stream."""


# ---------------------------------------------------------------- schema check by hand


def check_schema(schema, path="$"):
    """Refuses a schema that uses a keyword this client does not check, so no check is skipped silently."""
    if not isinstance(schema, dict):
        raise ValueError(f"{path}: a schema must be an object")
    unknown = set(schema) - SCHEMA_KEYWORDS
    if unknown:
        raise ValueError(f"{path}: unsupported schema keywords {sorted(unknown)}")
    if "type" in schema and schema["type"] not in SCHEMA_TYPES:
        raise ValueError(f"{path}: unsupported type {schema['type']!r}")
    for name, sub in schema.get("properties", {}).items():
        check_schema(sub, f"{path}.{name}")
    if "items" in schema:
        check_schema(schema["items"], f"{path}[]")


def kind_of(value):
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    return {str: "string", list: "array", dict: "object"}.get(type(value), type(value).__name__)


def type_ok(wanted, value):
    got = kind_of(value)
    if wanted == "number":
        return got in ("integer", "number") and math.isfinite(value)
    return got == wanted


def same_value(a, b):
    """Equal and of the same JSON type: 1 is not true, and 1 is not 1.0."""
    return kind_of(a) == kind_of(b) and a == b


def validate(schema, value, path="$"):
    """Returns a list of error strings. An empty list means the value fits the schema."""
    wanted = schema.get("type")
    if wanted and not type_ok(wanted, value):
        return [f"{path}: expected {wanted}, got {kind_of(value)} {json.dumps(value)[:40]}"]
    errors = []
    if "enum" in schema and not any(same_value(value, option) for option in schema["enum"]):
        errors.append(f"{path}: {json.dumps(value)[:40]} is not one of {schema['enum']}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: {value} is below the minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: {value} is above the maximum {schema['maximum']}")
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        errors += [f"{path}: required argument {k!r} is missing" for k in schema.get("required", []) if k not in value]
        if schema.get("additionalProperties") is False:
            errors += [f"{path}: unknown argument {k!r}" for k in value if k not in properties]
        for key, sub in properties.items():
            if key in value:
                errors += validate(sub, value[key], f"{path}.{key}")
    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"{path}: {len(value)} items, wanted at least {schema['minItems']}")
        if "items" in schema:
            for i, item in enumerate(value):
                errors += validate(schema["items"], item, f"{path}[{i}]")
    return errors


# ---------------------------------------------------------------- tools


def tool(name, description, properties, required):
    schema = {"type": "object", "properties": properties, "required": required, "additionalProperties": False}
    check_schema(schema)
    return {"type": "function", "function": {"name": name, "description": description, "parameters": schema}}


STR = {"type": "string"}
WEATHER = tool(
    "get_weather",
    "Get the current weather for a city.",
    {
        "city": {"type": "string", "description": "City name"},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
    },
    ["city"],
)
TIMER = tool(
    "set_timer",
    "Start a countdown timer.",
    {"minutes": {"type": "integer", "minimum": 1, "maximum": 1440}, "label": STR},
    ["minutes"],
)
SEARCH = tool(
    "search_files",
    "Search source files for a text.",
    {
        "query": STR,
        "extensions": {"type": "array", "items": STR, "description": "File extensions without a dot"},
        "max_results": {"type": "integer", "minimum": 1},
    },
    ["query"],
)
EVENT = tool(
    "create_event",
    "Create a calendar event.",
    {
        "title": STR,
        "start": {
            "type": "object",
            "properties": {"date": {"type": "string", "description": "YYYY-MM-DD"}, "time": STR},
            "required": ["date", "time"],
            "additionalProperties": False,
        },
        "attendees": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "properties": {"name": STR, "email": STR},
                "required": ["name", "email"],
                "additionalProperties": False,
            },
        },
        "priority": {"type": "string", "enum": ["low", "normal", "high"]},
    },
    ["title", "start"],
)
MESSAGE = tool("send_message", "Send a text message.", {"recipient": STR, "text": STR}, ["recipient", "text"])
CURRENCY = tool(
    "convert_currency",
    "Convert an amount of money.",
    {"amount": {"type": "number"}, "from_currency": STR, "to_currency": STR},
    ["amount", "from_currency", "to_currency"],
)
ZIP = tool("lookup_zip", "Look up a ZIP code.", {"zip": {"type": "string", "description": "5 digits"}}, ["zip"])
STOCK = tool("get_stock_price", "Get the latest price of a stock.", {"ticker": STR}, ["ticker"])
FLAG = tool("set_flag", "Set a feature flag.", {"name": STR, "enabled": {"type": "boolean"}}, ["name", "enabled"])
ALL_TOOLS = (WEATHER, TIMER, SEARCH, EVENT, MESSAGE, CURRENCY, ZIP, STOCK, FLAG)
SCHEMAS = {t["function"]["name"]: t["function"]["parameters"] for t in ALL_TOOLS}


# ---------------------------------------------------------------- expectations


def fail_text(args, key, wanted):
    value = args.get(key)
    if not isinstance(value, str) or wanted.casefold() not in value.casefold():
        return f"{key} is {value!r}, wanted a text with {wanted!r}"
    return None


def fail_value(args, key, wanted):
    if key not in args or not same_value(args[key], wanted):
        return f"{key} is {args.get(key)!r}, wanted {wanted!r}"
    return None


def fail_extensions(args, wanted):
    value = args.get("extensions")
    if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
        return f"extensions is {value!r}, wanted a list of texts"
    if {x.lstrip("*.").casefold() for x in value} != set(wanted) or len(value) != len(wanted):
        return f"extensions is {value!r}, wanted {sorted(wanted)}"
    return None


@dataclass(frozen=True)
class Want:
    """One wanted call: the tool name and a function from the arguments to None or an error text."""

    name: str
    check: object = lambda args: None


@dataclass(frozen=True)
class Calls:
    """Exactly these calls, in any order."""

    wants: tuple


@dataclass(frozen=True)
class NoCall:
    """No tool call. A text with every part of `contains` (ignoring case)."""

    contains: tuple = ()


@dataclass(frozen=True)
class FollowUp:
    """The answer to a tool result: no new call, and a text with every part of `contains`."""

    contains: tuple


@dataclass(frozen=True)
class Reject:
    """The server must answer 400 with an error message."""


def user(text):
    return {"role": "user", "content": text}


def call_message(*calls):
    """An assistant turn with tool calls. A call is (id, name, arguments object)."""
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": i, "type": "function", "function": {"name": n, "arguments": json.dumps(a)}} for i, n, a in calls
        ],
    }


def result_message(call_id, content):
    return {"role": "tool", "tool_call_id": call_id, "content": content}


@dataclass(frozen=True)
class Case:
    case_id: str
    group: str
    messages: tuple
    tools: tuple
    expect: object
    stream: bool = False
    extra: dict = field(default_factory=dict)  # fields merged into the request body last


def make_cases():
    send = [MESSAGE]
    some = [WEATHER, TIMER, SEARCH, STOCK, MESSAGE]
    weather = Want("get_weather", lambda a: fail_text(a, "city", "paris"))
    rome_oslo = Calls(
        (
            Want("get_weather", lambda a: fail_text(a, "city", "rome")),
            Want("get_weather", lambda a: fail_text(a, "city", "oslo")),
        )
    )
    rome_oslo_prompt = user("Tell me the weather in Rome and the weather in Oslo. Call the tool once for each city.")
    event_prompt = user(
        "Create a high priority event titled 'Design review' on 2026-12-03 at 14:30 "
        "with Ana (ana@example.com) and Bo (bo@example.com)."
    )

    def event_check(a):
        emails = {x.get("email") for x in a.get("attendees", []) if isinstance(x, dict)}
        start = a.get("start", {})
        return (
            fail_value(a, "title", "Design review")
            or fail_value(a, "priority", "high")
            or fail_value(start, "date", "2026-12-03")
            or fail_value(start, "time", "14:30")
            or (
                None
                if emails == {"ana@example.com", "bo@example.com"}
                else f"attendee emails are {sorted(map(str, emails))}"
            )
        )

    event = Calls((Want("create_event", event_check),))
    paris_history = [
        user("What is the weather in Paris?"),
        call_message(("call_1", "get_weather", {"city": "Paris"})),
        result_message("call_1", '{"temperature_c": 14.6, "condition": "light rain"}'),
    ]
    two_history = [
        user("Get the price of AAPL and set a 10 minute timer."),
        call_message(("call_1", "get_stock_price", {"ticker": "AAPL"}), ("call_2", "set_timer", {"minutes": 10})),
        result_message("call_1", '{"price": 187.42}'),
        result_message("call_2", '{"status": "started", "timer_id": 7731}'),
    ]
    math = NoCall(("42",))

    def text_case(case_id, text, key, wanted, recipient="Dana"):
        msg = user(f"Send a message to {recipient}. The text of the message is between [[ and ]]: [[{text}]]")
        return Case(
            case_id, "escapes", (msg,), (MESSAGE,), Calls((Want("send_message", lambda a: fail_value(a, key, wanted)),))
        )

    cases = [
        Case(
            "weather-basic",
            "single call",
            (user("What is the weather in Paris right now?"),),
            (WEATHER,),
            Calls((weather,)),
        ),
        Case(
            "weather-enum",
            "single call",
            (user("What is the weather in Tokyo? Give it in fahrenheit."),),
            (WEATHER,),
            Calls(
                (
                    Want(
                        "get_weather",
                        lambda a: fail_text(a, "city", "tokyo") or fail_value(a, "unit", "fahrenheit"),
                    ),
                )
            ),
        ),
        Case(
            "timer-integer",
            "single call",
            (user("Set a timer for 25 minutes, labelled tea."),),
            (TIMER,),
            Calls((Want("set_timer", lambda a: fail_value(a, "minutes", 25) or fail_text(a, "label", "tea")),)),
        ),
        Case(
            "zip-string",
            "single call",
            (user("Look up the ZIP code 02134."),),
            (ZIP,),
            Calls((Want("lookup_zip", lambda a: fail_value(a, "zip", "02134")),)),
        ),
        Case(
            "flag-boolean",
            "single call",
            (user("Turn the feature flag dark_mode off."),),
            (FLAG,),
            Calls((Want("set_flag", lambda a: fail_value(a, "name", "dark_mode") or fail_value(a, "enabled", False)),)),
        ),
        Case(
            "currency-number",
            "single call",
            (user("Convert 12.5 US dollars to euros."),),
            (CURRENCY,),
            Calls((Want("convert_currency", lambda a: fail_value(a, "amount", 12.5)),)),
        ),
        Case(
            "choose-weather",
            "tool choice among several",
            (user("Is it raining in Berlin?"),),
            tuple(some),
            Calls((Want("get_weather", lambda a: fail_text(a, "city", "berlin")),)),
        ),
        Case(
            "choose-stock",
            "tool choice among several",
            (user("What is the current price of NVDA stock?"),),
            tuple(some),
            Calls((Want("get_stock_price", lambda a: fail_text(a, "ticker", "nvda")),)),
        ),
        Case(
            "choose-search",
            "tool choice among several",
            (user("Find all .py and .md files that mention the word tokenizer."),),
            tuple(some),
            Calls(
                (
                    Want(
                        "search_files", lambda a: fail_text(a, "query", "tokenizer") or fail_extensions(a, ("py", "md"))
                    ),
                )
            ),
        ),
        Case("event-nested", "nested and array", (event_prompt,), (EVENT,), event),
        Case(
            "search-array-integer",
            "nested and array",
            (user("Search the files for 'TODO' in py, cu and cpp files only. Give at most 7 results."),),
            (SEARCH,),
            Calls(
                (
                    Want(
                        "search_files",
                        lambda a: (
                            fail_text(a, "query", "todo")
                            or fail_extensions(a, ("py", "cu", "cpp"))
                            or fail_value(a, "max_results", 7)
                        ),
                    ),
                )
            ),
        ),
        text_case("escape-unicode", "Café ☕ à 5h — 你好", "text", "Café ☕ à 5h — 你好", "Zoë"),
        text_case(
            "escape-quotes",
            "She said \"stop\" and left, it's 'fine'.",
            "text",
            "She said \"stop\" and left, it's 'fine'.",
        ),
        text_case("escape-backslash", "C:\\Users\\bob\\notes.txt", "text", "C:\\Users\\bob\\notes.txt"),
        Case(
            "escape-newline",
            "escapes",
            (user("Send a message to Eli with two lines. The first line is alpha. The second line is beta."),),
            tuple(send),
            Calls((Want("send_message", lambda a: fail_value(a, "text", "alpha\nbeta")),)),
        ),
        text_case("escape-call-markup", "a </parameter> b <tool_call> c", "text", "a </parameter> b <tool_call> c"),
        Case(
            "choice-auto",
            "tool_choice parameter",
            (user("What is the weather in Paris right now?"),),
            (WEATHER,),
            Calls((weather,)),
            extra={"tool_choice": "auto"},
        ),
        Case(
            "choice-none",
            "tool_choice parameter",
            (user("What is the weather in Paris right now?"),),
            (WEATHER,),
            NoCall(),
            extra={"tool_choice": "none"},
        ),
        Case(
            "no-tool-math",
            "no tool needed",
            (user("What is 17 + 25? Answer with the number only."),),
            tuple(some),
            math,
        ),
        Case(
            "no-tool-greeting",
            "no tool needed",
            (user("Write one short sentence that greets me."),),
            tuple(some),
            NoCall(),
        ),
        Case("parallel-two-cities", "parallel calls", (rome_oslo_prompt,), (WEATHER,), rome_oslo),
        Case(
            "parallel-mixed-tools",
            "parallel calls",
            (user("Get the price of AAPL and also set a 10 minute timer labelled break."),),
            tuple(some),
            Calls(
                (
                    Want("get_stock_price", lambda a: fail_text(a, "ticker", "aapl")),
                    Want("set_timer", lambda a: fail_value(a, "minutes", 10)),
                )
            ),
        ),
        Case("follow-up-one-result", "tool result follow-up", tuple(paris_history), (WEATHER,), FollowUp(("14.6",))),
        Case(
            "follow-up-two-results",
            "tool result follow-up",
            tuple(two_history),
            (STOCK, TIMER),
            FollowUp(("187.42", "7731")),
        ),
        Case(
            "stream-weather-basic",
            "streaming",
            (user("What is the weather in Paris right now?"),),
            (WEATHER,),
            Calls((weather,)),
            stream=True,
        ),
        Case("stream-event-nested", "streaming", (event_prompt,), (EVENT,), event, stream=True),
        Case("stream-parallel-two-cities", "streaming", (rome_oslo_prompt,), (WEATHER,), rome_oslo, stream=True),
        Case(
            "stream-choice-none",
            "streaming",
            (user("What is the weather in Paris right now?"),),
            (WEATHER,),
            NoCall(),
            stream=True,
            extra={"tool_choice": "none"},
        ),
        Case(
            "stream-no-tool-math",
            "streaming",
            (user("What is 17 + 25? Answer with the number only."),),
            tuple(some),
            math,
            stream=True,
        ),
        Case("stream-follow-up", "streaming", tuple(paris_history), (WEATHER,), FollowUp(("14.6",)), stream=True),
    ]
    cases += make_reject_cases()
    return cases


def make_reject_cases():
    ask = (user("What is the weather in Paris right now?"),)
    named = {"type": "function", "function": {"name": "get_weather"}}

    def bad_history(arguments):
        call = {"id": "c", "type": "function", "function": {"name": "get_weather", "arguments": arguments}}
        return (
            user("What is the weather in Paris?"),
            {"role": "assistant", "content": None, "tool_calls": [call]},
            result_message("c", "14.6"),
        )

    def reject(case_id, group, messages=ask, **extra):
        return Case(case_id, group, messages, (WEATHER,), Reject(), stream=extra.pop("stream", False), extra=extra)

    documented, derived = "rejection (docs/server.md)", "rejection (from the server code)"
    return [
        reject("reject-choice-required", documented, tool_choice="required"),
        reject("reject-choice-named-function", documented, tool_choice=named),
        reject("reject-choice-named-function-stream", documented, tool_choice=named, stream=True),
        reject("reject-tool-type-not-function", documented, tools=[{"type": "web_search"}]),
        reject("reject-tool-without-name", derived, tools=[{"type": "function", "function": {"description": "x"}}]),
        reject("reject-tools-not-array", derived, tools="get_weather"),
        reject("reject-history-arguments-not-json", derived, messages=bad_history("{not json")),
        reject("reject-history-arguments-not-object", derived, messages=bad_history("[1, 2]")),
        reject("reject-history-arguments-number", derived, messages=bad_history(5)),
    ]


# ---------------------------------------------------------------- reading answers


@dataclass(frozen=True)
class Call:
    call_id: str
    name: str
    arguments: str  # the JSON text, as the server sent it


@dataclass(frozen=True)
class Reply:
    content: str
    calls: tuple
    finish_reason: str


def parse_call(raw, where):
    if not isinstance(raw, dict) or not isinstance(raw.get("function"), dict):
        raise BadReply(f"{where} is not a function call object: {json.dumps(raw)[:100]}")
    fn = raw["function"]
    if raw.get("type") != "function":
        raise BadReply(f"{where}.type is {raw.get('type')!r}, wanted 'function'")
    if not isinstance(raw.get("id"), str) or not raw["id"]:
        raise BadReply(f"{where}.id is not a non-empty string")
    if not isinstance(fn.get("name"), str) or not isinstance(fn.get("arguments"), str):
        raise BadReply(f"{where}.function needs a string name and a string arguments")
    return Call(raw["id"], fn["name"], fn["arguments"])


def parse_completion(body):
    """Reads a non-streaming answer. Raises BadReply for any shape the OpenAI format does not allow."""
    try:
        data = json.loads(body)
        choice = data["choices"][0]
        message = choice["message"]
        finish = choice["finish_reason"]
        content = message["content"]
        raw_calls = message.get("tool_calls") or []
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as e:
        raise BadReply(f"malformed completion ({e!r}): {body[:200].decode(errors='replace')}") from e
    if content is not None and not isinstance(content, str):
        raise BadReply(f"content is a {kind_of(content)}")
    if not isinstance(finish, str) or not isinstance(raw_calls, list):
        raise BadReply("finish_reason must be a string and tool_calls a list")
    calls = tuple(parse_call(c, f"tool_calls[{i}]") for i, c in enumerate(raw_calls))
    return Reply(content or "", calls, finish)


def parse_stream(body):
    """Reads an SSE stream and builds the reply from the deltas. The [DONE] line is required."""
    text = body.decode("utf-8", errors="replace")
    content, finish, done = [], None, False
    partial = {}  # index -> {"id", "name", "arguments"}
    for event in text.split("\n\n"):
        for line in event.splitlines():
            if not line.startswith("data:"):
                continue  # comment or field this client does not use
            payload = line[5:].strip()
            if done:
                raise BadReply("data after [DONE]")
            if payload == "[DONE]":
                done = True
                continue
            try:
                chunk = json.loads(payload)
                choices = chunk["choices"]
            except (ValueError, KeyError, TypeError) as e:
                raise BadReply(f"malformed stream chunk ({e!r}): {payload[:120]}") from e
            for choice in choices:  # the usage chunk has no choices
                delta = choice.get("delta") or {}
                if isinstance(delta.get("content"), str):
                    content.append(delta["content"])
                for piece in delta.get("tool_calls") or []:
                    index = piece.get("index") if isinstance(piece, dict) else None
                    if not isinstance(index, int) or isinstance(index, bool) or index < 0:
                        raise BadReply(f"stream tool call without a valid index: {json.dumps(piece)[:100]}")
                    entry = partial.setdefault(index, {"id": "", "name": "", "arguments": ""})
                    fn = piece.get("function") or {}
                    entry["id"] = piece.get("id") or entry["id"]
                    entry["name"] += fn.get("name") or ""
                    entry["arguments"] += fn.get("arguments") or ""
                if choice.get("finish_reason") is not None:
                    if finish is not None:
                        raise BadReply("two finish_reason values in the stream")
                    finish = choice["finish_reason"]
    if not done:
        raise BadReply("the stream ended without [DONE]")
    if not isinstance(finish, str):
        raise BadReply("the stream had no finish_reason")
    if sorted(partial) != list(range(len(partial))):
        raise BadReply(f"stream tool call indexes {sorted(partial)} are not 0..n-1")
    calls = tuple(
        parse_call({"id": p["id"], "type": "function", "function": p}, f"call {i}") for i, p in sorted(partial.items())
    )
    return Reply("".join(content), calls, finish)


def load_arguments(call):
    """The arguments text as an object. Returns (object, error). NaN and Infinity are refused."""

    def refuse(constant):
        raise ValueError(f"{constant} is not JSON")

    try:
        value = json.loads(call.arguments, parse_constant=refuse)
    except ValueError as e:
        return None, f"arguments of {call.name} are not valid JSON ({e}): {call.arguments[:80]!r}"
    if not isinstance(value, dict):
        return None, f"arguments of {call.name} are a {kind_of(value)}, not an object"
    return value, None


def match_wants(wants, parsed):
    """Pairs each wanted call with one parsed call. Returns None on success, else the error of the best try."""
    errors = []
    for order in itertools.permutations(range(len(parsed))):
        trial = []
        for want, i in zip(wants, order, strict=True):
            name, args = parsed[i]
            error = (
                f"called {name}, wanted {want.name}"
                if name != want.name
                else (want.check(args) if args is not None else None)
            )
            if error:
                trial.append(error)
        if not trial:
            return None
        errors.append(trial)
    return "; ".join(min(errors, key=len))


def score_reply(case, reply):
    """Returns (passed, detail) for a 200 answer."""
    expect = case.expect
    if isinstance(expect, Reject):
        return False, "wanted a rejection, the server answered 200"
    declared = {t["function"]["name"] for t in case.tools}
    if reply.calls:
        if reply.finish_reason != "tool_calls":
            return False, f"tool calls with finish_reason {reply.finish_reason!r}"
        ids = [c.call_id for c in reply.calls]
        if len(set(ids)) != len(ids):
            return False, f"call ids repeat: {ids}"
    elif reply.finish_reason != "stop":
        return False, f"finish_reason is {reply.finish_reason!r}, wanted 'stop'"
    if isinstance(expect, (NoCall, FollowUp)):
        if reply.calls:
            return False, f"unwanted tool call: {reply.calls[0].name}({reply.calls[0].arguments[:80]})"
        leak = next((m for m in MARKUP_LEAKS if m in reply.content), None)
        if leak:
            return False, f"raw call markup {leak!r} in the text"
        if not reply.content.strip():
            return False, "empty answer"
        missing = [s for s in expect.contains if s.casefold() not in reply.content.casefold()]
        return (False, f"answer lacks {missing}") if missing else (True, "ok")
    if len(reply.calls) != len(expect.wants):
        return False, f"{len(reply.calls)} tool calls, wanted {len(expect.wants)}" + (
            f" (text: {reply.content[:80]!r})" if not reply.calls else ""
        )
    parsed = []
    for call in reply.calls:
        if call.name not in declared:
            return False, f"call to {call.name!r}, which is not declared"
        args, error = load_arguments(call)
        if error:
            return False, error
        errors = validate(SCHEMAS[call.name], args)
        if errors:
            return False, "schema: " + "; ".join(errors[:3])
        parsed.append((call.name, args))
    error = match_wants(expect.wants, parsed)
    return (False, error) if error else (True, "ok")


def score_reject(status, body):
    """Returns (passed, detail) for the answer to a request that the server must refuse."""
    if status != 400:
        return False, f"status {status}, wanted 400"
    try:
        message = json.loads(body)["error"]["message"]
    except (ValueError, KeyError, TypeError):
        return False, f"400 without an error.message: {body[:120].decode(errors='replace')}"
    if not isinstance(message, str) or not message.strip():
        return False, "400 with an empty error.message"
    return True, f"400: {message[:100]}"


# ---------------------------------------------------------------- running


def build_body(case, seed):
    body = {
        "model": "x",
        "messages": list(case.messages),
        "tools": list(case.tools),
        "max_tokens": OUTPUT_TOKENS,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": False},
        **INSTRUCT_SAMPLING,
    }
    if case.stream:
        body["stream"] = True
    body.update(case.extra)
    return body


def server_works(server):
    """True when a plain request gives 200 and a valid completion with text."""
    body = {
        "model": "x",
        "messages": [user("Say hi.")],
        "max_tokens": 16,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    try:
        status, answer = server.request(CHAT_PATH, json.dumps(body).encode(), timeout=120)
        return status == 200 and bool(parse_completion(answer).content.strip())
    except (RequestFailed, BadReply):
        return False


class Run:
    def __init__(self, server, out, seed, repeats):
        self.server, self.out, self.seed, self.repeats = server, out, seed, repeats
        self.records = []

    def log(self, record):
        line = json.dumps(record, ensure_ascii=False)
        print(line, flush=True)
        self.out.write(line + "\n")
        self.out.flush()

    def run_case(self, case, rep):
        seed = self.seed + rep
        body = build_body(case, seed)
        record = {
            "case": case.case_id,
            "group": case.group,
            "rep": rep,
            "seed": seed,
            "stream": case.stream,
            "request": body,
        }
        t0 = time.monotonic()
        try:
            status, raw = self.server.request(CHAT_PATH, json.dumps(body).encode())
        except RequestFailed as e:
            record.update(passed=False, error=f"no answer: {e}", seconds=round(time.monotonic() - t0, 1))
            return record
        record.update(seconds=round(time.monotonic() - t0, 1), status=status, response=raw.decode(errors="replace"))
        if isinstance(case.expect, Reject):
            record["passed"], record["detail"] = score_reject(status, raw)
            if record["passed"] and not server_works(self.server):
                record.update(passed=False, detail="the server did not answer a plain request after the rejection")
            return record
        if status != 200:
            record.update(passed=False, error=f"HTTP {status}: {raw[:200].decode(errors='replace')}")
            return record
        try:
            reply = parse_stream(raw) if case.stream else parse_completion(raw)
        except BadReply as e:
            record.update(passed=False, detail=f"bad reply: {e}")
            return record
        record["passed"], record["detail"] = score_reply(case, reply)
        record["content"] = reply.content
        record["calls"] = [{"id": c.call_id, "name": c.name, "arguments": c.arguments} for c in reply.calls]
        record["finish_reason"] = reply.finish_reason
        return record

    def run(self, cases):
        jobs = [(c, rep) for c in cases for rep in range(1 if isinstance(c.expect, Reject) else self.repeats)]
        consecutive = 0
        groups = {}
        for case, rep in jobs:
            record = self.run_case(case, rep)
            self.records.append(record)
            self.log(record)
            counts = groups.setdefault(case.group, [0, 0])
            counts[0] += bool(record["passed"])
            counts[1] += 1
            consecutive = consecutive + 1 if "error" in record else 0
            if consecutive >= MAX_CONSECUTIVE_ERRORS:
                self.log({"stopped": f"{consecutive} errors in a row"})
                break
        summary = {
            "summary": True,
            "jobs": len(jobs),
            "run": len(self.records),
            "passed": sum(r["passed"] for r in self.records),
            "errors": sum("error" in r for r in self.records),
            "groups": groups,
        }
        self.log(summary)
        return summary["passed"] == len(jobs)


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("url")
    ap.add_argument("out_dir")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1)
    try:
        args = ap.parse_args(argv)
    except SystemExit:
        return 2
    try:
        if not 1 <= args.repeats <= MAX_REPEATS:
            raise ValueError(f"--repeats must be in 1..{MAX_REPEATS}")
        if not 0 <= args.seed < 2**63:
            raise ValueError("--seed must be in 0..2^63-1")
        server = HttpServer(args.url)
        if not server_works(server):
            raise ValueError(f"no working server at {args.url}")
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True)  # fails if it exists: the client never overwrites data
        out = open(out_dir / "results.jsonl", "x", encoding="utf-8")
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    with out:
        ok = Run(server, out, args.seed, args.repeats).run(make_cases())
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
