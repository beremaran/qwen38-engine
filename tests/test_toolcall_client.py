"""Tests of tools/toolcall_client.py against a fake HTTP server. No GPU, no model.

Run: python3 -I tests/test_toolcall_client.py
"""

import http.server
import importlib.util
import io
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("toolcall_client", ROOT / "tools" / "toolcall_client.py")
tc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tc)

# What a perfect model answers for each case: a list of (tool, arguments), or text for a case with no call.
PERFECT = {
    "weather-basic": [("get_weather", {"city": "Paris"})],
    "weather-enum": [("get_weather", {"city": "Tokyo", "unit": "fahrenheit"})],
    "timer-integer": [("set_timer", {"minutes": 25, "label": "tea"})],
    "zip-string": [("lookup_zip", {"zip": "02134"})],
    "flag-boolean": [("set_flag", {"name": "dark_mode", "enabled": False})],
    "currency-number": [("convert_currency", {"amount": 12.5, "from_currency": "USD", "to_currency": "EUR"})],
    "choose-weather": [("get_weather", {"city": "Berlin"})],
    "choose-stock": [("get_stock_price", {"ticker": "NVDA"})],
    "choose-search": [("search_files", {"query": "tokenizer", "extensions": ["py", "md"]})],
    "event-nested": [
        (
            "create_event",
            {
                "title": "Design review",
                "start": {"date": "2026-12-03", "time": "14:30"},
                "attendees": [{"name": "Ana", "email": "ana@example.com"}, {"name": "Bo", "email": "bo@example.com"}],
                "priority": "high",
            },
        )
    ],
    "search-array-integer": [("search_files", {"query": "TODO", "extensions": ["py", "cu", "cpp"], "max_results": 7})],
    "escape-unicode": [("send_message", {"recipient": "Zoë", "text": "Café ☕ à 5h — 你好"})],
    "escape-quotes": [("send_message", {"recipient": "Dana", "text": "She said \"stop\" and left, it's 'fine'."})],
    "escape-backslash": [("send_message", {"recipient": "Dana", "text": "C:\\Users\\bob\\notes.txt"})],
    "escape-newline": [("send_message", {"recipient": "Eli", "text": "alpha\nbeta"})],
    "escape-call-markup": [("send_message", {"recipient": "Dana", "text": "a </parameter> b <tool_call> c"})],
    "choice-auto": [("get_weather", {"city": "Paris"})],
    "choice-none": "I cannot look it up. It is often rainy in Paris.",
    "no-tool-math": "42",
    "no-tool-greeting": "Hello, I hope you have a good day.",
    "parallel-two-cities": [("get_weather", {"city": "Oslo"}), ("get_weather", {"city": "Rome"})],
    "parallel-mixed-tools": [("get_stock_price", {"ticker": "AAPL"}), ("set_timer", {"minutes": 10, "label": "break"})],
    "follow-up-one-result": "It is 14.6 degrees with light rain.",
    "follow-up-two-results": "AAPL costs 187.42. Your timer 7731 started.",
}
PERFECT["stream-weather-basic"] = PERFECT["weather-basic"]
PERFECT["stream-event-nested"] = PERFECT["event-nested"]
PERFECT["stream-parallel-two-cities"] = PERFECT["parallel-two-cities"]
PERFECT["stream-choice-none"] = PERFECT["choice-none"]
PERFECT["stream-no-tool-math"] = PERFECT["no-tool-math"]
PERFECT["stream-follow-up"] = PERFECT["follow-up-one-result"]


def completion(answer):
    """The non-streaming JSON for `answer`: text, or a list of (tool, arguments)."""
    if isinstance(answer, str):
        message, finish = {"role": "assistant", "content": answer}, "stop"
    else:
        calls = [
            {"id": f"call_{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
            for i, (n, a) in enumerate(answer)
        ]
        message, finish = {"role": "assistant", "content": None, "tool_calls": calls}, "tool_calls"
    return {"choices": [{"index": 0, "message": message, "finish_reason": finish}], "usage": {}}


def sse(chunks, done=True):
    text = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)
    return (text + ("data: [DONE]\n\n" if done else "")).encode()


def stream_chunks(answer):
    """Chunks as the server writes them: a role chunk, the content or one chunk for each call, the end."""
    delta = lambda d, finish=None: {"choices": [{"index": 0, "delta": d, "finish_reason": finish}]}  # noqa: E731
    chunks = [delta({"role": "assistant", "content": ""})]
    if isinstance(answer, str):
        chunks += [delta({"content": answer[:2]}), delta({"content": answer[2:]}), delta({}, "stop")]
    else:
        for i, (n, a) in enumerate(answer):
            call = {
                "index": i,
                "id": f"call_{i}",
                "type": "function",
                "function": {"name": n, "arguments": json.dumps(a)},
            }
            chunks.append(delta({"tool_calls": [call]}))
        chunks.append(delta({}, "tool_calls"))
    return chunks


class Fake:
    """Answers each case of the table as `behave` says. Default: the perfect model."""

    def __init__(self, behave=None, plain_status=200):
        self.requests = []
        self.behave = behave or self.perfect
        self.plain_status = plain_status
        outer = self
        self.by_body = {}
        for case in tc.make_cases():
            self.by_body[self.key(tc.build_body(case, 0))] = case

        class Handler(http.server.BaseHTTPRequestHandler):
            def send(self, status, data, ctype="application/json"):
                data = data if isinstance(data, bytes) else json.dumps(data).encode()
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(body)
                case = outer.by_body.get(outer.key(body))
                if case is None:  # the plain request of the health check
                    if outer.plain_status != 200:
                        return self.send(outer.plain_status, {"error": {"message": "boom"}})
                    return self.send(200, completion("Hi there."))
                status, data = outer.behave(case, body)
                self.send(status, data)

            def log_message(self, *args):
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    @staticmethod
    def key(body):
        return json.dumps({k: v for k, v in body.items() if k != "seed"}, sort_keys=True)

    @staticmethod
    def perfect(case, body):
        if isinstance(case.expect, tc.Reject):
            return 400, {"error": {"message": "unsupported", "code": "unsupported_value"}}
        answer = PERFECT[case.case_id]
        return 200, sse(stream_chunks(answer)) if body.get("stream") else completion(answer)

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def case_named(name):
    return next(c for c in tc.make_cases() if c.case_id == name)


def reply(content="", calls=(), finish=None):
    calls = tuple(tc.Call(f"call_{i}", n, a if isinstance(a, str) else json.dumps(a)) for i, (n, a) in enumerate(calls))
    return tc.Reply(content, calls, finish or ("tool_calls" if calls else "stop"))


class Base(unittest.TestCase):
    def setUp(self):
        stdout, sys.stdout = sys.stdout, io.StringIO()  # Run.log prints every record
        self.addCleanup(setattr, sys, "stdout", stdout)

    def serve(self, **kwargs):
        fake = Fake(**kwargs)
        self.addCleanup(fake.close)
        return fake

    def run_client(self, fake, extra=()):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out_dir = Path(tmp.name) / "out"
        code = tc.main([fake.url, str(out_dir), *extra])
        results = out_dir / "results.jsonl"
        rows = (
            [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines()] if results.exists() else []
        )
        return code, rows


class SchemaTests(unittest.TestCase):
    def errors(self, schema, value):
        return tc.validate(schema, value)

    def test_integer_is_not_a_string_a_bool_or_a_float(self):
        schema = {"type": "integer"}
        for bad in ("25", True, 25.0, None, [25]):
            self.assertTrue(self.errors(schema, bad), msg=repr(bad))
        self.assertEqual(self.errors(schema, 25), [])

    def test_number_takes_int_and_float_but_not_bool_or_non_finite(self):
        schema = {"type": "number"}
        self.assertEqual(self.errors(schema, 12), [])
        self.assertEqual(self.errors(schema, 12.5), [])
        for bad in (True, "12.5", float("nan"), float("inf")):
            self.assertTrue(self.errors(schema, bad), msg=repr(bad))

    def test_string_is_not_a_number_even_with_leading_zero(self):
        self.assertTrue(self.errors({"type": "string"}, 2134))
        self.assertEqual(self.errors({"type": "string"}, "02134"), [])

    def test_enum_checks_type_as_well_as_value(self):
        schema = {"enum": [1, "a"]}
        self.assertEqual(self.errors(schema, 1), [])
        for bad in (True, 1.0, "1", "A", None):
            self.assertTrue(self.errors(schema, bad), msg=repr(bad))

    def test_minimum_and_maximum_include_the_boundary(self):
        schema = {"type": "integer", "minimum": 1, "maximum": 1440}
        for good in (1, 1440):
            self.assertEqual(self.errors(schema, good), [])
        for bad in (0, 1441, -5):
            self.assertTrue(self.errors(schema, bad), msg=bad)

    def test_required_extra_and_nested_paths(self):
        schema = tc.SCHEMAS["create_event"]
        good = {"title": "t", "start": {"date": "d", "time": "x"}}
        self.assertEqual(self.errors(schema, good), [])
        self.assertIn("required argument 'title'", self.errors(schema, {"start": good["start"]})[0])
        self.assertIn("unknown argument 'when'", self.errors(schema, {**good, "when": 1})[0])
        self.assertIn("$.start: required argument 'time'", self.errors(schema, {**good, "start": {"date": "d"}})[0])
        self.assertIn(
            "$.start.time: expected string", self.errors(schema, {**good, "start": {"date": "d", "time": 5}})[0]
        )

    def test_array_items_and_min_items(self):
        schema = tc.SCHEMAS["create_event"]
        base = {"title": "t", "start": {"date": "d", "time": "x"}}
        self.assertIn("0 items", self.errors(schema, {**base, "attendees": []})[0])
        errors = self.errors(schema, {**base, "attendees": [{"name": "a", "email": "e"}, {"name": "b", "email": 7}]})
        self.assertIn("$.attendees[1].email: expected string", errors[0])
        self.assertTrue(self.errors(schema, {**base, "attendees": "ana@example.com"}))

    def test_an_object_is_not_an_array_and_an_array_is_not_an_object(self):
        self.assertTrue(self.errors({"type": "object"}, []))
        self.assertTrue(self.errors({"type": "array"}, {}))

    def test_check_schema_refuses_keywords_it_does_not_check(self):
        for bad in (
            {"pattern": "x"},
            {"oneOf": []},
            {"type": "date"},
            {"properties": {"a": {"format": "x"}}},
            [],
            "string",
        ):
            with self.assertRaises(ValueError, msg=repr(bad)):
                tc.check_schema(bad)

    def test_every_declared_tool_has_a_checkable_schema(self):
        for t in tc.ALL_TOOLS:
            tc.check_schema(t["function"]["parameters"])


class CaseTableTests(unittest.TestCase):
    def test_ids_are_distinct_and_every_group_has_cases(self):
        cases = tc.make_cases()
        self.assertEqual(len({c.case_id for c in cases}), len(cases))
        groups = {c.group for c in cases}
        for needed in ("single call", "tool choice among several", "nested and array", "escapes", "no tool needed"):
            self.assertIn(needed, groups)
        for needed in ("parallel calls", "tool result follow-up", "streaming", "tool_choice parameter"):
            self.assertIn(needed, groups)

    def test_every_wanted_tool_is_declared_in_its_case(self):
        for c in tc.make_cases():
            if isinstance(c.expect, tc.Calls):
                declared = {t["function"]["name"] for t in c.tools}
                self.assertLessEqual({w.name for w in c.expect.wants}, declared, msg=c.case_id)

    def test_the_documented_rejections_are_all_present(self):
        extras = [c.extra for c in tc.make_cases() if isinstance(c.expect, tc.Reject)]
        self.assertIn("required", [e.get("tool_choice") for e in extras])
        self.assertTrue(any(isinstance(e.get("tool_choice"), dict) for e in extras))
        self.assertTrue(any(e.get("tools") == [{"type": "web_search"}] for e in extras))

    def test_a_perfect_model_has_an_answer_for_every_generation_case(self):
        names = {c.case_id for c in tc.make_cases() if not isinstance(c.expect, tc.Reject)}
        self.assertEqual(names, set(PERFECT))

    def test_request_body_is_thinking_off_with_card_sampling_and_extra_wins(self):
        body = tc.build_body(case_named("choice-none"), 7)
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual((body["seed"], body["tool_choice"]), (7, "none"))
        for key, value in tc.INSTRUCT_SAMPLING.items():
            self.assertEqual(body[key], value)
        self.assertNotIn("stream", body)
        self.assertTrue(tc.build_body(case_named("stream-weather-basic"), 1)["stream"])
        self.assertEqual(tc.build_body(case_named("reject-tools-not-array"), 1)["tools"], "get_weather")


class ParseCompletionTests(unittest.TestCase):
    def test_good_text_and_call_replies(self):
        r = tc.parse_completion(json.dumps(completion("hello")).encode())
        self.assertEqual((r.content, r.calls, r.finish_reason), ("hello", (), "stop"))
        r = tc.parse_completion(json.dumps(completion([("get_weather", {"city": "x"})])).encode())
        self.assertEqual((r.content, r.calls[0].name, r.finish_reason), ("", "get_weather", "tool_calls"))

    def test_malformed_replies_raise_bad_reply(self):
        good = completion([("get_weather", {"city": "x"})])

        def mutate(path, value):
            data = json.loads(json.dumps(good))
            node = data
            for step in path[:-1]:
                node = node[step]
            if value is KeyError:
                del node[path[-1]]
            else:
                node[path[-1]] = value
            return json.dumps(data).encode()

        call = ["choices", 0, "message", "tool_calls", 0]
        bad = [
            b"",
            b"not json",
            b"[]",
            b'{"choices": []}',
            b'{"choices": [{}]}',
            b'{"choices": [{"message": {}, "finish_reason": "stop"}]}',
            mutate(["choices", 0, "message", "content"], 5),
            mutate(["choices", 0, "finish_reason"], KeyError),
            mutate(["choices", 0, "finish_reason"], None),
            mutate(["choices", 0, "message", "tool_calls"], {"a": 1}),
            mutate([*call, "id"], ""),
            mutate([*call, "id"], KeyError),
            mutate([*call, "type"], "custom"),
            mutate([*call, "function", "arguments"], {"city": "x"}),
            mutate([*call, "function", "name"], KeyError),
            mutate([*call, "function"], "get_weather"),
        ]
        for body in bad:
            with self.assertRaises(tc.BadReply, msg=body):
                tc.parse_completion(body)


class ParseStreamTests(unittest.TestCase):
    def test_call_deltas_are_joined_by_index(self):
        r = tc.parse_stream(sse(stream_chunks([("a", {"x": 1}), ("b", {"y": 2})])))
        self.assertEqual([(c.name, json.loads(c.arguments)) for c in r.calls], [("a", {"x": 1}), ("b", {"y": 2})])
        self.assertEqual(r.finish_reason, "tool_calls")

    def test_argument_fragments_are_joined(self):
        d = lambda tool_call, finish=None: {"choices": [{"delta": {"tool_calls": tool_call}, "finish_reason": finish}]}  # noqa: E731
        chunks = [
            d([{"index": 0, "id": "c", "function": {"name": "f", "arguments": '{"a": '}}]),
            d([{"index": 0, "function": {"arguments": "1}"}}]),
            d(None, "tool_calls"),
        ]
        r = tc.parse_stream(sse(chunks))
        self.assertEqual((r.calls[0].name, r.calls[0].arguments), ("f", '{"a": 1}'))

    def test_text_stream_with_usage_chunk_and_comment_line(self):
        raw = b": keep-alive\n\n" + sse([*stream_chunks("hello"), {"choices": [], "usage": {"total_tokens": 3}}])
        r = tc.parse_stream(raw)
        self.assertEqual((r.content, r.finish_reason), ("hello", "stop"))

    def test_broken_streams_raise_bad_reply(self):
        good = stream_chunks([("a", {"x": 1})])
        no_finish = good[:-1]
        two_finish = [*good, good[-1]]

        def piece(index):
            call = {"index": index, "id": "c", "function": {"name": "f", "arguments": "{}"}}
            return {"choices": [{"delta": {"tool_calls": [call]}}]}

        bad = [
            sse(good, done=False),  # cut: no [DONE]
            sse(no_finish),
            sse(two_finish),
            sse(good) + b"data: " + json.dumps(good[0]).encode() + b"\n\n",  # data after [DONE]
            b"data: {not json\n\ndata: [DONE]\n\n",
            b'data: {"nochoices": 1}\n\ndata: [DONE]\n\n',
            b"",
            sse([piece(None), good[-1]]),
            sse([piece(-1), good[-1]]),
            sse([piece(True), good[-1]]),
            sse([piece(1), good[-1]]),  # a gap: index 1 without 0
        ]
        for raw in bad:
            with self.assertRaises(tc.BadReply, msg=raw[:80]):
                tc.parse_stream(raw)


class ScoreCallTests(unittest.TestCase):
    def check(self, name, r):
        return tc.score_reply(case_named(name), r)

    def test_truncated_or_malformed_arguments_fail_with_the_cause(self):
        for text in ('{"city": "Par', "", "[1]", '"x"', '{"city": NaN}', '{"city": "Paris"} tail', "null"):
            passed, detail = self.check("weather-basic", reply(calls=[("get_weather", text)]))
            self.assertFalse(passed, msg=text)
            self.assertIn("arguments of get_weather", detail, msg=text)

    def test_schema_near_misses_fail(self):
        cases = {
            "zip-string": ({"zip": 2134}, "expected string"),
            "flag-boolean": ({"name": "dark_mode", "enabled": "false"}, "expected boolean"),
            "timer-integer": ({"minutes": "25"}, "expected integer"),
            "search-array-integer": ({"query": "TODO", "extensions": "py", "max_results": 7}, "expected array"),
            "weather-basic": ({"unit": "celsius"}, "required argument 'city'"),
            "weather-enum": ({"city": "Tokyo", "unit": "kelvin"}, "is not one of"),
        }
        for name, (args, wanted) in cases.items():
            tool = case_named(name).tools[0]["function"]["name"]
            passed, detail = self.check(name, reply(calls=[(tool, args)]))
            self.assertFalse(passed, msg=name)
            self.assertIn(wanted, detail, msg=name)
        passed, detail = self.check("weather-basic", reply(calls=[("get_weather", {"city": "Paris", "zip": "1"})]))
        self.assertIn("unknown argument", detail)

    def test_a_valid_call_with_a_wrong_value_fails(self):
        for name, args in (
            ("weather-basic", {"city": "London"}),
            ("zip-string", {"zip": "2134"}),
            ("flag-boolean", {"name": "dark_mode", "enabled": True}),
            ("timer-integer", {"minutes": 26}),
            ("escape-backslash", {"recipient": "D", "text": "C:\\\\Users\\\\bob\\\\notes.txt"}),
            ("escape-newline", {"recipient": "E", "text": "alpha beta"}),
            ("escape-unicode", {"recipient": "Zoe", "text": "Cafe  a 5h  "}),
            ("escape-call-markup", {"recipient": "D", "text": "a  b  c"}),
            ("currency-number", {"amount": 12, "from_currency": "USD", "to_currency": "EUR"}),
        ):
            tool = case_named(name).tools[0]["function"]["name"]
            self.assertFalse(self.check(name, reply(calls=[(tool, args)]))[0], msg=name)

    def test_extensions_may_have_a_dot_but_not_miss_or_repeat_one(self):
        ok = {"query": "tokenizer", "extensions": [".py", "*.md"]}
        self.assertTrue(self.check("choose-search", reply(calls=[("search_files", ok)]))[0])
        for extensions in (["py"], ["py", "md", "cu"], ["py", "py"], ["py", 5]):
            r = reply(calls=[("search_files", {"query": "tokenizer", "extensions": extensions})])
            self.assertFalse(self.check("choose-search", r)[0], msg=extensions)

    def test_wrong_tool_undeclared_tool_and_wrong_count(self):
        args = {"ticker": "NVDA"}
        self.assertIn(
            "wanted get_stock_price", self.check("choose-stock", reply(calls=[("get_weather", {"city": "x"})]))[1]
        )
        self.assertIn("not declared", self.check("choose-stock", reply(calls=[("lookup_zip", {"zip": "1"})]))[1])
        self.assertIn(
            "2 tool calls, wanted 1", self.check("choose-stock", reply(calls=[("get_stock_price", args)] * 2))[1]
        )
        passed, detail = self.check("choose-stock", reply(content="NVDA is about 100."))
        self.assertFalse(passed)
        self.assertIn("0 tool calls", detail)

    def test_parallel_calls_in_any_order_but_not_the_same_call_twice(self):
        oslo, rome = ("get_weather", {"city": "Oslo"}), ("get_weather", {"city": "Rome"})
        self.assertTrue(self.check("parallel-two-cities", reply(calls=[oslo, rome]))[0])
        self.assertTrue(self.check("parallel-two-cities", reply(calls=[rome, oslo]))[0])
        self.assertFalse(self.check("parallel-two-cities", reply(calls=[rome, rome]))[0])
        self.assertFalse(self.check("parallel-two-cities", reply(calls=[rome]))[0])
        mixed = [("set_timer", {"minutes": 10}), ("get_stock_price", {"ticker": "AAPL"})]
        self.assertTrue(self.check("parallel-mixed-tools", reply(calls=mixed))[0])

    def test_finish_reason_and_call_ids_are_checked(self):
        r = tc.Reply("", reply(calls=[("get_weather", {"city": "Paris"})]).calls, "stop")
        self.assertIn("finish_reason", self.check("weather-basic", r)[1])
        twin = tc.Call("same", "get_weather", '{"city": "Oslo"}')
        twin2 = tc.Call("same", "get_weather", '{"city": "Rome"}')
        self.assertIn("ids repeat", self.check("parallel-two-cities", tc.Reply("", (twin, twin2), "tool_calls"))[1])
        self.assertIn("finish_reason", self.check("no-tool-math", reply(content="42", finish="length"))[1])


class ScoreTextTests(unittest.TestCase):
    def check(self, name, r):
        return tc.score_reply(case_named(name), r)

    def test_tool_choice_none_with_a_call_or_leaked_markup_fails(self):
        self.assertTrue(self.check("choice-none", reply(content="I cannot check."))[0])
        self.assertIn(
            "unwanted tool call", self.check("choice-none", reply(calls=[("get_weather", {"city": "Paris"})]))[1]
        )
        for leak in ("<tool_call>", "<function=get_weather>", "<parameter=city>"):
            self.assertIn("raw call markup", self.check("choice-none", reply(content=f"x {leak} y"))[1])
        self.assertIn("empty", self.check("choice-none", reply(content="  \n"))[1])

    def test_no_tool_answer_must_have_the_value(self):
        self.assertTrue(self.check("no-tool-math", reply(content="The answer is 42."))[0])
        self.assertIn("lacks", self.check("no-tool-math", reply(content="43"))[1])
        self.assertTrue(self.check("no-tool-greeting", reply(content="Hello!"))[0])

    def test_follow_up_needs_the_tool_result_values_and_no_new_call(self):
        self.assertTrue(self.check("follow-up-two-results", reply(content="AAPL 187.42, timer 7731"))[0])
        self.assertIn("['7731']", self.check("follow-up-two-results", reply(content="AAPL is 187.42"))[1])
        self.assertFalse(self.check("follow-up-one-result", reply(content="It is 14.5 degrees."))[0])
        again = reply(calls=[("get_weather", {"city": "Paris"})])
        self.assertIn("unwanted tool call", self.check("follow-up-one-result", again)[1])

    def test_reject_case_given_a_200_reply_fails(self):
        self.assertFalse(tc.score_reply(case_named("reject-choice-required"), reply(content="x"))[0])


class ScoreRejectTests(unittest.TestCase):
    def test_only_400_with_a_message_passes(self):
        good = json.dumps({"error": {"message": "tool_choice must be 'auto' or 'none'"}}).encode()
        self.assertTrue(tc.score_reject(400, good)[0])
        for status, body in (
            (200, good),
            (500, good),
            (400, b"<html>bad</html>"),
            (400, b"{}"),
            (400, b'{"error": "text"}'),
            (400, b'{"error": {"message": ""}}'),
            (400, b'{"error": {"message": 5}}'),
            (400, b""),
        ):
            self.assertFalse(tc.score_reject(status, body)[0], msg=(status, body))


class RunTests(Base):
    def test_perfect_model_passes_every_case_and_records_the_raw_exchange(self):
        fake = self.serve()
        code, rows = self.run_client(fake)
        self.assertEqual(code, 0)
        n = len(tc.make_cases())
        records, summary = rows[:-1], rows[-1]
        self.assertEqual((summary["jobs"], summary["run"], summary["passed"], summary["errors"]), (n, n, n, 0))
        self.assertEqual(sum(c for _, c in summary["groups"].values()), n)
        for r in records:
            self.assertIn("request", r)
            self.assertIn("response", r)
        unicode_row = next(r for r in records if r["case"] == "escape-unicode")
        self.assertEqual(json.loads(unicode_row["calls"][0]["arguments"])["text"], "Café ☕ à 5h — 你好")
        health = [b for b in fake.requests if "tools" not in b]
        self.assertGreater(len(health), 1)  # one start check and one after each accepted rejection

    def test_repeats_use_other_seeds_and_a_rejection_runs_once(self):
        fake = self.serve()
        code, rows = self.run_client(fake, ["--repeats", "3", "--seed", "10"])
        self.assertEqual(code, 0)
        weather = [r for r in rows[:-1] if r["case"] == "weather-basic"]
        self.assertEqual([(r["rep"], r["seed"]) for r in weather], [(0, 10), (1, 11), (2, 12)])
        self.assertEqual(len([r for r in rows[:-1] if r["case"] == "reject-choice-required"]), 1)

    def test_wrong_answers_are_failures_with_a_cause_not_errors(self):
        def lazy(case, body):
            if isinstance(case.expect, tc.Reject):
                return 400, {"error": {"message": "no"}}
            return 200, completion("I will not call anything.")

        code, rows = self.run_client(self.serve(behave=lazy))
        self.assertEqual(code, 1)
        summary = rows[-1]
        self.assertEqual(summary["errors"], 0)
        failed = {r["case"] for r in rows[:-1] if not r["passed"]}
        self.assertIn("weather-basic", failed)
        self.assertNotIn("choice-none", failed)
        self.assertNotIn("reject-choice-required", failed)

    def test_server_that_accepts_a_bad_request_fails_that_case(self):
        def accepts_all(case, body):
            return 200, completion("fine")

        _, rows = self.run_client(self.serve(behave=accepts_all))
        r = next(r for r in rows if r.get("case") == "reject-choice-required")
        self.assertFalse(r["passed"])
        self.assertIn("status 200, wanted 400", r["detail"])

    def test_server_that_dies_after_a_rejection_is_reported(self):
        fake = self.serve()
        self.assertTrue(self.run_rejection_only(fake)["passed"])
        fake.plain_status = 500
        out = self.run_rejection_only(fake)
        self.assertFalse(out["passed"])
        self.assertIn("plain request after the rejection", out["detail"])

    def run_rejection_only(self, fake):
        run = tc.Run(tc.HttpServer(fake.url), io.StringIO(), 1, 1)
        return run.run_case(case_named("reject-choice-required"), 0)

    def test_garbage_replies_are_failures_and_do_not_crash(self):
        garbage = [b"", b"<html>", b"data: {oops\n\n", b'{"choices": 5}', b"\xff\xfe"]
        for g in garbage:
            code, rows = self.run_client(self.serve(behave=lambda case, body, g=g: (200, g)))
            self.assertEqual(code, 1, msg=g)
            self.assertEqual(rows[-1]["passed"], len([r for r in rows[:-1] if r["passed"]]))

    def test_three_server_errors_in_a_row_stop_the_run(self):
        fake = self.serve(behave=lambda case, body: (500, {"error": {"message": "dead"}}))
        code, rows = self.run_client(fake)
        self.assertEqual(code, 1)
        self.assertEqual(rows[-2], {"stopped": "3 errors in a row"})
        self.assertEqual(rows[-1]["run"], 3)
        self.assertEqual(rows[-1]["errors"], 3)

    def test_streamed_reply_cut_before_done_is_a_failure(self):
        def cut(case, body):
            if isinstance(case.expect, tc.Reject) or not body.get("stream"):
                return Fake.perfect(case, body)
            return 200, sse(stream_chunks(PERFECT[case.case_id]), done=False)

        _, rows = self.run_client(self.serve(behave=cut))
        by_case = {r["case"]: r for r in rows[:-1]}
        self.assertFalse(by_case["stream-weather-basic"]["passed"])
        self.assertIn("without [DONE]", by_case["stream-weather-basic"]["detail"])
        self.assertTrue(by_case["weather-basic"]["passed"])


class MainTests(Base):
    def test_bad_arguments_give_exit_2_and_send_nothing(self):
        fake = self.serve()
        with tempfile.TemporaryDirectory() as tmp:
            for extra in (
                ["--repeats", "0"],
                ["--repeats", "51"],
                ["--seed", "-1"],
                ["--repeats", "x"],
                ["--seed", str(2**63)],
            ):
                self.assertEqual(tc.main([fake.url, str(Path(tmp) / "o"), *extra]), 2, msg=extra)
        self.assertEqual(fake.requests, [])
        for bad in ("localhost:8338", "https://h:1", "http://h", ""):
            self.assertEqual(tc.main([bad, "/nonexistent/o"]), 2, msg=bad)

    def test_no_server_and_sick_server_give_exit_2_and_no_output_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            sick = self.serve(plain_status=500)
            self.assertEqual(tc.main([sick.url, str(Path(tmp) / "a")]), 2)
            self.assertEqual(tc.main(["http://127.0.0.1:9", str(Path(tmp) / "b")]), 2)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_existing_output_folder_is_never_overwritten(self):
        fake = self.serve()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            out.mkdir()
            (out / "results.jsonl").write_text("keep")
            self.assertEqual(tc.main([fake.url, str(out)]), 2)
            self.assertEqual((out / "results.jsonl").read_text(), "keep")


if __name__ == "__main__":
    unittest.main()
