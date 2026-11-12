"""Tests of tools/longctx_client.py against a fake HTTP server. No GPU, no model.

Run: python3 -I tests/test_longctx_client.py
"""

import http.server
import importlib.util
import io
import json
import re
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("longctx_client", ROOT / "tools" / "longctx_client.py")
lc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lc)

LINE = "The river bends near the old mill and the road follows it for a mile.\n"
TEXT = "".join(f"{i:05d} {LINE}" for i in range(2000))  # about 150,000 characters
CHARS_PER_TOKEN = 5.0  # the fake tokenizer
CONTEXT = 262_144


def asked_codes(content):
    """What a perfect model does: read the question, find each asked key in the text, return its code."""
    question = content.rsplit("\n\n", 1)[1]
    keys = re.findall(r"the ([a-z]+ [a-z]+)[?;]", question) if "codes for" in question else None
    if keys is None:
        keys = re.findall(r"for the ([a-z]+ [a-z]+)\?", question)
    found = {k: re.search(rf"The access code for the {k} is ([A-Z0-9-]+)\.", content).group(1) for k in keys}
    return keys, found


def perfect(content):
    keys, found = asked_codes(content)
    if len(keys) == 1:
        return found[keys[0]]
    return "\n".join(f"the {k}: {found[k]}" for k in keys)


class Fake:
    def __init__(self, reply=perfect, models=None, status=200, raw=None):
        self.requests = []
        self.reply, self.status, self.raw = reply, status, raw
        self.models = models if models is not None else {"data": [{"max_model_len": CONTEXT}]}
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def send(self, status, body):
                data = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self.send(200, outer.models)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(body)
                if outer.raw is not None:
                    return self.send(outer.status, outer.raw)
                if outer.status != 200:
                    return self.send(outer.status, {"error": "boom"})
                content = body["messages"][0]["content"]
                answer = outer.reply(content)
                tokens = int(len(content) / CHARS_PER_TOKEN)
                self.send(
                    200,
                    {
                        "choices": [{"message": {"content": answer}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": tokens},
                    },
                )

            def log_message(self, *args):
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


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
        text_file = Path(tmp.name) / "text.txt"
        text_file.write_text(TEXT)
        out_dir = Path(tmp.name) / "out"
        code = lc.main([fake.url, str(out_dir), str(text_file), "--lengths", "1000", *extra])
        results = out_dir / "results.jsonl"
        rows = [json.loads(line) for line in results.read_text().splitlines()] if results.exists() else []
        return code, rows


class ArgumentTests(unittest.TestCase):
    def test_int_list_refuses_malformed_input(self):
        for bad in ("", ",", "1,,2", "a", "1.5", "-1", " ", "1 2", "5,5", "101", "٣"):
            with self.assertRaises(ValueError, msg=repr(bad)):
                lc.parse_int_list(bad, "--depths", 0, 100)

    def test_int_list_accepts_boundaries_and_spaces(self):
        self.assertEqual(lc.parse_int_list("0, 100,50", "--depths", 0, 100), (0, 100, 50))

    def test_url_must_be_http_host_port(self):
        for bad in ("localhost:8338", "https://h:1", "http://h", "", "ftp://h:1"):
            with self.assertRaises(ValueError, msg=bad):
                lc.Server(bad)

    def test_cases_have_distinct_ids_and_the_three_kinds(self):
        cases = lc.make_cases((32_000, 128_000), (0, 50, 100))
        self.assertEqual(len({c.case_id for c in cases}), len(cases))
        self.assertEqual(len(cases), 2 * (3 + 2))
        self.assertEqual({c.kind for c in cases}, set(lc.KINDS))


class PromptTests(unittest.TestCase):
    def build(self, kind="single", depth=50, chars=60_000, seed=1, text=TEXT):
        case = lc.Case(f"t-{kind}-{depth}", 1000, kind, depth if kind != "multi" else None)
        return lc.build_prompt(case, text, chars, seed)

    def test_needle_is_at_its_depth_for_boundary_depths(self):
        for depth in (0, 1, 25, 50, 99, 100):
            p = self.build(depth=depth)
            needle = p.asked[0]
            body = p.content.split("\n\n", 1)[1].rsplit("\n\n", 1)[0]
            pos = body.index(needle.sentence)
            self.assertLessEqual(abs(pos / len(body) - depth / 100), 0.03, msg=depth)
            if depth == 0:
                self.assertTrue(body.startswith(needle.sentence))
            if depth == 100:
                self.assertTrue(body.endswith(needle.sentence + "\n"))
            self.assertEqual(body.count(needle.sentence), 1)
            self.assertTrue(body.startswith(needle.sentence) or body[pos - 1] == "\n")  # own line

    def test_value_is_not_in_the_text_and_has_a_fixed_shape(self):
        p = self.build()
        for n in p.needles:
            self.assertRegex(n.value, r"^[A-Z0-9]{4}-[A-Z0-9]{4}-[A-Z0-9]{4}$")
            self.assertEqual(p.content.count(n.value), 1)
            self.assertFalse(set(n.value) & set("01ILO"))

    def test_same_seed_same_prompt_other_seed_other_prompt(self):
        self.assertEqual(self.build(seed=1), self.build(seed=1))
        self.assertNotEqual(self.build(seed=1).content, self.build(seed=2).content)
        self.assertNotEqual(self.build(seed=1).asked[0].value, self.build(seed=2).asked[0].value)

    def test_every_case_starts_differently_so_the_prefix_is_never_reused(self):
        heads = {self.build(depth=d).content[:80] for d in (0, 25, 50)}
        self.assertEqual(len(heads), 3)

    def test_distractor_case_asks_the_middle_needle_with_similar_keys(self):
        p = self.build(kind="distractor")
        self.assertEqual(len(p.needles), 3)
        self.assertEqual(p.asked, (p.needles[1],))
        self.assertEqual({n.key.split()[0] for n in p.needles}, {p.asked[0].key.split()[0]})
        self.assertEqual(len({n.key for n in p.needles}), 3)

    def test_multi_case_asks_three_needles_at_25_50_75(self):
        p = self.build(kind="multi")
        self.assertEqual([n.depth for n in p.asked], [25, 50, 75])
        self.assertEqual(len({n.key for n in p.needles}), 3)
        self.assertEqual(p.asked, p.needles)

    def test_text_shorter_than_the_prompt_is_refused(self):
        with self.assertRaises(ValueError):
            self.build(chars=len(TEXT) + 1)

    def test_text_equal_to_the_prompt_length_works(self):
        self.assertIn(self.build(chars=len(TEXT)).asked[0].value, self.build(chars=len(TEXT)).content)

    def test_text_without_newlines_still_takes_a_needle(self):
        flat = "word " * 20_000
        for depth in (0, 50, 100):
            p = self.build(depth=depth, chars=50_000, text=flat)
            self.assertIn(p.asked[0].sentence, p.content)

    def test_unknown_kind_and_bad_depth_are_refused(self):
        with self.assertRaises(ValueError):
            lc.build_prompt(lc.Case("x", 1000, "weird", 5), TEXT, 1000, 1)
        with self.assertRaises(ValueError):
            lc.insert_at_depth("abc", "S.", 101)
        with self.assertRaises(ValueError):
            lc.insert_at_depth("abc", "S.", -1)

    def test_a_value_in_the_text_is_not_used(self):
        # A text full of code-shaped strings: the client must still give a value that is not in the text.
        crowded = " ".join(lc.random_code(__import__("random").Random(i)) for i in range(5000))
        p = self.build(chars=40_000, text=crowded)
        self.assertEqual(p.content.count(p.asked[0].value), 1)


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.single = lc.Prompt(
            "", (lc.Needle("amber harbor", "AAAA-BBBB-CCCC", 50),), (lc.Needle("amber harbor", "AAAA-BBBB-CCCC", 50),)
        )
        a, b, c = (
            lc.Needle(f"amber {n}", v, 50)
            for n, v in (("harbor", "AAAA-BBBB-CCCC"), ("vault", "DDDD-EEEE-FFFF"), ("tower", "GGGG-HHHH-JJJJ"))
        )
        self.distractor = lc.Prompt("", (a, b, c), (b,))
        self.multi = lc.Prompt("", (a, b, c), (a, b, c))

    def test_exact_answers_with_markup_pass(self):
        for ok in (
            "AAAA-BBBB-CCCC",
            "  AAAA-BBBB-CCCC\n",
            "`AAAA-BBBB-CCCC`",
            "**AAAA-BBBB-CCCC**",
            '"AAAA-BBBB-CCCC".',
            "AAAA-BBBB-CCCC.",
        ):
            self.assertTrue(lc.score(self.single, ok)[0], msg=ok)

    def test_near_misses_fail(self):
        for bad in (
            "AAAA-BBBB-CCCD",  # one character wrong
            "aaaa-bbbb-cccc",  # case
            "AAAA-BBBB-CCC",  # cut
            "AAAABBBBCCCC",
            "AAAA-BBBB-CCCC-",
            "The code is AAAA-BBBB-CCCC",  # extra words: contains, not exact
            "AAAA-BBBB-CCCC AAAA-BBBB-CCCC",
            "",
            "   ",
            "I do not know",
        ):
            self.assertFalse(lc.score(self.single, bad)[0], msg=bad)

    def test_non_string_answer_fails_without_raising(self):
        for bad in (None, 5, ["AAAA-BBBB-CCCC"]):
            self.assertFalse(lc.score(self.single, bad)[0])

    def test_distractor_value_fails_even_with_the_right_value(self):
        self.assertTrue(lc.score(self.distractor, "DDDD-EEEE-FFFF")[0])
        ok, detail = lc.score(self.distractor, "AAAA-BBBB-CCCC")
        self.assertFalse(ok)
        self.assertIn("distractor", detail)
        self.assertFalse(lc.score(self.distractor, "DDDD-EEEE-FFFF\nAAAA-BBBB-CCCC")[0])

    def test_multi_needs_every_value_and_no_extra_line(self):
        good = "the amber harbor: AAAA-BBBB-CCCC\nthe amber vault: DDDD-EEEE-FFFF\nthe amber tower: GGGG-HHHH-JJJJ"
        self.assertTrue(lc.score(self.multi, good)[0])
        self.assertTrue(lc.score(self.multi, good.replace("the ", "").replace("amber", "AMBER"))[0])
        self.assertFalse(lc.score(self.multi, good.replace("GGGG", "GGGX"))[0])
        self.assertFalse(lc.score(self.multi, "\n".join(good.splitlines()[:2]))[0])
        self.assertFalse(lc.score(self.multi, good + "\nthe amber cellar: ZZZZ-ZZZZ-ZZZZ")[0])
        self.assertFalse(lc.score(self.multi, "no colon at all")[0])

    def test_multi_accepts_key_without_the_and_with_markup(self):
        ok = "- **amber harbor**: `AAAA-BBBB-CCCC`\namber vault: DDDD-EEEE-FFFF\nthe amber tower: GGGG-HHHH-JJJJ."
        self.assertTrue(lc.score(self.multi, ok.replace("- ", ""))[0])


class ParseAnswerTests(unittest.TestCase):
    def test_good_answer(self):
        body = json.dumps(
            {"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 7}}
        )
        self.assertEqual(lc.parse_answer(200, body.encode()), ("x", "stop", 7, None))

    def test_null_content_is_an_empty_answer_not_an_error(self):
        body = json.dumps({"choices": [{"message": {"content": None}}], "usage": {"prompt_tokens": 7}})
        self.assertEqual(lc.parse_answer(200, body.encode())[0], "")

    def test_odd_bodies_are_errors_not_exceptions(self):
        usage = {"prompt_tokens": 1}
        bodies = [
            b"",
            b"not json",
            b"[]",
            b"null",
            b'{"choices": []}',
            b'{"choices": [{}], "usage": {"prompt_tokens": 1}}',
            json.dumps({"choices": [{"message": {"content": 5}}], "usage": usage}).encode(),
            json.dumps({"choices": [{"message": {"content": "x"}}]}).encode(),
            json.dumps({"choices": [{"message": {"content": "x"}}], "usage": {"prompt_tokens": "7"}}).encode(),
            json.dumps({"choices": [{"message": {"content": "x"}}], "usage": {"prompt_tokens": True}}).encode(),
        ]
        for body in bodies:
            content, _, _, error = lc.parse_answer(200, body)
            self.assertIsNone(content, msg=body)
            self.assertTrue(error, msg=body)

    def test_error_status_is_an_error(self):
        self.assertIn("HTTP 400", lc.parse_answer(400, b'{"error":"x"}')[3])


class MainTests(Base):
    def test_good_server_passes_every_case_and_writes_the_record(self):
        fake = self.serve()
        code, rows = self.run_client(fake, ["--depths", "0,50,100"])
        self.assertEqual(code, 0)
        cases, summary = rows[:-1], rows[-1]
        self.assertEqual([r["kind"] for r in cases], ["single"] * 3 + ["distractor", "multi"])
        self.assertTrue(all(r["passed"] for r in cases))
        self.assertEqual(summary, {"summary": True, "cases": 5, "run": 5, "passed": 5, "errors": 0})
        for r in cases:
            self.assertEqual(len(r["prompt_sha256"]), 64)
            self.assertGreater(r["prompt_tokens"], 0)
        body = fake.requests[0]
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        for key, value in lc.INSTRUCT_SAMPLING.items():
            self.assertEqual(body[key], value)
        self.assertEqual(len({r["prompt_sha256"] for r in cases}), 5)

    def test_wrong_answers_give_exit_1_and_name_the_cause(self):
        code, rows = self.run_client(self.serve(reply=lambda c: "NOPE-NOPE-NOPE"), ["--depths", "50"])
        self.assertEqual(code, 1)
        self.assertEqual(rows[-1]["passed"], 0)
        self.assertEqual(rows[0]["detail"], "value not in answer")
        self.assertEqual(rows[0]["errors"] if "errors" in rows[0] else 0, 0)

    def test_chars_per_token_follows_the_measured_ratio(self):
        fake = self.serve()
        self.run_client(fake, ["--depths", "0,50"])
        sizes = [len(r["messages"][0]["content"]) for r in fake.requests]
        self.assertAlmostEqual(sizes[0], 1000 * lc.INITIAL_CHARS_PER_TOKEN, delta=500)
        self.assertAlmostEqual(sizes[1], 1000 * CHARS_PER_TOKEN, delta=500)  # after the first answer

    def test_server_errors_are_results_and_three_in_a_row_stop_the_run(self):
        code, rows = self.run_client(self.serve(status=500), ["--depths", "0,25,50,75,100"])
        self.assertEqual(code, 1)
        self.assertEqual([("error" in r) for r in rows[:3]], [True] * 3)
        self.assertIn("stopped", rows[3])
        self.assertEqual(rows[-1]["run"], 3)
        self.assertEqual(rows[-1]["cases"], 7)

    def test_garbage_body_with_status_200_is_an_error_result(self):
        code, rows = self.run_client(self.serve(raw=b"<html>"), ["--depths", "50"])
        self.assertEqual(code, 1)
        self.assertIn("malformed answer", rows[0]["error"])

    def test_one_error_between_good_answers_does_not_stop_the_run(self):
        calls = []

        def flaky(content):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("handler fails")  # the fake closes the connection
            return perfect(content)

        code, rows = self.run_client(self.serve(reply=flaky), ["--depths", "0,50,100"])
        self.assertEqual(code, 1)
        self.assertEqual(rows[-1]["run"], 5)
        self.assertEqual(sum("error" in r for r in rows[:-1]), 1)

    def test_nothing_listening_gives_2_and_no_output(self):
        fake = self.serve()
        fake.close()
        with tempfile.TemporaryDirectory() as tmp:
            text = Path(tmp) / "t.txt"
            text.write_text(TEXT)
            self.assertEqual(lc.main([fake.url, str(Path(tmp) / "out"), str(text)]), 2)
            self.assertFalse((Path(tmp) / "out").exists())

    def test_bad_arguments_give_2_and_no_request(self):
        fake = self.serve()
        for extra in (
            ["--lengths", "abc"],
            ["--lengths", "999"],
            ["--depths", "101"],
            ["--depths", ""],
            ["--seed", "-1"],
            ["--seed", "x"],
        ):
            code, rows = self.run_client(fake, extra)
            self.assertEqual(code, 2, msg=extra)
            self.assertEqual(rows, [])
        self.assertEqual(fake.requests, [])

    def test_length_that_does_not_fit_the_server_context_gives_2(self):
        fake = self.serve(models={"data": [{"max_model_len": 4096}]})
        code, _ = self.run_client(fake, ["--lengths", "5000"])
        self.assertEqual(code, 2)
        self.assertEqual(fake.requests, [])

    def test_bad_models_answer_gives_2(self):
        for models in (
            {},
            {"data": []},
            {"data": [{"max_model_len": "x"}]},
            {"data": [{"max_model_len": 0}]},
            {"data": [{"max_model_len": True}]},
        ):
            code, _ = self.run_client(self.serve(models=models))
            self.assertEqual(code, 2, msg=models)

    def test_existing_output_dir_is_never_overwritten(self):
        fake = self.serve()
        with tempfile.TemporaryDirectory() as tmp:
            text = Path(tmp) / "t.txt"
            text.write_text(TEXT)
            out = Path(tmp) / "out"
            out.mkdir()
            (out / "results.jsonl").write_text("keep")
            self.assertEqual(lc.main([fake.url, str(out), str(text), "--lengths", "1000"]), 2)
            self.assertEqual((out / "results.jsonl").read_text(), "keep")

    def test_missing_empty_or_too_short_text_file(self):
        fake = self.serve()
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp) / "e.txt"
            empty.write_text("  \n")
            for name in (str(Path(tmp) / "missing.txt"), str(empty)):
                self.assertEqual(lc.main([fake.url, str(Path(tmp) / "o"), name]), 2, msg=name)
        # A text that is too short for the prompt is a result for each case, not a crash.
        short = Path(tempfile.mkdtemp()) / "s.txt"
        short.write_text("tiny text\n")
        out = Path(tempfile.mkdtemp()) / "o"
        code = lc.main([fake.url, str(out), str(short), "--lengths", "1000", "--depths", "50"])
        self.assertEqual(code, 1)
        first = json.loads((out / "results.jsonl").read_text().splitlines()[0])
        self.assertIn("the text has", first["error"])
        self.assertEqual(fake.requests, [])


if __name__ == "__main__":
    unittest.main()
