"""Tests of tools/soak_client.py against a fake HTTP server. No GPU, no model.

Run: python3 -I tests/test_soak_client.py
"""

import http.server
import importlib.util
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("soak_client", ROOT / "tools" / "soak_client.py")
sc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sc)

TEXT = "word " * 30_000  # 150,000 characters; the fake server rejects a prompt above 145,000
OVERFLOW_CHARS = 145_000


def answer(handler, status, payload):
    body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    handler.send_response(status)
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def completion(content="hello there friend ok yes", tool_calls=None):
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {"choices": [{"message": message}]}


def good_server(handler, path, body):
    """A server that follows the rules of the 15 checks."""
    if path != sc.CHAT_PATH:
        return answer(handler, 404, {"error": "path"})
    try:
        req = json.loads(body.decode("utf-8"))
    except ValueError:  # includes UnicodeDecodeError
        return answer(handler, 400, {"error": "invalid_json"})
    if not isinstance(req, dict) or not isinstance(req.get("messages"), list):
        return answer(handler, 400, {"error": "messages"})
    if not isinstance(req.get("temperature", 0.0), (int, float)):
        return answer(handler, 400, {"error": "temperature"})
    if not 0 < req.get("max_tokens", 1) <= 10**9 or not 0 <= req.get("seed", 0) < 2**64:
        return answer(handler, 400, {"error": "range"})
    if any(m.get("role") not in ("system", "user", "assistant", "tool") for m in req["messages"]):
        return answer(handler, 400, {"error": "role"})
    if sum(len(m.get("content", "")) for m in req["messages"]) > OVERFLOW_CHARS:
        return answer(handler, 400, {"error": "context_length_exceeded"})
    if req.get("stream"):
        handler.send_response(200)
        handler.send_header("Transfer-Encoding", "chunked")
        handler.end_headers()
        handler.wfile.write(b"5\r\ndata:\r\n")
        handler.wfile.flush()
        handler.connection.settimeout(2)
        try:
            while handler.connection.recv(1024):
                pass
        except OSError:
            pass
        handler.server.client_left.set()
        return None
    if req.get("tools"):
        return answer(handler, 200, completion(None, [{"id": "c", "type": "function"}]))
    return answer(handler, 200, completion())


class Fake:
    def __init__(self, behavior):
        self.behavior = behavior
        self.requests = []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                outer.requests.append((self.path, body))
                outer.behavior(self, self.path, body)

            def log_message(self, *args):
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.httpd.client_left = threading.Event()
        self.client_left = self.httpd.client_left
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class Base(unittest.TestCase):
    def serve(self, behavior=good_server):
        fake = Fake(behavior)
        self.addCleanup(fake.close)
        return fake

    def setUp(self):
        stdout, sys.stdout = sys.stdout, io.StringIO()  # Soak.log prints every record
        self.addCleanup(setattr, sys, "stdout", stdout)
        for name, value in (
            ("LEAVE_PREFILL_WAIT", 0.05),
            ("LEAVE_DECODE_WAIT", 0.05),
            ("STREAM_LEAVE_WAIT", (0.01, 0.02)),
        ):
            old = getattr(sc, name)
            setattr(sc, name, value)
            self.addCleanup(setattr, sc, name, old)

    def soak(self, fake, pid=None, vram=lambda: 15890):
        out = io.StringIO()
        s = sc.Soak(sc.Server(fake.url), TEXT, pid or os.getpid(), out, vram)
        s.records = lambda: [json.loads(line) for line in out.getvalue().splitlines()]
        return s


class ArgumentTests(unittest.TestCase):
    def test_minutes_must_be_a_finite_number_above_zero(self):
        for bad in ("0", "-1", "-0.0001", "nan", "inf", "-inf", "abc", ""):
            with self.assertRaises(ValueError, msg=bad):
                sc.parse_minutes(bad)
        self.assertEqual(sc.parse_minutes("0.5"), 0.5)

    def test_url_must_be_http_host_port(self):
        for bad in ("127.0.0.1:8338", "https://h:1", "http://h", "", "http://:80"):
            with self.assertRaises(ValueError, msg=bad):
                sc.Server(bad)

    def test_text_is_expanded_and_empty_text_is_refused(self):
        self.assertGreaterEqual(len(sc.expand_text("ab", 1000)), 1000)
        for bad in ("", "  \n"):
            with self.assertRaises(ValueError):
                sc.expand_text(bad)

    def test_dead_pid_is_refused(self):
        p = subprocess.Popen([sys.executable, "-c", "pass"])
        p.wait()
        with self.assertRaises(sc.ServerGone):
            sc.read_rss_mib(p.pid)
        with self.assertRaises(sc.ServerGone):
            sc.read_rss_mib(2**22 + 12345)
        self.assertGreater(sc.read_rss_mib(os.getpid()), 0)


class MainBoundaryTests(Base):
    """main() must refuse bad input before it sends one request."""

    def run_main(self, fake, pid=None, minutes="0.01", out=None, text_file=None):
        with tempfile.TemporaryDirectory() as d:
            text = text_file or os.path.join(d, "t.txt")
            if text_file is None:
                Path(text).write_text(TEXT)
            out = out or os.path.join(d, "o.jsonl")
            rc = sc.main([fake.url, str(pid or os.getpid()), minutes, out, text], vram_fn=lambda: 1)
            return rc, (Path(out).read_text() if os.path.exists(out) else None)

    def test_bad_arguments_give_2_and_no_request(self):
        fake = self.serve()
        for minutes in ("0", "-3", "nan"):
            self.assertEqual(self.run_main(fake, minutes=minutes)[0], 2)
        self.assertEqual(sc.main(["only-one-arg"]), 2)
        self.assertEqual(fake.requests, [])

    def test_dead_pid_gives_2_and_no_request(self):
        p = subprocess.Popen([sys.executable, "-c", "pass"])
        p.wait()
        fake = self.serve()
        self.assertEqual(self.run_main(fake, pid=p.pid)[0], 2)
        self.assertEqual(fake.requests, [])

    def test_output_path_not_writable_gives_2_and_no_request(self):
        fake = self.serve()
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(self.run_main(fake, out=os.path.join(d, "missing", "o.jsonl"))[0], 2)
            existing = os.path.join(d, "old.jsonl")
            Path(existing).write_text("old data\n")
            self.assertEqual(self.run_main(fake, out=existing)[0], 2)
            self.assertEqual(Path(existing).read_text(), "old data\n")  # never overwritten
            if os.geteuid() != 0:
                ro = os.path.join(d, "ro")
                os.mkdir(ro, 0o500)
                self.assertEqual(self.run_main(fake, out=os.path.join(ro, "o.jsonl"))[0], 2)
        self.assertEqual(fake.requests, [])

    def test_missing_or_empty_text_file_gives_2(self):
        fake = self.serve()
        self.assertEqual(self.run_main(fake, text_file="/nonexistent/text.txt")[0], 2)
        with tempfile.NamedTemporaryFile("w", suffix=".txt") as f:
            self.assertEqual(self.run_main(fake, text_file=f.name)[0], 2)
        self.assertEqual(fake.requests, [])

    def test_full_run_against_a_good_server_gives_0(self):
        fake = self.serve()
        rc, written = self.run_main(fake, minutes="0.02")
        self.assertEqual(rc, 0)
        records = [json.loads(line) for line in written.splitlines()]
        self.assertEqual(records[-1]["summary"], True)
        self.assertEqual(records[-1]["fails"], [])


class HealthTests(Base):
    def healthy_with(self, behavior):
        return sc.Server(self.serve(behavior).url).healthy()

    def test_odd_answers_are_not_healthy_and_do_not_raise(self):
        cases = {
            "empty 200": lambda h, p, b: answer(h, 200, b""),
            "not json": lambda h, p, b: answer(h, 200, b"<html>"),
            "invalid utf-8": lambda h, p, b: answer(h, 200, b'{"choices":[{"message":{"content":"\xff\xfe"}}]}'),
            "no choices": lambda h, p, b: answer(h, 200, {"choices": []}),
            "choices null": lambda h, p, b: answer(h, 200, {"choices": None}),
            "json list": lambda h, p, b: answer(h, 200, [1, 2]),
            "json null": lambda h, p, b: answer(h, 200, b"null"),
            "empty content": lambda h, p, b: answer(h, 200, completion("")),
            "null content": lambda h, p, b: answer(h, 200, completion(None)),
            "status 500": lambda h, p, b: answer(h, 500, completion()),
            "status 503 empty": lambda h, p, b: answer(h, 503, b""),
        }
        for name, behavior in cases.items():
            self.assertFalse(self.healthy_with(behavior), name)

    def test_good_answer_is_healthy(self):
        self.assertTrue(self.healthy_with(good_server))

    def test_nothing_listening_is_not_healthy(self):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        self.assertFalse(sc.Server(f"http://127.0.0.1:{port}").healthy())


class CutConnectionTests(Base):
    def test_body_shorter_than_content_length_raises_request_failed(self):
        def cut(h, p, b):
            h.send_response(200)
            h.send_header("Content-Length", "500")
            h.end_headers()
            h.wfile.write(b'{"choices"')
            h.close_connection = True

        server = sc.Server(self.serve(cut).url)
        with self.assertRaises(sc.RequestFailed):
            server.chat()
        self.assertFalse(server.healthy())

    def test_stream_closed_in_the_middle_of_a_chunk(self):
        def cut(h, p, b):
            h.send_response(200)
            h.send_header("Transfer-Encoding", "chunked")
            h.end_headers()
            h.wfile.write(b"ff\r\ndata: {")  # promises 255 bytes, sends 7, then closes
            h.wfile.flush()
            h.close_connection = True

        server = sc.Server(self.serve(cut).url)
        with self.assertRaises(sc.RequestFailed):
            server.request(sc.CHAT_PATH, b"{}")

    def test_error_status_with_cut_body_raises_request_failed(self):
        def cut(h, p, b):
            h.send_response(500)
            h.send_header("Content-Length", "500")
            h.end_headers()
            h.wfile.write(b"{")
            h.close_connection = True

        with self.assertRaises(sc.RequestFailed):
            sc.Server(self.serve(cut).url).request(sc.CHAT_PATH, b"{}")

    def test_connection_closed_with_no_answer(self):
        def drop(h, p, b):
            h.close_connection = True

        with self.assertRaises(sc.RequestFailed):
            sc.Server(self.serve(drop).url).request(sc.CHAT_PATH, b"{}")

    def test_timeout_raises_request_failed(self):
        def hang(h, p, b):
            time.sleep(0.5)

        with self.assertRaises(sc.RequestFailed):
            sc.Server(self.serve(hang).url).request(sc.CHAT_PATH, b"{}", timeout=0.1)

    def test_check_records_a_cut_answer_as_failed_and_goes_on(self):
        def drop(h, p, b):
            h.close_connection = True

        s = self.soak(self.serve(drop))
        s.expect("malformed JSON", 400, sc.CHAT_PATH, b"{")
        rec = s.records()[0]
        self.assertEqual((rec["status"], rec["ok"]), (None, False))
        self.assertEqual(s.fails, ["malformed JSON"])


class ChecksTests(Base):
    def test_good_server_passes_all_15_checks(self):
        fake = self.serve()
        s = self.soak(fake)
        s.run_checks()
        records = s.records()
        self.assertEqual(len(records), 15)
        self.assertEqual(s.fails, [])
        self.assertEqual([r["want"] for r in records[:13]], [400] * 12 + [404])
        self.assertTrue(fake.client_left.is_set())

    def test_invalid_utf8_check_wants_400_not_200(self):
        def lenient(h, p, b):  # a server that accepts bad bytes with 200
            if b.startswith(b'{"messages":[{"role":"user","content":"\xff'):
                return answer(h, 200, completion())
            return good_server(h, p, b)

        s = self.soak(self.serve(lenient))
        s.run_checks()
        self.assertEqual(s.fails, ["invalid UTF-8 in content"])
        rec = next(r for r in s.records() if r["check"] == "invalid UTF-8 in content")
        self.assertEqual((rec["status"], rec["want"], rec["ok"]), (200, 400, False))

    def test_non_200_where_200_is_wanted_fails(self):
        s = self.soak(self.serve(lambda h, p, b: answer(h, 400, {"error": "x"})))
        s.expect("wants 200", 200, sc.CHAT_PATH, b"{}")
        self.assertEqual(s.fails, ["wants 200"])

    def test_right_status_but_server_unhealthy_afterwards_fails(self):
        calls = []

        def breaks(h, p, b):
            calls.append(b)
            if b"not json" in b:
                return answer(h, 400, {})
            return answer(h, 500, {})  # the health request fails

        s = self.soak(self.serve(breaks))
        s.expect("malformed JSON", 400, sc.CHAT_PATH, b"not json")
        self.assertFalse(s.records()[0]["ok"])
        self.assertEqual(s.records()[0]["status"], 400)

    def test_seed_just_below_2_pow_64_is_not_the_checked_value(self):
        s = self.soak(self.serve())
        s.expect_chat("seed max", 200, {"seed": 2**64 - 1})
        s.expect_chat("seed 2^64", 400, {"seed": 2**64})
        self.assertEqual(s.fails, [])

    def test_leave_check_fails_when_the_server_is_gone(self):
        fake = self.serve()
        s = self.soak(fake)
        fake.close()
        s.check_leave("leave during decode", sc.stream_body("x", 5), 0.01)
        self.assertEqual(s.fails, ["leave during decode"])
        self.assertFalse(s.records()[0]["ok"])

    def test_leave_check_fails_when_next_request_fails(self):
        def stuck(h, p, b):
            if json.loads(b).get("stream"):
                time.sleep(0.2)
                return None
            return answer(h, 500, {})

        s = self.soak(self.serve(stuck))
        s.check_leave("leave during decode", sc.stream_body("x", 5), 0.01)
        self.assertEqual(s.fails, ["leave during decode"])


class LeaveEarlyTests(Base):
    def test_server_sees_the_socket_close_before_it_answers(self):
        fake = self.serve()
        started = time.monotonic()
        sc.Server(fake.url).leave_early(sc.stream_body("hi", 10), 0.05)
        self.assertLess(time.monotonic() - started, 2)
        self.assertTrue(fake.client_left.wait(3))

    def test_refused_connection_raises_request_failed(self):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        with self.assertRaises(sc.RequestFailed):
            sc.Server(f"http://127.0.0.1:{port}").leave_early(b"{}", 0.01)


class SoakLoopTests(Base):
    def test_records_have_the_fields_of_docs_data_soak_jsonl(self):
        s = self.soak(self.serve())
        s.run_soak(0.03)
        records = s.records()
        steps, summary = records[:-1], records[-1]
        self.assertGreater(len(steps), 3)
        for r in steps:
            self.assertEqual(set(r), {"n", "kind", "seconds", "error", "vram_mib", "rss_mib"})
            self.assertIsNone(r["error"], r)
            self.assertEqual(r["vram_mib"], 15890)
        self.assertEqual([r["n"] for r in steps], list(range(len(steps))))
        self.assertEqual(set(summary), {"summary", "requests", "fails", "vram_first_last", "rss_first_last"})
        self.assertEqual(summary["requests"], len(steps))
        self.assertEqual(summary["fails"], [])
        self.assertTrue({"short", "tool"} <= {r["kind"] for r in steps} or len(steps) < 10)

    def test_same_seed_gives_the_same_kinds(self):
        def kinds():
            s = self.soak(self.serve())
            return [s.step(i)[0] for i in range(12)]

        self.assertEqual(kinds(), kinds())

    def test_tool_request_without_a_tool_call_is_an_error(self):
        def no_tool(h, p, b):
            return answer(h, 200, completion("no tool"))

        s = self.soak(self.serve(no_tool))
        s.rng.choice = lambda options: "tool"
        _, err = s.step(0)
        self.assertIn("no tool call", err)

    def test_status_500_and_cut_answers_are_errors_not_crashes(self):
        for behavior in (lambda h, p, b: answer(h, 500, {}), lambda h, p, b: setattr(h, "close_connection", True)):
            s = self.soak(self.serve(behavior))
            for kind in ("short", "long", "tool", "concurrent"):
                s.rng.choice = lambda options, k=kind: k
                _, err = s.step(0)
                self.assertTrue(err, kind)

    def test_concurrent_group_reports_each_failed_request(self):
        s = self.soak(self.serve(lambda h, p, b: answer(h, 503, {})))
        s.rng.choice = lambda options: "concurrent"
        _, err = s.step(0)
        self.assertEqual(err, [503] * 4)

    def test_dead_server_stops_after_10_errors_in_a_row(self):
        fake = self.serve()
        s = self.soak(fake)
        fake.close()
        s.rng.choice = lambda options: "short"
        s.run_soak(5)  # five minutes, but it must stop at once
        records = s.records()
        self.assertEqual(len(records), sc.MAX_CONSECUTIVE_ERRORS + 1)
        self.assertIn("stopped after 10 errors in a row", s.fails)

    def test_server_process_dying_stops_the_soak(self):
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        self.addCleanup(p.kill)
        s = self.soak(self.serve(), pid=p.pid)
        steps = []

        def vram():
            steps.append(1)
            if len(steps) == 3:
                p.kill()
                p.wait()
            return 1

        s.vram_fn = vram
        s.run_soak(5)
        last_step, summary = s.records()[-2:]
        self.assertIn("no VmRSS", last_step["error"])
        self.assertIsNone(last_step["rss_mib"])
        self.assertTrue(any("gone" in f for f in s.fails))
        self.assertEqual(summary["rss_first_last"][1], None)


if __name__ == "__main__":
    unittest.main()
