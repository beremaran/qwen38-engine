"""Robustness and soak client for qwen38_server. Python standard library only.

usage: python3 -I tools/soak_client.py URL SERVER_PID MINUTES OUT.jsonl TEXT_FILE

Part 1: 15 input checks. Each must give the stated HTTP status and leave the server healthy.
Part 2: MINUTES of mixed traffic (short chat, long prompts, tool calls, streams that the client
leaves early, groups of 4 concurrent requests). One record per step with the server RSS and the
GPU memory.

TEXT_FILE is any plain text (for example wikitext-2 raw). It is repeated until it is long enough
for a prompt over the context limit. OUT.jsonl must not exist; the client never overwrites data.
Exit code: 0 all checks and requests as wanted, 1 some failed, 2 bad arguments or the server
process is gone.
"""

import argparse
import http.client
import json
import math
import random
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

CHAT_PATH = "/v1/chat/completions"
MIN_TEXT_CHARS = 2_400_000  # about 600k tokens: over the 262,141-token prompt limit
MAX_CONSECUTIVE_ERRORS = 10  # a dead server must not fill the file with errors
LEAVE_PREFILL_WAIT = 5.0  # seconds a client waits before it leaves during prefill
LEAVE_DECODE_WAIT = 3.0
STREAM_LEAVE_WAIT = (0.5, 4.0)  # range of the wait in the "client leaves early" soak kind
NO_THINKING = {"enable_thinking": False}
TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run a shell command",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
    },
}


class RequestFailed(Exception):
    """No complete HTTP answer: connection refused or reset, timeout, or a cut body."""


class ServerGone(Exception):
    """The server process does not exist any more."""


def parse_minutes(text):
    try:
        minutes = float(text)
    except ValueError:
        raise ValueError(f"MINUTES is not a number: {text!r}") from None
    if not math.isfinite(minutes) or minutes <= 0:
        raise ValueError(f"MINUTES must be a finite number above 0, got {text!r}")
    return minutes


def expand_text(text, min_chars=MIN_TEXT_CHARS):
    if not text.strip():
        raise ValueError("the text file is empty")
    return text * (min_chars // len(text) + 1)


def read_rss_mib(pid):
    try:
        with open(f"/proc/{pid}/status", encoding="ascii", errors="replace") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) // 1024
    except (FileNotFoundError, ProcessLookupError):
        pass
    raise ServerGone(f"process {pid} has no VmRSS (gone, or a zombie)")


def read_vram_mib():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return int(out.strip().splitlines()[0])


class Server:
    def __init__(self, url):
        parts = urlsplit(url)
        if parts.scheme != "http" or not parts.hostname or parts.port is None:
            raise ValueError(f"URL must look like http://host:port, got {url!r}")
        self.url, self.host, self.port = f"http://{parts.hostname}:{parts.port}", parts.hostname, parts.port

    def post(self, path, body, timeout=7200):
        """Returns (status, body bytes). Raises RequestFailed when there is no complete answer."""
        request = urllib.request.Request(self.url + path, body, {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as e:
            try:
                return e.code, e.read()
            except (OSError, http.client.HTTPException) as cut:
                raise RequestFailed(f"status {e.code}, body cut: {cut!r}") from cut
            finally:
                e.close()
        except (OSError, http.client.HTTPException) as e:  # URLError, timeout, reset, IncompleteRead
            raise RequestFailed(repr(e)) from e

    def chat(self, extra=None, timeout=7200):
        body = {
            "model": "x",
            "messages": [{"role": "user", "content": "Say hello in five words."}],
            "max_tokens": 64,
            "chat_template_kwargs": NO_THINKING,
        }
        body.update(extra or {})
        return self.post(CHAT_PATH, json.dumps(body).encode(), timeout)

    def healthy(self):
        """True when a plain request gives 200 and a non-empty answer. Any odd answer is False."""
        try:
            status, body = self.chat()
            return status == 200 and bool(json.loads(body)["choices"][0]["message"]["content"])
        except (RequestFailed, ValueError, KeyError, IndexError, TypeError, AttributeError):
            return False

    def leave_early(self, body, wait):
        """Send a streaming request, wait, then close the socket without reading."""
        try:
            sock = socket.create_connection((self.host, self.port), timeout=10)
        except OSError as e:
            raise RequestFailed(repr(e)) from e
        try:
            head = (
                f"POST {CHAT_PATH} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\n\r\n"
            )
            sock.sendall(head.encode() + body)
            time.sleep(wait)
        except OSError as e:
            raise RequestFailed(repr(e)) from e
        finally:
            sock.close()


def stream_body(content, max_tokens):
    return json.dumps(
        {
            "model": "x",
            "stream": True,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": content}],
            "chat_template_kwargs": NO_THINKING,
        }
    ).encode()


class Soak:
    def __init__(self, server, text, pid, out, vram_fn=read_vram_mib, seed=5):
        self.server, self.text, self.pid, self.out, self.vram_fn = server, text, pid, out, vram_fn
        self.rng = random.Random(seed)
        self.fails = []

    def log(self, record):
        line = json.dumps(record)
        print(line, flush=True)
        self.out.write(line + "\n")
        self.out.flush()

    def mem(self):
        return self.vram_fn(), read_rss_mib(self.pid)

    def expect(self, name, want, path, body):
        try:
            status, answer = self.server.post(path, body)
        except RequestFailed as e:
            status, answer = None, repr(e).encode()
        ok = status == want and self.server.healthy()
        self.log(
            {
                "check": name,
                "status": status,
                "want": want,
                "ok": bool(ok),
                "body": answer[:160].decode(errors="replace"),
            }
        )
        if not ok:
            self.fails.append(name)

    def expect_chat(self, name, want, extra):
        body = {
            "model": "x",
            "messages": [{"role": "user", "content": "Say hello in five words."}],
            "max_tokens": 64,
            "chat_template_kwargs": NO_THINKING,
        }
        body.update(extra)
        self.expect(name, want, CHAT_PATH, json.dumps(body).encode())

    def run_checks(self):
        too_long = [{"role": "user", "content": self.text}]
        raw = self.expect
        raw("malformed JSON", 400, CHAT_PATH, b"{not json")
        raw("JSON array body", 400, CHAT_PATH, b"[1,2]")
        raw("empty body", 400, CHAT_PATH, b"")
        # A JSON body must be valid UTF-8, so the server must reject these bytes.
        raw(
            "invalid UTF-8 in content",
            400,
            CHAT_PATH,
            b'{"messages":[{"role":"user","content":"\xff\xfe"}],"max_tokens":8}',
        )
        self.expect_chat("messages wrong type", 400, {"messages": "hi"})
        self.expect_chat("temperature wrong type", 400, {"temperature": "hot"})
        self.expect_chat("max_tokens negative", 400, {"max_tokens": -5})
        self.expect_chat("max_tokens huge", 400, {"max_tokens": 10**12})
        # A seed must be an integer in [0, 2^64): commit d5fecfa. Builds before it gave 200.
        self.expect_chat("seed huge", 400, {"seed": 2**70})
        self.expect_chat("unknown role", 400, {"messages": [{"role": "robot", "content": "x"}]})
        self.expect_chat("context overflow (about 600k tokens)", 400, {"messages": too_long})
        self.expect_chat("context overflow, streaming", 400, {"stream": True, "messages": too_long})
        raw("unknown path", 404, "/v1/nothing", b"{}")
        for name, content, wait in (
            ("leave during 100k prefill", self.text[:425_000], LEAVE_PREFILL_WAIT),
            ("leave during decode", "Write a long story.", LEAVE_DECODE_WAIT),
        ):
            self.check_leave(name, stream_body(content, 2000), wait)

    def check_leave(self, name, body, wait):
        try:
            self.server.leave_early(body, wait)
        except RequestFailed:
            self.log({"check": name, "ok": False, "next_request_seconds": None})
            self.fails.append(name)
            return
        t0 = time.monotonic()
        ok = self.server.healthy()
        seconds = time.monotonic() - t0
        self.log({"check": name, "ok": bool(ok), "next_request_seconds": round(seconds, 1)})
        if not ok or seconds > 60:
            self.fails.append(name)

    def step(self, n):
        """One soak step. Returns (kind, error or None). Never raises RequestFailed."""
        rng, chat = self.rng, self.server.chat
        kind = rng.choice(["short", "short", "long", "tool", "stream_leave", "concurrent"])
        try:
            if kind == "short":
                content = f"Request {n}: name a prime above {rng.randrange(1000)}."
                s, _ = chat(
                    {
                        "messages": [{"role": "user", "content": content}],
                        "max_tokens": 200,
                        "chat_template_kwargs": {"enable_thinking": rng.random() < 0.5},
                    }
                )
                err = None if s == 200 else s
            elif kind == "long":
                off = rng.randrange(0, 900_000)
                content = f"Run {n}.\n" + self.text[off : off + 140_000] + "\nSummarize in one sentence."
                s, _ = chat({"messages": [{"role": "user", "content": content}], "max_tokens": 100})
                err = None if s == 200 else s
            elif kind == "tool":
                s, b = chat(
                    {
                        "messages": [{"role": "user", "content": f"List the files in /tmp ({n})."}],
                        "tools": [TOOL],
                        "max_tokens": 300,
                    }
                )
                err = (
                    None
                    if s == 200 and json.loads(b)["choices"][0]["message"].get("tool_calls")
                    else f"{s} no tool call"
                )
            elif kind == "stream_leave":
                self.server.leave_early(stream_body("Count to 300.", 500), rng.uniform(*STREAM_LEAVE_WAIT))
                err = None
            else:
                results = []

                def one(i):
                    try:
                        results.append(chat({"messages": [{"role": "user", "content": f"c{n}-{i}: say ok"}]})[0])
                    except RequestFailed as e:
                        results.append(repr(e))

                threads = [threading.Thread(target=one, args=(i,)) for i in range(4)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                err = None if results == [200] * 4 else results
        except Exception as e:  # noqa: BLE001 - every failure is a soak result
            err = repr(e)
        return kind, err

    def run_soak(self, minutes):
        start = time.monotonic()
        n, consecutive = 0, 0
        first = self.mem()
        while time.monotonic() - start < minutes * 60:
            t0 = time.monotonic()
            kind, err = self.step(n)
            try:
                vram, rss = self.mem()
            except ServerGone as e:
                self.fails.append(f"soak {n} {kind}: {e}")
                self.log(
                    {
                        "n": n,
                        "kind": kind,
                        "seconds": round(time.monotonic() - t0, 1),
                        "error": str(e),
                        "vram_mib": None,
                        "rss_mib": None,
                    }
                )
                n += 1
                break
            self.log(
                {
                    "n": n,
                    "kind": kind,
                    "seconds": round(time.monotonic() - t0, 1),
                    "error": err,
                    "vram_mib": vram,
                    "rss_mib": rss,
                }
            )
            consecutive = consecutive + 1 if err else 0
            if err:
                self.fails.append(f"soak {n} {kind}: {err}")
            n += 1
            if consecutive >= MAX_CONSECUTIVE_ERRORS:
                self.fails.append(f"stopped after {consecutive} errors in a row")
                break
        try:
            last = self.mem()
        except ServerGone:
            last = (None, None)
        self.log(
            {
                "summary": True,
                "requests": n,
                "fails": self.fails,
                "vram_first_last": [first[0], last[0]],
                "rss_first_last": [first[1], last[1]],
            }
        )


def main(argv, vram_fn=read_vram_mib):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("url")
    ap.add_argument("pid", type=int)
    ap.add_argument("minutes")
    ap.add_argument("out")
    ap.add_argument("text_file")
    try:
        args = ap.parse_args(argv)
    except SystemExit:
        return 2
    try:
        minutes = parse_minutes(args.minutes)
        server = Server(args.url)
        with open(args.text_file, encoding="utf-8") as f:
            text = expand_text(f.read())
        read_rss_mib(args.pid)
        out = open(args.out, "x", encoding="utf-8")  # fails if the file exists or the path is not writable
    except (ValueError, OSError, ServerGone) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    with out:
        soak = Soak(server, text, args.pid, out, vram_fn)
        try:
            soak.run_checks()
            soak.run_soak(minutes)
        except ServerGone as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    return 1 if soak.fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
