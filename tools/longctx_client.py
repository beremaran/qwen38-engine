"""Long-context retrieval quality client for qwen38_server. Python standard library only.

usage: python3 -I tools/longctx_client.py URL OUT_DIR TEXT_FILE [TEXT_FILE ...]
           [--lengths 32000,128000,250000] [--depths 0,25,50,75,100] [--seed 1]

For each prompt length the client builds one prompt for each needle depth from real text files:
a sentence "The access code for the KEY is VALUE." goes into the text at the depth, and the
question asks for the code. VALUE is random, so the model cannot guess it. Two more cases for each
length: "distractor" (three sentences with similar keys, one question) and "multi" (three
needles at 25, 50 and 75%, one question for all three). A case passes when the answer is exactly
the wanted value (or values), after the removal of markup. A value of a distractor in the answer
is a fail.

The model must read the prompt: thinking is off and sampling is the model card's instruct mode.
The text of the prompt is not saved. Its SHA-256 and the seed are in the record, and the same
arguments build the same prompt again.

OUT_DIR must not exist. It gets results.jsonl (one record for each case, then a summary line).
Exit code: 0 all cases passed, 1 some case failed or had a server error, 2 bad arguments or the
server is not reachable.
"""

import argparse
import hashlib
import http.client
import json
import random
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

CHAT_PATH = "/v1/chat/completions"
MODELS_PATH = "/v1/models"
MAX_PROMPT_MARGIN = 3  # the server accepts at most max_model_len - 3 prompt tokens
MIN_TOKENS = 1_000
OUTPUT_TOKENS = 128
MAX_CONSECUTIVE_ERRORS = 3  # a dead server must not give a long list of errors
INITIAL_CHARS_PER_TOKEN = 4.0  # replaced by the measured ratio after the first answer
# Model card, instruct (thinking off) mode. The server defaults are the same; the client sends
# them so that the record shows what was used.
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}
DEFAULT_LENGTHS = (32_000, 128_000, 250_000)
DEFAULT_DEPTHS = (0, 25, 50, 75, 100)
MULTI_DEPTHS = (25, 50, 75)
# The alphabet has no 0/O, 1/I/L: the model must not lose a point for a letter that looks like a digit.
CODE_ALPHABET = "23456789ABCDEFGHJKMNPQRSTUVWXYZ"
ADJECTIVES = ("amber", "violet", "copper", "silent", "frozen", "hidden", "crimson", "granite", "willow", "ivory")
NOUNS = ("harbor", "lantern", "orchard", "vault", "bridge", "workshop", "archive", "garden", "tower", "cellar")
KINDS = ("single", "distractor", "multi")


class RequestFailed(Exception):
    """No complete HTTP answer: connection refused or reset, timeout, or a cut body."""


@dataclass(frozen=True)
class Needle:
    key: str
    value: str
    depth: int  # percent of the text, 0 to 100

    @property
    def sentence(self):
        return f"The access code for the {self.key} is {self.value}."


@dataclass(frozen=True)
class Case:
    case_id: str
    tokens: int  # wanted prompt length
    kind: str
    depth: int | None  # the depth of the asked needle; None for kind "multi"


@dataclass(frozen=True)
class Prompt:
    content: str
    needles: tuple  # every needle in the text
    asked: tuple  # the needles the question asks about; the others are distractors


def parse_int_list(text, name, low, high):
    """'1,2,3' to (1, 2, 3). Refuses empty items, non-integers, duplicates and values outside [low, high]."""
    items = []
    for part in text.split(","):
        part = part.strip()
        if not re.fullmatch(r"[0-9]+", part):
            raise ValueError(f"{name} must be a comma list of whole numbers, got {text!r}")
        value = int(part)
        if not low <= value <= high:
            raise ValueError(f"{name} value {value} is outside {low}..{high}")
        items.append(value)
    if len(set(items)) != len(items):
        raise ValueError(f"{name} has a duplicate: {text!r}")
    return tuple(items)


def make_cases(lengths, depths):
    cases = []
    for tokens in lengths:
        label = f"{tokens // 1000}k"
        cases += [Case(f"{label}-single-d{d}", tokens, "single", d) for d in depths]
        cases.append(Case(f"{label}-distractor-d50", tokens, "distractor", 50))
        cases.append(Case(f"{label}-multi", tokens, "multi", None))
    return cases


def case_rng(seed, case):
    return random.Random(f"{seed}:{case.case_id}")


def random_code(rng):
    groups = ("".join(rng.choice(CODE_ALPHABET) for _ in range(4)) for _ in range(3))
    return "-".join(groups)


def make_needles(case, rng, haystack):
    """The needles of a case. No value is in the haystack, and no two keys are equal."""
    adjective = rng.choice(ADJECTIVES)
    nouns = rng.sample(NOUNS, 3)
    if case.kind == "single":
        specs = [(f"{adjective} {nouns[0]}", case.depth)]
    elif case.kind == "distractor":
        # Same first word. The asked key is the middle one in the text.
        specs = [(f"{adjective} {nouns[0]}", 25), (f"{adjective} {nouns[1]}", 50), (f"{adjective} {nouns[2]}", 75)]
    elif case.kind == "multi":
        adjectives = rng.sample(ADJECTIVES, 3)
        specs = [(f"{a} {n}", d) for a, n, d in zip(adjectives, nouns, MULTI_DEPTHS, strict=True)]
    else:
        raise ValueError(f"unknown case kind {case.kind!r}")
    needles = []
    for key, depth in specs:
        value = random_code(rng)
        while value in haystack or any(value == n.value for n in needles):
            value = random_code(rng)
        needles.append(Needle(key, value, depth))
    return needles


def cut_haystack(text, chars, rng):
    """A window of about `chars` characters that starts at a line start."""
    if chars > len(text):
        raise ValueError(f"the text has {len(text)} characters, the prompt needs {chars}")
    start = rng.randrange(0, len(text) - chars + 1)
    window = text[start : start + chars]
    if start:  # drop the cut first line
        newline = window.find("\n")
        if 0 <= newline < len(window) - 1:
            window = window[newline + 1 :]
    return window


def insert_at_depth(haystack, sentence, depth):
    """Insert `sentence` as its own line at depth percent of the haystack. 0 is the start, 100 the end."""
    if not 0 <= depth <= 100:
        raise ValueError(f"depth {depth} is outside 0..100")
    pos = len(haystack) * depth // 100
    if 0 < pos < len(haystack):
        newline = haystack.rfind("\n", 0, pos)
        pos = newline + 1 if newline >= 0 else pos  # snap back to a line start when there is one
    lead = "\n" if pos > 0 and haystack[pos - 1] != "\n" else ""
    return haystack[:pos] + lead + sentence + "\n" + haystack[pos:]


def build_prompt(case, text, chars, seed):
    rng = case_rng(seed, case)
    haystack = cut_haystack(text, chars, rng)
    needles = make_needles(case, rng, haystack)
    # Insert from the deepest, so the earlier cut positions stay valid.
    for needle in sorted(needles, key=lambda n: -n.depth):
        haystack = insert_at_depth(haystack, needle.sentence, needle.depth)
    if case.kind == "multi":
        asked = tuple(needles)
        keys = "; ".join(f"the {n.key}" for n in asked)
        question = (
            f"What are the access codes for: {keys}? Answer with one line for each key, in the form "
            "`the KEY: CODE`. Write nothing else."
        )
    else:
        asked = (needles[1] if case.kind == "distractor" else needles[0],)
        question = f"What is the access code for the {asked[0].key}? Answer with the code only."
    # The id line makes the start of every prompt different, so the server never reuses a cached prefix.
    content = f"Document {case.case_id}-{seed}. Read it, then answer the question after it.\n\n{haystack}\n\n{question}"
    return Prompt(content, tuple(needles), asked)


def strip_markup(text):
    """Removes whitespace, quotes, backticks, bold marks and periods around an answer."""
    return text.strip().strip("`*\"'. \n\t")


def score(prompt, content):
    """Returns (passed, detail). Exact match of every asked value; a value of another needle is a fail."""
    if not isinstance(content, str) or not content.strip():
        return False, "empty answer"
    asked = prompt.asked
    others = [n for n in prompt.needles if n not in asked]
    if len(asked) == 1:
        wrong = [n.key for n in others if n.value in content]
        if wrong:
            return False, f"distractor value given: {wrong}"
        if strip_markup(content) == asked[0].value:
            return True, "exact"
        return False, "contains the value but not exact" if asked[0].value in content else "value not in answer"
    lines = {}
    for line in content.strip().splitlines():
        key, sep, value = line.partition(":")
        if sep:
            lines[strip_markup(key).removeprefix("the ").strip().lower()] = strip_markup(value)
    missing = [n.key for n in asked if lines.get(n.key.lower()) != n.value]
    if missing or len(lines) != len(asked):
        return False, f"wrong or missing: {missing}" if missing else f"extra lines: {len(lines)}"
    return True, "exact"


class Server:
    def __init__(self, url):
        parts = urlsplit(url)
        if parts.scheme != "http" or not parts.hostname or parts.port is None:
            raise ValueError(f"URL must look like http://host:port, got {url!r}")
        self.url = f"http://{parts.hostname}:{parts.port}"

    def request(self, path, body=None, timeout=7200):
        """Returns (status, body bytes). Raises RequestFailed when there is no complete answer."""
        headers = {"Content-Type": "application/json"} if body is not None else {}
        request = urllib.request.Request(self.url + path, body, headers)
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

    def max_model_len(self):
        status, body = self.request(MODELS_PATH, timeout=30)
        if status != 200:
            raise ValueError(f"{MODELS_PATH} gave status {status}")
        try:
            length = json.loads(body)["data"][0]["max_model_len"]
        except (ValueError, KeyError, IndexError, TypeError):
            raise ValueError(f"{MODELS_PATH} gave no max_model_len") from None
        if not isinstance(length, int) or isinstance(length, bool) or length <= MAX_PROMPT_MARGIN:
            raise ValueError(f"{MODELS_PATH} gave a bad max_model_len: {length!r}")
        return length

    def ask(self, content, seed):
        body = {
            "model": "x",
            "messages": [{"role": "user", "content": content}],
            "max_tokens": OUTPUT_TOKENS,
            "seed": seed,
            "chat_template_kwargs": {"enable_thinking": False},
            **SAMPLING,
        }
        return self.request(CHAT_PATH, json.dumps(body).encode())


def parse_answer(status, body):
    """Returns (content, finish_reason, prompt_tokens, error). On a server error only `error` is set."""
    if status != 200:
        return None, None, None, f"HTTP {status}: {body[:200].decode(errors='replace')}"
    try:
        data = json.loads(body)
        choice = data["choices"][0]
        content = choice["message"]["content"]
        finish = choice.get("finish_reason")
        tokens = data["usage"]["prompt_tokens"]
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return None, None, None, f"malformed answer: {body[:200].decode(errors='replace')}"
    if content is not None and not isinstance(content, str):
        return None, None, None, f"content is not a string: {type(content).__name__}"
    if not isinstance(tokens, int) or isinstance(tokens, bool):
        return None, None, None, f"prompt_tokens is not an integer: {tokens!r}"
    return content or "", finish, tokens, None


class Run:
    def __init__(self, server, text, out, seed, limit):
        self.server, self.text, self.out, self.seed, self.limit = server, text, out, seed, limit
        self.chars_per_token = INITIAL_CHARS_PER_TOKEN
        self.records = []

    def log(self, record):
        line = json.dumps(record)
        print(line, flush=True)
        self.out.write(line + "\n")
        self.out.flush()

    def run_case(self, case):
        record = {"case": case.case_id, "kind": case.kind, "target_tokens": case.tokens, "depth": case.depth}
        chars = int(case.tokens * self.chars_per_token)
        if case.tokens > self.limit - MAX_PROMPT_MARGIN - OUTPUT_TOKENS:
            record.update(passed=False, error=f"target {case.tokens} leaves no room in a context of {self.limit}")
            return record
        try:
            prompt = build_prompt(case, self.text, chars, self.seed)
        except ValueError as e:
            record.update(passed=False, error=str(e))
            return record
        record.update(
            prompt_chars=len(prompt.content),
            prompt_sha256=hashlib.sha256(prompt.content.encode()).hexdigest(),
            seed=self.seed,
            wanted=[{"key": n.key, "value": n.value, "depth": n.depth} for n in prompt.asked],
            distractors=[
                {"key": n.key, "value": n.value, "depth": n.depth} for n in prompt.needles if n not in prompt.asked
            ],
        )
        t0 = time.monotonic()
        try:
            status, body = self.server.ask(prompt.content, self.seed)
        except RequestFailed as e:
            status, body = None, repr(e).encode()
        record["seconds"] = round(time.monotonic() - t0, 1)
        content, finish, tokens, error = (
            (None, None, None, f"no answer: {body.decode(errors='replace')}")
            if status is None
            else parse_answer(status, body)
        )
        if error:
            record.update(passed=False, error=error)
            return record
        self.chars_per_token = len(prompt.content) / max(tokens, 1)
        passed, detail = score(prompt, content)
        record.update(prompt_tokens=tokens, answer=content, finish_reason=finish, passed=passed, detail=detail)
        return record

    def run(self, cases):
        consecutive = 0
        for case in cases:
            record = self.run_case(case)
            self.records.append(record)
            self.log(record)
            consecutive = consecutive + 1 if "error" in record else 0
            if consecutive >= MAX_CONSECUTIVE_ERRORS:
                self.log({"stopped": f"{consecutive} errors in a row"})
                break
        summary = {
            "summary": True,
            "cases": len(cases),
            "run": len(self.records),
            "passed": sum(r["passed"] for r in self.records),
            "errors": sum("error" in r for r in self.records),
        }
        self.log(summary)
        return summary["passed"] == len(cases)


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("url")
    ap.add_argument("out_dir")
    ap.add_argument("text_files", nargs="+")
    ap.add_argument("--lengths", default=",".join(map(str, DEFAULT_LENGTHS)))
    ap.add_argument("--depths", default=",".join(map(str, DEFAULT_DEPTHS)))
    ap.add_argument("--seed", type=int, default=1)
    try:
        args = ap.parse_args(argv)
    except SystemExit:
        return 2
    try:
        lengths = parse_int_list(args.lengths, "--lengths", MIN_TOKENS, 10**7)
        depths = parse_int_list(args.depths, "--depths", 0, 100)
        if not 0 <= args.seed < 2**64:
            raise ValueError("--seed must be in 0..2^64-1")
        server = Server(args.url)
        parts = []
        for name in args.text_files:
            with open(name, encoding="utf-8") as f:
                parts.append(f.read())
        text = "\n\n".join(p for p in parts if p.strip())
        if not text:
            raise ValueError("the text files are empty")
        limit = server.max_model_len()
        too_long = [n for n in lengths if n > limit - MAX_PROMPT_MARGIN - OUTPUT_TOKENS]
        if too_long:
            raise ValueError(f"--lengths {too_long} do not fit in the server context of {limit} tokens")
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True)  # fails if it exists: the client never overwrites data
        out = open(out_dir / "results.jsonl", "x", encoding="utf-8")
    except (ValueError, OSError, RequestFailed) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    with out:
        ok = Run(server, text, out, args.seed, limit).run(make_cases(lengths, depths))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
