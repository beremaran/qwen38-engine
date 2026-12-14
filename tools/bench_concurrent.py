#!/usr/bin/env python3
"""Concurrent multi-session speed benchmark (pp + tg) against qwen38_server.

Sends N concurrent streaming /v1/chat/completions requests with distinct prefixes
(so no prefix cache reuse) at each requested prompt length, and reports per-session
and aggregate prefill (pp) and decode (tg) speeds.
"""

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def load_filler(paths: list[Path]) -> str:
    chunks = []
    for p in paths:
        if p.exists():
            chunks.append(p.read_text(encoding="utf-8", errors="replace"))
    if not chunks:
        raise SystemExit("no filler text files found")
    text = "\n\n".join(chunks)
    # Repeat so we can slice up to >1.5M chars (~350k+ tokens) per session.
    while len(text) < 2_500_000:
        text = text + "\n\n" + text
    return text


def build_prompt(filler: str, session_idx: int, target_tokens: int, chars_per_tok: float, run_tag: str) -> str:
    # Unique prefix per session and run so prefix caching cannot reuse state.
    header = f"[run={run_tag} session={session_idx} target={target_tokens}]\n"
    footer = "\n\nSummarize the main themes of the text above in detail."
    want_chars = max(64, int(target_tokens * chars_per_tok) - len(header) - len(footer))
    # Offset each session into the filler so sessions do not share content.
    offset = (session_idx * 97_531) % (len(filler) - want_chars - 1)
    return header + filler[offset : offset + want_chars] + footer


def run_one(
    url: str,
    model: str,
    session_idx: int,
    prompt: str,
    max_tokens: int,
    seed: int,
    temperature: float,
) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.95,
        "top_k": 20,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
        "enable_thinking": False,
    }
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t_start = time.perf_counter()
    t_first = None
    t_last = None
    prompt_tokens = 0
    completion_tokens = 0
    chunks = 0
    finish_reason = None

    with urllib.request.urlopen(req, timeout=3600) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            usage = obj.get("usage")
            if usage:
                prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens))
                completion_tokens = int(usage.get("completion_tokens", completion_tokens))
            choices = obj.get("choices") or []
            if choices:
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = c0["finish_reason"]
                delta = c0.get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    t_last = now
                    chunks += 1

    t_end = time.perf_counter()
    ttft = (t_first - t_start) if t_first is not None else (t_end - t_start)
    gen_s = (t_last - t_first) if (t_first is not None and t_last is not None and t_last > t_first) else 0.0
    pp_tps = (prompt_tokens / ttft) if ttft > 0 else 0.0
    tg_tps = ((completion_tokens - 1) / gen_s) if (completion_tokens > 1 and gen_s > 0) else 0.0
    return {
        "session": session_idx,
        "t_start": t_start,
        "t_first": t_first or t_end,
        "t_last": t_last or t_end,
        "t_end": t_end,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "chunks": chunks,
        "finish_reason": finish_reason,
        "ttft_s": ttft,
        "gen_s": gen_s,
        "pp_tps": pp_tps,
        "tg_tps": tg_tps,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("url", help="Server base URL, e.g. http://127.0.0.1:8338")
    ap.add_argument("out_dir", type=Path, help="Output directory for results.jsonl")
    ap.add_argument("--sessions", type=int, default=4)
    ap.add_argument("--lengths", default="4096,32768", help="Comma-separated target prompt lengths")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--chars-per-tok", type=float, default=4.55)
    ap.add_argument(
        "--filler",
        nargs="+",
        type=Path,
        default=[
            Path("eval-data/wikitext-2-raw/wiki.test.raw"),
            Path("eval-data/wikitext-2-raw/wiki.valid.raw"),
        ],
    )
    args = ap.parse_args()

    filler = load_filler(args.filler)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.out_dir / "results.jsonl"
    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    run_tag = str(int(time.time()))

    print(f"Benchmarking {args.sessions} concurrent sessions, max_tokens={args.max_tokens}, temp={args.temperature}")
    print(
        f"{'Target':>8} | {'Prompt(avg)':>11} | {'Wall(s)':>8} | {'TTFT(max)':>9} | "
        f"{'Agg PP':>10} | {'Agg TG':>10} | {'PerSess TG':>10}"
    )
    print("-" * 82)

    with results_path.open("a", encoding="utf-8") as fout:
        for target in lengths:
            prompts = [build_prompt(filler, i, target, args.chars_per_tok, run_tag) for i in range(args.sessions)]
            t_wall0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=args.sessions) as pool:
                futs = [
                    pool.submit(
                        run_one,
                        args.url,
                        args.model,
                        i,
                        prompts[i],
                        args.max_tokens,
                        args.seed + i,
                        args.temperature,
                    )
                    for i in range(args.sessions)
                ]
                recs = [f.result() for f in futs]
            t_wall1 = time.perf_counter()

            wall_s = t_wall1 - t_wall0
            total_prompt = sum(r["prompt_tokens"] for r in recs)
            total_comp = sum(r["completion_tokens"] for r in recs)
            avg_prompt = total_prompt / len(recs)
            max_ttft = max(r["t_first"] for r in recs) - t_wall0
            min_first = min(r["t_first"] for r in recs)
            max_last = max(r["t_last"] for r in recs)
            decode_span = max(1e-6, max_last - min_first)
            agg_pp = total_prompt / max_ttft if max_ttft > 0 else 0.0
            agg_tg = total_comp / decode_span
            mean_sess_tg = sum(r["tg_tps"] for r in recs) / len(recs)

            print(
                f"{target:>8} | {avg_prompt:>11.0f} | {wall_s:>8.2f} | {max_ttft:>9.2f} | "
                f"{agg_pp:>8.1f}/s | {agg_tg:>8.1f}/s | {mean_sess_tg:>8.1f}/s"
            )
            summary = {
                "target": target,
                "sessions": args.sessions,
                "wall_s": wall_s,
                "total_prompt_tokens": total_prompt,
                "total_completion_tokens": total_comp,
                "max_ttft_s": max_ttft,
                "decode_span_s": decode_span,
                "agg_pp_tps": agg_pp,
                "agg_tg_tps": agg_tg,
                "mean_session_tg_tps": mean_sess_tg,
                "requests": recs,
            }
            fout.write(json.dumps(summary) + "\n")
            fout.flush()


if __name__ == "__main__":
    main()
