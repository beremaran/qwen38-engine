#!/usr/bin/env python3
"""Pre-decodes tokenizer.json's vocab into a flat binary the engine can read
without a JSON parser: repacked/qwen38_vocab.bin.

Format: uint32 count, then `count` entries of (uint32 len, len raw bytes).
Entry i holds the exact UTF-8 bytes token id i should print on decode. Ids
with no vocab entry (padding past the tokenizer's real vocab) get len=0.

The byte-level decode (GPT-2 style byte<->unicode table) is applied here,
offline, once, so the C++ runtime never needs it. Encoding (text -> ids)
is intentionally not handled here; that needs the BPE merge table and
belongs with whatever component accepts free-text prompts (the HTTP
server), not this repack step.
"""
import json
import struct
import sys


def gpt2_byte_tables():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(0xA1, 0xAC + 1))
        + list(range(0xAE, 0xFF + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def main():
    model_dir = sys.argv[1] if len(sys.argv) > 1 else "model"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "repacked/qwen38_vocab.bin"
    vocab_size = int(sys.argv[3]) if len(sys.argv) > 3 else 248320

    with open(f"{model_dir}/tokenizer.json") as f:
        tok = json.load(f)

    byte_decoder = gpt2_byte_tables()
    vocab = tok["model"]["vocab"]  # token_str -> id
    id_to_bytes = {}
    for s, i in vocab.items():
        id_to_bytes[i] = bytes(byte_decoder[c] for c in s)
    for a in tok["added_tokens"]:
        id_to_bytes[a["id"]] = a["content"].encode("utf-8")

    missing = sum(1 for i in range(vocab_size) if i not in id_to_bytes)
    print(f"{len(id_to_bytes)} ids decoded, {missing} unmapped out of {vocab_size}")

    with open(out_path, "wb") as f:
        f.write(struct.pack("<I", vocab_size))
        for i in range(vocab_size):
            b = id_to_bytes.get(i, b"")
            f.write(struct.pack("<I", len(b)))
            f.write(b)

    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
