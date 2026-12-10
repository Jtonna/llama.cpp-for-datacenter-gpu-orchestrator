#!/usr/bin/env python3
# Writes a small random llama model (F32, SentencePiece-style vocab) for the Potluck fork tests.
# The same seed gives the same file. Every block is large enough (about 17 MB) that the shares of three RPC
# workers do not fit in socket buffers, which the parallel upload test relies on.
#
#   make_model.py OUT.gguf [--layers N] [--seed S]

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
import gguf  # noqa: E402

N_VOCAB = 512
N_EMBD = 512
N_FF = 2048
N_HEAD = 8
N_HEAD_KV = 8


def vocab() -> tuple[list[str], list[float], list[int]]:
    tokens = ["<unk>", "<s>", "</s>"]
    types = [gguf.TokenType.UNKNOWN, gguf.TokenType.CONTROL, gguf.TokenType.CONTROL]
    for b in range(256):
        tokens.append(f"<0x{b:02X}>")
        types.append(gguf.TokenType.BYTE)
    letters = "abcdefghijklmnopqrstuvwxyz"
    i = 0
    while len(tokens) < N_VOCAB:
        tokens.append("\u2581" + letters[i % 26] + letters[(i // 26) % 26] + str(i // 676))
        types.append(gguf.TokenType.NORMAL)
        i += 1
    scores = [0.0] * 3 + [-1000.0] * 256 + [-float(j) for j in range(N_VOCAB - 259)]
    return tokens, scores, [int(t) for t in types]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    def rand(*shape: int, scale: float) -> np.ndarray:
        return (rng.standard_normal(shape, dtype=np.float32) * scale).astype(np.float32)

    out = Path(args.out)
    tmp = out.with_suffix(out.suffix + ".tmp")
    w = gguf.GGUFWriter(str(tmp), "llama")
    w.add_name("potluck-test-model")
    w.add_context_length(1024)
    w.add_embedding_length(N_EMBD)
    w.add_block_count(args.layers)
    w.add_feed_forward_length(N_FF)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_HEAD_KV)
    w.add_rope_dimension_count(N_EMBD // N_HEAD)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_file_type(gguf.LlamaFileType.ALL_F32)
    w.add_vocab_size(N_VOCAB)

    tokens, scores, types = vocab()
    w.add_tokenizer_model("llama")
    w.add_token_list(tokens)
    w.add_token_scores(scores)
    w.add_token_types(types)
    w.add_unk_token_id(0)
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_add_bos_token(True)

    # numpy shape (rows, cols) is ggml ne = [cols, rows]
    w.add_tensor("token_embd.weight", rand(N_VOCAB, N_EMBD, scale=1.0))
    for il in range(args.layers):
        p = f"blk.{il}."
        w.add_tensor(p + "attn_norm.weight", 1.0 + rand(N_EMBD, scale=0.1))
        w.add_tensor(p + "attn_q.weight", rand(N_EMBD, N_EMBD, scale=0.08))
        w.add_tensor(p + "attn_k.weight", rand(N_EMBD // N_HEAD * N_HEAD_KV, N_EMBD, scale=0.08))
        w.add_tensor(p + "attn_v.weight", rand(N_EMBD // N_HEAD * N_HEAD_KV, N_EMBD, scale=0.08))
        w.add_tensor(p + "attn_output.weight", rand(N_EMBD, N_EMBD, scale=0.05))
        w.add_tensor(p + "ffn_norm.weight", 1.0 + rand(N_EMBD, scale=0.1))
        w.add_tensor(p + "ffn_gate.weight", rand(N_FF, N_EMBD, scale=0.05))
        w.add_tensor(p + "ffn_up.weight", rand(N_FF, N_EMBD, scale=0.05))
        w.add_tensor(p + "ffn_down.weight", rand(N_EMBD, N_FF, scale=0.03))
    w.add_tensor("output_norm.weight", 1.0 + rand(N_EMBD, scale=0.1))
    w.add_tensor("output.weight", rand(N_VOCAB, N_EMBD, scale=0.2))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    tmp.replace(out)
    print(f"wrote {out} ({out.stat().st_size} bytes, {args.layers} layers)")


if __name__ == "__main__":
    main()
