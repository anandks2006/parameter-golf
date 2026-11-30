#!/usr/bin/env python3
"""Deterministic CPU smoke ablations for DART. NOT a FineWeb/BPB benchmark.

Usage: python ablation_cpu.py --loops 1 4 8 16 --steps 3 --seeds 1337 2026
Requires torch, numpy and sentencepiece (imported by train_gpt.py).
Outputs one JSON object per run and a final summary. No GPU is required.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch


def load_model_module():
    source = Path(__file__).with_name("train_gpt.py")
    spec = importlib.util.spec_from_file_location("dart_train_gpt", source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_case(module, *, loops, seed, steps, seq_len, batch_size, dim, vocab, memory):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    args = module.Hyperparameters()
    args.model_dim = dim
    args.n_loops = loops
    args.n_memory = memory
    args.vocab_size = vocab
    args.num_heads = 4
    args.num_kv_heads = 2
    args.mlp_mult = 2
    args.lora_rank = 4
    args.train_seq_len = seq_len

    # Shared synthetic train/validation sequences across architectures for each seed.
    generator = torch.Generator(device="cpu").manual_seed(seed + 100_000)
    train = torch.randint(vocab, (steps, batch_size, seq_len + 1), generator=generator)
    valid = torch.randint(vocab, (batch_size, seq_len + 1), generator=generator)
    model = module.RLM(args).float()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    param_count = sum(p.numel() for p in model.parameters())

    model.eval()
    with torch.no_grad():
        initial = float(model(valid[:, :-1], valid[:, 1:]).item())
    model.train()
    start = time.perf_counter()
    train_losses = []
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = model(train[step, :, :-1], train[step, :, 1:])
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite loss: loops={loops} seed={seed} step={step}")
        loss.backward()
        optimizer.step()
        train_losses.append(float(loss.detach().item()))
    elapsed = time.perf_counter() - start

    model.eval()
    with torch.no_grad():
        final = float(model(valid[:, :-1], valid[:, 1:]).item())
    # The quantized roundtrip uses the exact helpers from the submission code.
    # It is not the original submission's measured BPB or compressed byte count.
    quant, _ = module.quantize_state_dict_int8(model.state_dict())
    restored = module.dequantize_state_dict_int8(quant)
    copy = module.RLM(args).float()
    copy.load_state_dict(restored, strict=True)
    copy.eval()
    with torch.no_grad():
        quantized = float(copy(valid[:, :-1], valid[:, 1:]).item())
    result = {
        "kind": "synthetic_cpu_smoke_not_bpb",
        "loops": loops,
        "seed": seed,
        "steps": steps,
        "parameter_count": param_count,
        "initial_validation_cross_entropy_nats": initial,
        "final_validation_cross_entropy_nats": final,
        "roundtrip_validation_cross_entropy_nats": quantized,
        "roundtrip_delta_nats": quantized - final,
        "training_losses_nats": train_losses,
        "training_wall_seconds": elapsed,
    }
    if not all(math.isfinite(v) for v in [initial, final, quantized, elapsed]):
        raise RuntimeError("Nonfinite metric")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--loops", type=int, nargs="+", default=[1, 4, 8, 16])
    p.add_argument("--seeds", type=int, nargs="+", default=[1337])
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--seq-len", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--dim", type=int, default=32)
    p.add_argument("--vocab", type=int, default=64)
    p.add_argument("--memory", type=int, default=2)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--output", type=Path, default=Path("dart_cpu_ablation.json"))
    a = p.parse_args()
    if min(a.loops) < 1 or min(a.seeds) < 0 or a.steps < 1 or a.seq_len < 1 or a.batch_size < 1:
        p.error("loops, steps, seq-len, batch-size must be positive and seeds nonnegative")
    if a.dim % 4:
        p.error("dim must be divisible by 4")
    torch.set_num_threads(a.threads)
    module = load_model_module()
    rows = []
    for seed in a.seeds:
        for loops in a.loops:
            result = run_case(module, loops=loops, seed=seed, steps=a.steps,
                              seq_len=a.seq_len, batch_size=a.batch_size,
                              dim=a.dim, vocab=a.vocab, memory=a.memory)
            rows.append(result)
            print(json.dumps(result, sort_keys=True), flush=True)
    summary = {
        "disclaimer": "Synthetic CPU smoke tests only. Not FineWeb training, not validation BPB, not a performance comparison of trained language models.",
        "environment": {"python": sys.version, "torch": torch.__version__, "platform": platform.platform(), "cuda_available": torch.cuda.is_available()},
        "config": vars(a) | {"output": str(a.output)},
        "runs": rows,
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {a.output}")


if __name__ == "__main__":
    main()
