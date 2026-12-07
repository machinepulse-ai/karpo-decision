"""The longest request a checkpoint answers within a GPU memory budget (say a 24 GB card), measured on a GPU with more
memory: after loading and a warm-up, PyTorch's allocator is capped at the budget minus the process's memory outside
the allocator (CUDA context, library workspaces), then single-question text requests of growing length run until one
does not fit (binary search over the request length, in tokens).

    python benchmarks/memory_cap.py path/to/checkpoint --budget-gib 24

A request longer than ``--max-length`` is split into sequences of its questions, each with the whole state, and the
decider runs up to ``--token-budget`` tokens per forward pass, so the longest request that fits bounds both.
"""

from __future__ import annotations

import argparse
import json

import torch

from karpo_decision.decider import Decider
from karpo_decision.serve.graphs import WARMUP_REQUEST

GIB = 2**30
DEFAULT_BUDGET_GIB = 24.0
#: The shortest and longest requests searched, in words (about a token each), and the decider's limits while searching.
SHORTEST, LONGEST = 1024, 131_072
#: A request between the warm-up and the cap, to load the kernels of a longer pass.
WARM_TOKENS = 2048
#: The search stops when the fitting and failing lengths are this close.
RESOLUTION = 256
CUDA = "cuda"
WORDS = ("the", "order", "ships", "late", "because", "the", "courier", "lost", "the", "parcel", "and", "the",
         "customer", "wants", "a", "refund", "for", "the", "broken", "blender", "bought", "last", "month")


def request(tokens: int) -> dict:
    """A single-question text request of about ``tokens`` tokens."""
    words = [WORDS[i % len(WORDS)] for i in range(tokens)]
    return {"state": {"note": " ".join(words)},
            "questions": {"refund": {"type": "noul", "instructions": "Should the agent issue a refund?"}}}


def tokens_of(decider: Decider, req: dict) -> int:
    return sum(part.length for part in decider.plan(req))


def outside_allocator() -> int:
    """This process's GPU memory outside PyTorch's allocator (the only process on the GPU)."""
    free, total = torch.cuda.mem_get_info()
    return total - free - torch.cuda.memory_reserved()


def fits(decider: Decider, req: dict) -> tuple[bool, int]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        decider.decide(req)
        torch.cuda.synchronize()
        return True, torch.cuda.max_memory_reserved()
    except torch.OutOfMemoryError:
        return False, torch.cuda.max_memory_reserved()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checkpoint")
    parser.add_argument("--budget-gib", type=float, default=DEFAULT_BUDGET_GIB)
    parser.add_argument("--max-length", type=int, default=LONGEST)
    parser.add_argument("--token-budget", type=int, default=LONGEST)
    parser.add_argument("--low", type=int, default=SHORTEST)
    parser.add_argument("--high", type=int, default=LONGEST)
    args = parser.parse_args(argv)
    decider = Decider.from_pretrained(args.checkpoint, device=CUDA, max_length=args.max_length,
                                      token_budget=args.token_budget)
    decider.decide(WARMUP_REQUEST)
    decider.decide(request(WARM_TOKENS))
    torch.cuda.synchronize()
    weights = torch.cuda.memory_allocated()
    overhead = outside_allocator()
    total = torch.cuda.mem_get_info()[1]
    allocator = args.budget_gib * GIB - overhead
    torch.cuda.empty_cache()
    torch.cuda.set_per_process_memory_fraction(allocator / total)
    low, high = args.low, args.high
    ok, peak = fits(decider, request(low))
    if not ok:
        raise SystemExit(f"a {low}-token request does not fit {args.budget_gib} GiB")
    best = {"tokens": tokens_of(decider, request(low)), "peak_reserved_gib": peak / GIB}
    while high - low > RESOLUTION:
        middle = (low + high) // 2
        req = request(middle)
        ok, peak = fits(decider, req)
        print(json.dumps({"words": middle, "tokens": tokens_of(decider, req), "fits": ok,
                          "peak_reserved_gib": round(peak / GIB, 2)}), flush=True)
        if ok:
            low, best = middle, {"tokens": tokens_of(decider, req), "peak_reserved_gib": peak / GIB}
        else:
            high = middle
    print(json.dumps({"checkpoint": args.checkpoint, "budget_gib": args.budget_gib,
                      "gpu": torch.cuda.get_device_name(), "weights_gib": round(weights / GIB, 2),
                      "outside_allocator_gib": round(overhead / GIB, 2), "allocator_cap_gib": round(allocator / GIB, 2),
                      "longest_tokens": best["tokens"], "peak_reserved_gib": round(best["peak_reserved_gib"], 2),
                      "process_peak_gib": round((best["peak_reserved_gib"] * GIB + overhead) / GIB, 2)}), flush=True)


if __name__ == "__main__":
    main()
