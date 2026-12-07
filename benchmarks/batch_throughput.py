"""Same-batch throughput: one fixed list of requests answered in process by a checkpoint, the decider packing
consecutive sequences into passes of up to ``--token-budget`` tokens (32,768 by default) on the plain path.

    python benchmarks/batch_throughput.py path/to/checkpoint --requests rows.jsonl.gz [--fp8]

``--requests``: a Decision Index rows file (its ``state`` and ``questions``) or JSONL of request bodies. Requests the
decider cannot plan are left out (the same ones for every checkpoint). After one untimed pass over the whole list,
``--repeats`` timed passes; reports input tokens per second for each and their mean.
"""

from __future__ import annotations

import argparse
import gzip
import json
import statistics
import time
from pathlib import Path

import torch

from karpo_decision.decider import DEFAULT_TOKEN_BUDGET, Decider
from karpo_decision.encoding import LengthError
from karpo_decision.protocol import RequestError
from karpo_decision.serve import fp8

DEFAULT_REPEATS = 3
REQUEST_KEY, ROW_KEY = "request", "_evaluation"
CUDA = "cuda"
ENCODING = "utf-8"


def requests_of(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    out = []
    with opener(path, "rt", encoding=ENCODING) as lines:
        for line in lines:
            if line.strip():
                item = json.loads(line)
                if REQUEST_KEY in item:
                    item = item[REQUEST_KEY]
                out.append({"state": item.get("state", ""), "questions": item["questions"]})
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--fp8", action="store_true", help="quantize a bf16 checkpoint's projections at load")
    parser.add_argument("--token-budget", type=int, default=DEFAULT_TOKEN_BUDGET)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    decider = Decider.from_pretrained(args.checkpoint, device=CUDA, token_budget=args.token_budget)
    if args.fp8:
        fp8.quantize(decider.model)
    requests, plans, skipped = [], [], 0
    for request in requests_of(args.requests):
        try:
            plans.append(decider.plan(request))
            requests.append(request)
        except (RequestError, LengthError):
            skipped += 1
    tokens = sum(part.length for plan in plans for part in plan)
    decider.question_logits(requests, plans)
    torch.cuda.synchronize()
    rates = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        decider.question_logits(requests, plans)
        torch.cuda.synchronize()
        rates.append(tokens / (time.perf_counter() - start))
    result = {"checkpoint": args.checkpoint, "fp8_at_load": args.fp8, "quantization": decider.quantization,
              "requests": len(requests), "skipped": skipped, "tokens": tokens, "token_budget": args.token_budget,
              "tokens_per_s": [round(r) for r in rates], "mean_tokens_per_s": round(statistics.mean(rates)),
              "gpu": torch.cuda.get_device_name()}
    print(json.dumps(result), flush=True)
    if args.json:
        args.json.write_text(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
