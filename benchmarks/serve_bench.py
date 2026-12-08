"""Latency and throughput of a running ``karpo_decision.serve.server`` over a fixed list of requests, at a fixed
number of concurrent clients, each on its own keep-alive connection.

    python benchmarks/serve_bench.py --url http://127.0.0.1:18440 --requests rows.jsonl.gz --concurrency 1
    python benchmarks/serve_bench.py --url http://127.0.0.1:18440 --requests rows.jsonl.gz --concurrency 8

``--requests``: JSONL (optionally gzipped) of request bodies, a Decision Index rows file (its ``state`` and
``questions`` are sent), or objects with the body at ``request``. Every request is sent once, in file order, after
``--warmup`` of them (not counted). Per request it records the client's end-to-end time (send to last byte) and the
server's ``Server-Timing`` (encode, share, model, queue: ``model`` includes the wait for the GPU, ``queue``). Reports
medians and means of the client time and of the server's own time (encode + model - queue, the work), the wall time,
requests and input tokens per second, and the HTTP statuses.
"""

from __future__ import annotations

import argparse
import gzip
import http.client
import json
import statistics
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from karpo_decision.serve import wire
from karpo_decision.serve.server import JSON_TYPE, SYSTEM_ONE_PATH, TIMING_HEADER

#: The server's default address (``serve.server``'s ``--host`` and ``--port``).
DEFAULT_URL = "http://127.0.0.1:18440"
DEFAULT_WARMUP, DEFAULT_TIMEOUT_S = 8, 600.0
#: The body of a line holding more than the body, and the field that marks a Decision Index row.
REQUEST_KEY, ROW_KEY = "request", "_evaluation"
#: The tail percentile reported.
TAIL = 0.95
OK = 200
ENCODING = "utf-8"


def bodies(path: Path, limit: int | None) -> list[bytes]:
    opener = gzip.open if path.suffix == ".gz" else open
    out = []
    with opener(path, "rt", encoding=ENCODING) as lines:
        for line in lines:
            if not line.strip():
                continue
            item = json.loads(line)
            if REQUEST_KEY in item:
                item = item[REQUEST_KEY]
            elif ROW_KEY in item:
                item = {"state": item["state"], "questions": item["questions"]}
            out.append(json.dumps(item).encode())
            if limit and len(out) >= limit:
                break
    return out


def timing(header: str | None) -> dict[str, float]:
    """``Server-Timing: encode;dur=1.0, share;dur=0.0, model;dur=2.0, queue;dur=0.5`` as a dict."""
    out = {}
    for part in (header or "").split(","):
        name, _, value = part.strip().partition(";dur=")
        if value:
            out[name] = float(value)
    return out


def summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    ordered = sorted(values)
    return {"median": round(statistics.median(ordered), 1), "mean": round(statistics.mean(ordered), 1),
            "p95": round(ordered[min(len(ordered) - 1, int(TAIL * len(ordered)))], 1)}


def run(url: str, payloads: list[bytes], concurrency: int, timeout: float) -> list[dict[str, Any]]:
    target = urlsplit(url)
    lock = threading.Lock()
    queue = list(enumerate(payloads))
    records: list[dict[str, Any]] = [{}] * len(payloads)

    def worker() -> None:
        connection = http.client.HTTPConnection(target.hostname, target.port, timeout=timeout)
        while True:
            with lock:
                if not queue:
                    break
                index, body = queue.pop(0)
            start = time.perf_counter()
            try:
                connection.request("POST", SYSTEM_ONE_PATH, body, {wire.CONTENT_TYPE: JSON_TYPE})
                response = connection.getresponse()
                data = response.read()
                status, header = response.status, response.getheader(TIMING_HEADER)
            except (OSError, http.client.HTTPException) as error:
                connection.close()
                connection = http.client.HTTPConnection(target.hostname, target.port, timeout=timeout)
                status, header, data = type(error).__name__, None, b"{}"
            client_ms = (time.perf_counter() - start) * 1000
            tokens = None
            if status == OK:
                tokens = json.loads(data).get("usage", {}).get("input_tokens")
            records[index] = {"status": status, "client_ms": client_ms, "tokens": tokens, **timing(header)}
        connection.close()

    threads = [threading.Thread(target=worker) for _ in range(concurrency)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return records


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--limit", type=int, help="send at most this many requests")
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP, help="requests sent first and not counted")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="seconds per request")
    parser.add_argument("--json", type=Path, help="write the summary and every request's record here")
    args = parser.parse_args(argv)
    payloads = bodies(args.requests, args.limit)
    run(args.url, payloads[: args.warmup], 1, args.timeout)
    start = time.perf_counter()
    records = run(args.url, payloads, args.concurrency, args.timeout)
    wall = time.perf_counter() - start
    ok = [r for r in records if r["status"] == OK]
    statuses: dict[str, int] = {}
    for r in records:
        statuses[str(r["status"])] = statuses.get(str(r["status"]), 0) + 1
    tokens = sum(r["tokens"] or 0 for r in ok)
    result = {
        "url": args.url, "requests": len(records), "concurrency": args.concurrency, "statuses": statuses,
        "wall_s": round(wall, 2), "requests_per_s": round(len(ok) / wall, 2),
        "input_tokens_per_s": round(tokens / wall), "input_tokens": tokens,
        "client_ms": summary([r["client_ms"] for r in ok]),
        "server_work_ms": summary([r.get("encode", 0) + r.get("model", 0) - r.get("queue", 0) for r in ok]),
        "server_model_ms": summary([r.get("model", 0) for r in ok]),
        "server_queue_ms": summary([r.get("queue", 0) for r in ok]),
    }
    print(json.dumps(result, indent=1))
    if args.json:
        args.json.write_text(json.dumps({"summary": result, "records": records}) + "\n")


if __name__ == "__main__":
    main()
