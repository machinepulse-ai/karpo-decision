"""Clustered paired bootstrap of Decision Index score differences between runs over one suite (the kit installed).

    python benchmarks/bootstrap_runs.py --suite-dir suite-0.3 --run bf16=runs/bf16/results.jsonl \\
        --run fp8=runs/fp8/results.jsonl --run nvfp4=runs/nvfp4/results.jsonl --pair fp8-bf16 --pair nvfp4-fp8

Each replicate draws, within every benchmark, as many case groups (``group_id``) as it has, with replacement, the same
draw for every run; every run is rescored on the drawn rows with the kit's scorer (index and areas, as
``decision_index score`` computes them) and each pair's difference is kept. Reports, per pair, the difference on the
full suite, the replicates' standard deviation (the bootstrap standard error) and their 2.5th and 97.5th percentiles.
A drawn group's rows get the suffix ``#k`` on their run and group ids, so a group drawn twice counts twice.
``--restrict`` scores only the rows the first run answered or attempted (a slice of the suite) instead of the whole
suite.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import random
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from decision_index.scoring import added, index02
from decision_index.scoring.report import benchmark_summary, load_results
from decision_index.suite.io import Suite

DEFAULT_SEED = 20261207
DEFAULT_REPLICATES = 2000
#: The percentile interval reported: the replicates' 2.5th and 97.5th percentiles.
CI_LOW, CI_HIGH = 0.025, 0.975
#: Result fields the scorer reads.
KEPT = ("run_id", "catalog_id", "status", "response", "total_wall_ms")

STATE: dict[str, Any] = {}


class View:
    """A suite whose rows are a replicate's."""

    def __init__(self, suite: Suite, rows: list[dict]) -> None:
        self.edition, self._rows = suite.edition, rows

    def rows(self, apply_exclusions: bool = False) -> list[dict]:
        return self._rows


def score(suite: Suite, rows: list[dict], results: dict[str, dict]) -> dict[str, float]:
    """The index and area skills of ``results`` on ``rows``, as ``score_run_v02`` computes them."""
    spec = index02.spec(suite.edition["id"])
    added_ids = {int(n) for n in spec["added"]}
    metrics = {int(n): (m["name"], m["key"]) for n, m in spec.get("metrics", {}).items()}
    base, extra = [], defaultdict(list)
    for row in rows:
        n = row["_evaluation"]["catalog_id"]
        (extra[n] if n in added_ids else base).append(row)
    summary = benchmark_summary(suite, results, "bootstrap", None, rows=base, metrics=metrics)
    reports = {n: added.report(n, rs, results) for n, rs in sorted(extra.items())}
    index = index02.index_entry(View(suite, rows), results, summary, reports, spec)
    return {"index": index["index"], **{a["id"]: round(100 * a["skill"], 4) for a in index["areas"]}}


def clusters(rows: list[dict]) -> dict[int, list[list[dict]]]:
    groups: dict[int, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        e = row["_evaluation"]
        groups[e["catalog_id"]][e["group_id"]].append(row)
    return {n: [g[k] for k in sorted(g)] for n, g in sorted(groups.items())}


def replicate(seed: int) -> dict[str, dict[str, float]]:
    suite, groups, runs = STATE["suite"], STATE["clusters"], STATE["runs"]
    rng = random.Random(seed)
    rows, mapping = [], []
    for n in groups:
        drawn = groups[n]
        for k in range(len(drawn)):
            for row in drawn[rng.randrange(len(drawn))]:
                e = row["_evaluation"]
                run_id = f"{e['run_id']}#{k}"
                rows.append({**row, "_evaluation": {**e, "run_id": run_id, "group_id": f"{e['group_id']}#{k}"}})
                mapping.append((run_id, e["run_id"]))
    out = {}
    for name, results in runs.items():
        resampled = {new: {**results[old], "run_id": new} for new, old in mapping if old in results}
        out[name] = score(suite, rows, resampled)
    return out


def setup(suite_dir: str, edition: str | None, paths: dict[str, str], restrict: bool = False) -> None:
    suite = Suite(suite_dir, edition)
    runs = {name: {rid: {k: r[k] for k in KEPT if k in r} for rid, r in load_results(path).items()}
            for name, path in paths.items()}
    rows = list(suite.rows(apply_exclusions=True))
    if restrict:
        first = next(iter(runs.values()))
        rows = [row for row in rows if row["_evaluation"]["run_id"] in first]
    STATE.update(suite=suite, rows=rows, clusters=clusters(rows), runs=runs)


def named(text: str) -> tuple[str, str]:
    name, _, path = text.partition("=")
    if not path:
        raise argparse.ArgumentTypeError(f"{text}: expected name=results.jsonl")
    return name, path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite-dir", required=True)
    parser.add_argument("--edition", default=None)
    parser.add_argument("--run", type=named, action="append", required=True, help="name=results.jsonl")
    parser.add_argument("--pair", action="append", required=True, help="candidate-reference, e.g. nvfp4-fp8")
    parser.add_argument("--replicates", type=int, default=DEFAULT_REPLICATES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--workers", type=int, default=max(1, multiprocessing.cpu_count() - 2))
    parser.add_argument("--restrict", action="store_true", help="score only the rows the first run has")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    paths = dict(args.run)
    pairs = [tuple(p.split("-", 1)) for p in args.pair]
    for a, b in pairs:
        if a not in paths or b not in paths:
            raise SystemExit(f"pair {a}-{b}: both must be --run names")
    setup(args.suite_dir, args.edition, paths, args.restrict)
    full = {name: score(STATE["suite"], STATE["rows"], results) for name, results in STATE["runs"].items()}
    started = time.time()
    seeds = [random.Random(args.seed + i).getrandbits(63) for i in range(args.replicates)]
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        replicates = pool.map(replicate, seeds, chunksize=4)
    report: dict[str, Any] = {"seed": args.seed, "replicates": args.replicates, "rows": len(STATE["rows"]),
                              "restricted": args.restrict, "full": full, "pairs": {},
                              "seconds": round(time.time() - started)}
    for a, b in pairs:
        stats = {}
        for key in full[a]:
            diffs = sorted(rep[a][key] - rep[b][key] for rep in replicates)
            stats[key] = {"difference": round(full[a][key] - full[b][key], 4),
                          "se": round(statistics.stdev(diffs), 4),
                          "ci95": [round(diffs[int(CI_LOW * (len(diffs) - 1))], 4),
                                   round(diffs[int(CI_HIGH * (len(diffs) - 1))], 4)]}
        report["pairs"][f"{a}-{b}"] = stats
    print(json.dumps(report, indent=1))
    if args.json:
        args.json.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
