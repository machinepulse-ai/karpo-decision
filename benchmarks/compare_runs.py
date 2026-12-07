"""Compare Decision Index runs of one checkpoint's variants (bf16 and its quantized copies) over the same suite: each
run's scores (overall and per area, from its scores.json), and its answers paired with a reference run's, request by
request.

    python benchmarks/compare_runs.py --reference bf16=runs/bf16 --candidate fp8=runs/fp8 \\
        --candidate nvfp4=runs/nvfp4 --suite-dir suite-0.3 --json comparison.json

A run directory holds the kit's results.jsonl and, once scored, scores.json. Rows pair by run_id and payload hash,
fields by question key. A choice field compares the chosen option; a noul field compares p(true) >= 0.5.

- request top-choice agreement: requests whose every field agrees / requests answered by both runs;
- field flip rate: fields that changed / fields answered by both runs;
- status pairs: both answered, one side failed (unsupported, error or missing), both failed;
- flips: a seeded sample, with the gold answer from the suite's rows when ``--suite-dir`` is given, and the flips
  that turned a correct reference answer wrong or a wrong one right;
- with ``--bootstrap N``: percentile 95% intervals of the agreement and the flip rate, resampling case groups
  (``group_id``) within each benchmark, ``N`` times with a fixed seed.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import json
import random
from pathlib import Path
from typing import Any

AREAS = ("knowledge", "language", "retrieval", "tools", "arts")
SEED = 20261207
DEFAULT_SAMPLES = 20
#: The percentile interval of ``--bootstrap``.
CI_LOW, CI_HIGH = 0.025, 0.975
RESULTS, RESULTS_GZ, SCORES = "results.jsonl", "results.jsonl.gz", "scores.json"
#: The status of an answered request, and the noul probability at which a field reads as true.
OK, NOUL_THRESHOLD = "ok", 0.5
ENCODING = "utf-8"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding=ENCODING) as lines:
        return [json.loads(line) for line in lines if line.strip()]


def results(run: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """A run's last result per (run_id, payload hash): a resumed run appends retries after errors."""
    path = run / RESULTS if (run / RESULTS).exists() else run / RESULTS_GZ
    return {(row["run_id"], row.get("payload_sha256", "")): row for row in read_jsonl(path)}


def scores(run: Path) -> dict[str, Any] | None:
    path = run / SCORES
    if not path.exists():
        return None
    s = json.loads(path.read_text())
    areas = {a["id"]: round(100 * a["skill"], 2) for a in s.get("areas", [])}
    return {"decision_index": s.get("decision_index"), "raw_index": s.get("raw_index"),
            "breadth": (s.get("scores") or {}).get("breadth_skill"), "areas": areas, "counts": s.get("counts"),
            "complete": s.get("complete"), "completed": s.get("completed")}


def top(answer: dict[str, Any]) -> Any:
    """A field's top answer: the chosen option, or whether p(true) >= 0.5."""
    if answer.get("type") == "noul":
        return answer["noul"] >= NOUL_THRESHOLD
    return answer.get("choice")


def probability(answer: dict[str, Any]) -> float:
    if answer.get("type") == "noul":
        return round(answer["noul"], 4)
    return round(answer.get("probabilities", {}).get(answer.get("choice"), float("nan")), 4)


def gold_matches(gold: Any, answer: Any) -> bool | None:
    """Whether a top answer is the gold one, where the gold is a plain label (None when it cannot tell)."""
    if isinstance(answer, bool):
        if isinstance(gold, bool):
            return gold == answer
        if isinstance(gold, str) and gold.lower() in ("yes", "no", "true", "false"):
            return (gold.lower() in ("yes", "true")) == answer
        return None
    return gold == answer if isinstance(gold, str) else None


def compare(reference: dict, candidate: dict, golds: dict, samples: int) -> dict[str, Any]:
    status = collections.Counter()
    by_benchmark: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    answered = agreeing = fields = flipped = 0
    flips = []
    turned = collections.Counter()
    #: Per (benchmark, case group): requests answered by both, agreeing requests, fields, flipped fields.
    cases: dict[tuple, list[int]] = collections.defaultdict(lambda: [0, 0, 0, 0])
    for key in sorted(reference.keys() | candidate.keys()):
        a, b = reference.get(key), candidate.get(key)
        ok_a, ok_b = bool(a and a["status"] == OK), bool(b and b["status"] == OK)
        if ok_a and ok_b:
            status["both_answered"] += 1
        elif ok_a or ok_b:
            side = "candidate" if ok_a else "reference"
            other = (b if ok_a else a) or {"status": "missing"}
            status[f"only_{'reference' if ok_a else 'candidate'}_answered"] += 1
            status[f"{side}_{other['status']}"] += 1
        else:
            status["both_failed"] += 1
        if not (ok_a and ok_b):
            continue
        answered += 1
        row = a
        bench = by_benchmark[f"{row.get('catalog_id')}:{row.get('dataset')}"]
        bench["requests"] += 1
        case = cases[(row.get("catalog_id"), row.get("group_id"))]
        case[0] += 1
        same = True
        answers_b = b["response"]["answers"]
        for question, answer in a["response"]["answers"].items():
            if question not in answers_b:
                continue
            fields += 1
            bench["fields"] += 1
            case[2] += 1
            x, y = top(answer), top(answers_b[question])
            if x == y:
                continue
            same = False
            flipped += 1
            bench["flips"] += 1
            case[3] += 1
            gold = golds.get(key[0], {}).get(question)
            right_a, right_b = gold_matches(gold, x), gold_matches(gold, y)
            if right_a is not None and right_a != right_b:
                turned["correct_to_wrong" if right_a else "wrong_to_correct"] += 1
            flips.append({"run_id": key[0], "benchmark": row.get("dataset"), "track": row.get("track"),
                          "question": question, "type": answer.get("type"), "reference": x,
                          "reference_p": probability(answer), "candidate": y,
                          "candidate_p": probability(answers_b[question]), "gold": gold})
        agreeing += same
        bench["agreeing"] += same
        case[1] += same
    rng = random.Random(SEED)
    sample = sorted(rng.sample(flips, min(samples, len(flips))), key=lambda f: (f["benchmark"] or "", f["run_id"]))
    worst = sorted(((name, c["flips"] / c["fields"], c["flips"], c["fields"]) for name, c in by_benchmark.items()
                    if c["fields"]), key=lambda t: -t[1])
    return {
        "requests_answered_by_both": answered,
        "requests_agreeing": agreeing,
        "request_top_choice_agreement": agreeing / answered if answered else None,
        "fields_answered_by_both": fields,
        "fields_flipped": flipped,
        "field_flip_rate": flipped / fields if fields else None,
        "status": dict(status),
        "flips_against_gold": dict(turned),
        "benchmarks_by_flip_rate": [{"benchmark": n, "flip_rate": round(r, 4), "flips": f, "fields": t}
                                    for n, r, f, t in worst[:10]],
        "flip_sample": sample,
        "_cases": cases,
    }


def bootstrap(cases: dict[tuple, list[int]], replicates: int) -> dict[str, list[float]]:
    """Percentile 95% intervals of request agreement and field flip rate, case groups resampled within benchmarks."""
    groups: dict[Any, list[list[int]]] = collections.defaultdict(list)
    for (benchmark, _), counts in sorted(cases.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))):
        groups[benchmark].append(counts)
    rng = random.Random(SEED)
    agreement, flip_rate = [], []
    for _ in range(replicates):
        totals = [0, 0, 0, 0]
        for drawn in groups.values():
            for _ in range(len(drawn)):
                counts = drawn[rng.randrange(len(drawn))]
                for i in range(4):
                    totals[i] += counts[i]
        agreement.append(totals[1] / totals[0] if totals[0] else 0.0)
        flip_rate.append(totals[3] / totals[2] if totals[2] else 0.0)

    def interval(values: list[float]) -> list[float]:
        ordered = sorted(values)
        last = len(ordered) - 1
        return [round(ordered[int(CI_LOW * last)], 5), round(ordered[int(CI_HIGH * last)], 5)]

    return {"request_top_choice_agreement_ci95": interval(agreement), "field_flip_rate_ci95": interval(flip_rate)}


def golds_of(suite: Path | None) -> dict[str, dict]:
    if suite is None:
        return {}
    golds = {}
    for path in sorted(suite.glob("*rows.jsonl.gz")):
        for row in read_jsonl(path):
            golds[row["_evaluation"]["run_id"]] = row.get("expected") or {}
    return golds


def named(text: str) -> tuple[str, Path]:
    name, _, path = text.partition("=")
    if not path:
        raise argparse.ArgumentTypeError(f"{text}: expected name=run_directory")
    return name, Path(path)


def table(runs: dict[str, dict | None]) -> str:
    lines = ["| Run | Decision Index | raw | breadth | " + " | ".join(AREAS) + " | counts |",
             "|---|---|---|---|" + "---|" * len(AREAS) + "---|"]
    for name, s in runs.items():
        if s is None:
            lines.append(f"| {name} | (not scored) |")
            continue
        areas = " | ".join(str(s["areas"].get(a, "")) for a in AREAS)
        lines.append(f"| {name} | {s['decision_index']} | {s['raw_index']} | {s['breadth']} | {areas} | "
                     f"{s['counts']} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", type=named, required=True, help="name=run_directory")
    parser.add_argument("--candidate", type=named, action="append", required=True, help="name=run_directory")
    parser.add_argument("--suite-dir", type=Path, help="the suite's rows, for the gold answers of flips")
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES, help="flips to list per candidate")
    parser.add_argument("--bootstrap", type=int, default=0, help="replicates for agreement and flip-rate intervals")
    parser.add_argument("--json", type=Path, help="write everything here")
    args = parser.parse_args(argv)
    golds = golds_of(args.suite_dir)
    ref_name, ref_dir = args.reference
    reference = results(ref_dir)
    report = {"reference": ref_name, "scores": {ref_name: scores(ref_dir)}, "paired": {}}
    for name, run in args.candidate:
        report["scores"][name] = scores(run)
        paired = compare(reference, results(run), golds, args.samples)
        cases = paired.pop("_cases")
        if args.bootstrap:
            paired.update(bootstrap(cases, args.bootstrap))
        report["paired"][name] = paired
    print(table(report["scores"]))
    print()
    print(f"| vs {ref_name} | request top-choice agreement | field flip rate | both answered | other status |")
    print("|---|---|---|---|---|")
    for name, p in report["paired"].items():
        other = {k: v for k, v in p["status"].items() if k != "both_answered"}
        print(f"| {name} | {p['requests_agreeing']}/{p['requests_answered_by_both']} = "
              f"{100 * p['request_top_choice_agreement']:.2f}% | {p['fields_flipped']}/{p['fields_answered_by_both']}"
              f" = {100 * p['field_flip_rate']:.2f}% | {p['status'].get('both_answered', 0)} | {other} |")
    if args.json:
        args.json.write_text(json.dumps(report, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
