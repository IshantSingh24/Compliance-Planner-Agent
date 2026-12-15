"""Blind human calibration helpers for auditing LLM judge key-point verdicts."""

import csv
import json
import pathlib
import random

from compliance_agent.benchmark import _render_answer, load_scenarios
from compliance_agent.contracts import PlanResponse

_YES = {"yes", "y", "1", "true", "covered"}
_NO = {"no", "n", "0", "false", "missed", "not covered"}


def sample_verdicts(report_dir: pathlib.Path, scenarios_path: pathlib.Path, n: int, seed: int = 7) -> list[dict]:
    """Sample up to `n` key-point verdicts balanced across covered and missed judgments."""
    scenarios = {sc.id: sc for sc in load_scenarios(scenarios_path)}
    pool = []
    for line in (report_dir / "end_to_end_rows.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("error") or "answer" not in row or row["id"] not in scenarios:
            continue
        sc = scenarios[row["id"]]
        missed_set = set(row["key_points_missed"])
        for kp in sc.key_points:
            pool.append(
                {
                    "scenario_id": sc.id,
                    "scenario": sc.scenario,
                    "key_point": kp["point"],
                    "answer": row["answer"],
                    "judge_covered": kp["point"] not in missed_set,
                }
            )
    rng = random.Random(seed)
    covered = [item for item in pool if item["judge_covered"]]
    missed = [item for item in pool if not item["judge_covered"]]
    rng.shuffle(covered)
    rng.shuffle(missed)
    n_missed = min(len(missed), max(n // 2, n - len(covered)))
    selected = missed[:n_missed] + covered[: n - n_missed]
    rng.shuffle(selected)
    return selected


def write_worksheet(items: list[dict], out_dir: pathlib.Path, source: pathlib.Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Judge check: {len(items)} key points from `{source}`",
        "",
        "For each item, read the answer and decide: does it state the key point? The same meaning is",
        "enough; a vague, partial or contradicting statement is not. Write `yes` or `no` in the",
        "`human_covered` column of labels.csv. Do not open key.json until you are done.",
        "",
    ]
    for idx, item in enumerate(items, start=1):
        rendered = _render_answer(PlanResponse.model_validate(item["answer"]))
        lines += [
            f"## Item {idx} ({item['scenario_id']})",
            "",
            f"**Scenario.** {item['scenario']}",
            "",
            f"**Key point.** {item['key_point']}",
            "",
            "```",
            rendered,
            "```",
            "",
        ]
    (out_dir / "worksheet.md").write_text("\n".join(lines), encoding="utf-8")
    with (out_dir / "labels.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["item", "scenario_id", "key_point", "human_covered", "note"])
        for idx, item in enumerate(items, start=1):
            writer.writerow([idx, item["scenario_id"], item["key_point"], "", ""])
    key_payload = {"source": str(source), "judge_covered": {str(idx): item["judge_covered"] for idx, item in enumerate(items, start=1)}}
    (out_dir / "key.json").write_text(json.dumps(key_payload, indent=2), encoding="utf-8")


def _parse_label(raw: str, item_id: str) -> bool:
    norm = raw.strip().lower()
    if norm in _YES:
        return True
    if norm in _NO:
        return False
    raise ValueError(f"item {item_id}: human_covered must be yes or no, got {raw!r}")


def agreement(out_dir: pathlib.Path) -> dict:
    key_map = json.loads((out_dir / "key.json").read_text(encoding="utf-8"))["judge_covered"]
    with (out_dir / "labels.csv").open(newline="", encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    missing = [r["item"] for r in rows if not r["human_covered"].strip()]
    if missing:
        raise ValueError(f"{len(missing)} items still unlabelled: {', '.join(missing)}")
    pairs = [(_parse_label(r["human_covered"], r["item"]), key_map[r["item"]]) for r in rows]
    total = len(pairs)
    both_yes = sum(1 for h, j in pairs if h and j)
    both_no = sum(1 for h, j in pairs if not h and not j)
    judge_lenient = sum(1 for h, j in pairs if j and not h)
    judge_strict = sum(1 for h, j in pairs if h and not j)
    observed = (both_yes + both_no) / total
    p_human, p_judge = sum(h for h, _ in pairs) / total, sum(j for _, j in pairs) / total
    expected = p_human * p_judge + (1 - p_human) * (1 - p_judge)
    kappa = (observed - expected) / (1 - expected) if expected < 1 else 1.0
    return {
        "items": total,
        "agreement_pct": round(100 * observed, 1),
        "cohens_kappa": round(kappa, 2),
        "judge_covered_human_missed": judge_lenient,
        "judge_missed_human_covered": judge_strict,
        "disagreements": [r["item"] for (h, j), r in zip(pairs, rows) if h != j],
    }
