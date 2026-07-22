import csv
import math
import re
from pathlib import Path

BASELINE_LOG = Path(
    "/home/yyz/openvla-oft-calib/"
    "reports/oft_pilot_50/console.log"
)

V2_LOG = Path(
    "/home/yyz/openvla-oft-calib-v2/"
    "reports/v2_eval_50/console.log"
)

OUTPUT_CSV = Path(
    "/home/yyz/openvla-oft-calib-v2/"
    "reports/v2_eval_50/paired_results.csv"
)

OUTPUT_SUMMARY = Path(
    "/home/yyz/openvla-oft-calib-v2/"
    "reports/v2_eval_50/compare_summary.txt"
)

NUM_TASKS = 10
TRIALS_PER_TASK = 5


def parse_successes(path: Path) -> list[bool]:
    text = path.read_text(errors="ignore")

    results = re.findall(
        r"\bSuccess:\s+(True|False)\b",
        text,
    )

    return [value == "True" for value in results]


def exact_mcnemar_pvalue(
    baseline_only: int,
    v2_only: int,
) -> float:
    disagreements = baseline_only + v2_only

    if disagreements == 0:
        return 1.0

    smaller = min(baseline_only, v2_only)

    lower_tail = sum(
        math.comb(disagreements, index)
        for index in range(smaller + 1)
    ) / (2**disagreements)

    return min(1.0, 2.0 * lower_tail)


baseline = parse_successes(BASELINE_LOG)
v2 = parse_successes(V2_LOG)

expected = NUM_TASKS * TRIALS_PER_TASK

assert len(baseline) == expected, (
    f"Baseline results: {len(baseline)}, expected {expected}"
)

assert len(v2) == expected, (
    f"V2 results: {len(v2)}, expected {expected}"
)

both_success = sum(
    base_result and v2_result
    for base_result, v2_result in zip(baseline, v2)
)

baseline_only = sum(
    base_result and not v2_result
    for base_result, v2_result in zip(baseline, v2)
)

v2_only = sum(
    not base_result and v2_result
    for base_result, v2_result in zip(baseline, v2)
)

both_failure = sum(
    not base_result and not v2_result
    for base_result, v2_result in zip(baseline, v2)
)

p_value = exact_mcnemar_pvalue(
    baseline_only,
    v2_only,
)

rows = []

for episode_index, (base_result, v2_result) in enumerate(
    zip(baseline, v2)
):
    task_id = episode_index // TRIALS_PER_TASK
    trial_id = episode_index % TRIALS_PER_TASK

    rows.append(
        {
            "episode_index": episode_index,
            "task_id": task_id,
            "trial_id": trial_id,
            "baseline_success": int(base_result),
            "v2_success": int(v2_result),
        }
    )

OUTPUT_CSV.parent.mkdir(
    parents=True,
    exist_ok=True,
)

with OUTPUT_CSV.open(
    "w",
    newline="",
    encoding="utf-8",
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=rows[0].keys(),
    )
    writer.writeheader()
    writer.writerows(rows)

lines = []

lines.append(
    f"Official OFT: {sum(baseline)}/{expected} "
    f"= {sum(baseline) / expected:.1%}"
)

lines.append(
    f"CalibVLA-OFT V2: {sum(v2)}/{expected} "
    f"= {sum(v2) / expected:.1%}"
)

lines.append("")
lines.append("Paired outcomes:")
lines.append(f"  Both success:   {both_success}")
lines.append(f"  Official only:  {baseline_only}")
lines.append(f"  V2 only:        {v2_only}")
lines.append(f"  Both failure:   {both_failure}")
lines.append(f"  McNemar exact p: {p_value:.8f}")
lines.append("")
lines.append("Per-task results:")

for task_id in range(NUM_TASKS):
    start = task_id * TRIALS_PER_TASK
    end = start + TRIALS_PER_TASK

    base_count = sum(baseline[start:end])
    v2_count = sum(v2[start:end])

    lines.append(
        f"  Task {task_id}: "
        f"OFT={base_count}/{TRIALS_PER_TASK}, "
        f"V2={v2_count}/{TRIALS_PER_TASK}"
    )

summary = "\n".join(lines)

print(summary)
OUTPUT_SUMMARY.write_text(
    summary + "\n",
    encoding="utf-8",
)

print()
print("CSV:", OUTPUT_CSV)
print("Summary:", OUTPUT_SUMMARY)
