"""Read the job counts without importing XCO or writing to a live campaign."""

import argparse
import json
from pathlib import Path


def status(root: Path) -> str:
    lines = ["Task    Optimizer   Fitted     Solved     Explained  Reports"]
    for path in sorted(root.glob("*/manifest.json")):
        plan = json.loads(path.read_text())["plan"]
        folder = path.parent
        report = "done" if (folder / "interpretability.md").is_file() else "pending"
        groups = {}
        for job in plan["jobs"]:
            if job["seed"] is None:
                continue
            groups.setdefault(job["parameters"]["optimizer"], []).append(
                f"{job['method']}-{job['seed']}"
            )
        for optimizer, names in groups.items():
            fields = []
            for sub, suffix in [
                ("rules", ".meta.json"),
                ("predictions", ".jsonl"),
                ("profiles", ".json"),
            ]:
                done = sum((folder / sub / (name + suffix)).is_file() for name in names)
                fields.append(f"{done}/{len(names)}".ljust(10))
            lines.append(f"{plan['problem']:<7} {optimizer:<11} {' '.join(fields)} {report}")
    if len(lines) == 1:
        raise SystemExit(f"No job manifests in {root}")
    lines.append("Learned rules only. Each count represents a completed file.")
    comparison = root / "cvrp/confirmation/comparisons.csv"
    if comparison.exists():
        lines.append(f"CVRP50 vs savings: {comparison}")
    if (root / "RESULTS.md").exists():
        lines.append(f"Tables: {root / 'RESULTS.md'}")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", nargs="?", type=Path, default=Path("outputs/xco-paper/residual-v2/paper/both")
    )
    print(status(parser.parse_args().folder))
