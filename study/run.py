import argparse
import csv
from pathlib import Path
import numpy as np
from quakepair.model import BONUS
from .data import day_pair, perturb
from .evaluate import evaluate


def cases(day, confirm):
    left, right = day_pair(day)
    yield "original", -1, 0.0, left, right
    for s, scenario in enumerate(["shift", "sparse", "reset"]):
        for hour in range(24):
            seed = [int(day[:4]), hour, s]
            if confirm:
                seed.append(1)
            rng = np.random.default_rng(seed)
            example = perturb(left, right, hour, scenario, rng)
            if example:
                a, b, offset = example
                yield scenario, hour, offset, a, b


def run(split, bonus):
    rows = []
    days = {
        "pilot": ["2023/04/30"],
        "diagnostic": ["2019/07/06", "2020/04/04"],
        "test": ["2019/07/07", "2020/04/05"],
    }
    for day in days[split]:
        for scenario, hour, offset, left, right in cases(day, split == "test"):
            for value in range(2, 10) if split == "pilot" else [bonus]:
                for metrics in evaluate(left, right, value, split == "test"):
                    rows.append(
                        dict(
                            day=day,
                            scenario=scenario,
                            hour=hour,
                            shift=offset,
                            bonus=value,
                            **metrics
                        )
                    )
    Path("out").mkdir(exist_ok=True)
    with Path("out", split + ".csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for value in sorted(set(r["bonus"] for r in rows)):
        chosen = "adaptive" if split == "test" else "joint"
        subset = [r for r in rows if r["bonus"] == value and r["method"] == chosen]
        print(
            "bonus",
            value,
            "mean case Brier",
            np.mean([r["brier"] for r in subset]),
            "cases",
            len(subset),
            "peak",
            max(r["peak"] for r in subset),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["pilot", "diagnostic", "test"])
    run(parser.parse_args().split, BONUS)
