"""Paired hourly bootstrap. Intervals condition on the two selected days."""

import csv
from pathlib import Path
import numpy as np


def f1(counts):
    return 2 * counts[..., 0] / np.maximum(counts[..., 1] + counts[..., 2], 1)


def summarize(path, reference):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    for group in dict.fromkeys(r["scenario"] for r in rows):
        sample = [r for r in rows if r["scenario"] == group]
        keys = [(r["day"], r["hour"]) for r in sample if r["method"] == "joint"]
        draws = np.random.default_rng(812).integers(
            0, len(keys), size=(5000, len(keys))
        )
        stats = {}
        for method in dict.fromkeys(r["method"] for r in sample):
            subset = [r for r in sample if r["method"] == method]
            assert [(r["day"], r["hour"]) for r in subset] == keys
            counts = np.array(
                [[int(r[k]) for k in ("tp", "selected", "truth")] for r in subset]
            )
            brier = np.array([float(r["brier"] or "nan") for r in subset])
            stats[method] = (counts, brier)
        for method, (c, b) in stats.items():
            totals = c.sum(axis=0)
            tp, chosen, truth = totals
            result = dict(
                group=group,
                method=method,
                cases=len(keys),
                tp=tp,
                chosen=chosen,
                truth=truth,
                precision=tp / max(1, chosen),
                recall=tp / max(1, truth),
                f1=f1(totals),
                brier=b.mean() if np.isfinite(b).all() else "",
                gain="",
                low="",
                high="",
                brier_gain="",
                b_low="",
                b_high="",
            )
            if group != "original" and method != reference:
                joint, loss = stats[reference]
                diffs = f1(joint[draws].sum(axis=1)) - f1(c[draws].sum(axis=1))
                result["gain"] = f1(joint.sum(axis=0)) - f1(totals)
                result["low"], result["high"] = np.quantile(diffs, [0.025, 0.975])
                if np.isfinite(b).all():
                    result["brier_gain"] = (b - loss).mean()
                    result["b_low"], result["b_high"] = np.quantile(
                        (b - loss)[draws].mean(axis=1), [0.025, 0.975]
                    )
            yield result


if __name__ == "__main__":
    results = list(summarize(Path("out/test.csv"), "adaptive"))
    with open("out/summary.csv", "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    for r in results:
        print(
            f"{r['group']:10} {r['method']:14} F1 {r['f1']:.4f}    Brier {str(r['brier'])[:7]}"
        )
