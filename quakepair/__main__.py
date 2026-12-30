import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from .catalog import load
from .model import GRID, candidates, decide
from .plot import render


def write(path, header, rows):
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def export(a, b, destination, threshold, reset_prior):
    if destination.exists():
        raise ValueError("choose a new output directory")
    graph = candidates(a, b)
    post = graph.infer(reset_prior=reset_prior)
    chosen = set(decide(graph, post.pairs, threshold))
    unmatched = graph.unmatched(post.pairs)
    destination.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        folder = Path(tmp) / "report"
        folder.mkdir()
        write(
            folder / "clock.csv",
            ["seconds", "initial", "final"],
            zip(GRID, post.clock, post.ending),
        )
        write(
            folder / "breaks.csv",
            ["after_left_id", "probability"],
            zip(a.ids, post.breaks),
        )
        write(
            folder / "pairs.csv",
            ["left", "right", "dt_s", "km", "dm", "probability", "selected"],
            (
                (
                    a.ids[i],
                    b.ids[j],
                    graph.dt[e],
                    graph.km[e],
                    graph.dm[e],
                    post.pairs[e],
                    int(e in chosen),
                )
                for e, (i, j) in enumerate(zip(graph.source, graph.target))
            ),
        )
        write(
            folder / "events.csv",
            ["side", "event", "p_unmatched"],
            (
                (side, key, prob)
                for side, cat, values in zip(("left", "right"), (a, b), unmatched)
                for key, prob in zip(cat.ids, values)
            ),
        )
        render(a, b, graph, post, chosen, threshold, folder / "audit.png")
        folder.rename(destination)
    print(f"{len(chosen)} accepted / {len(graph.target)} candidates")
    print(
        f"Clock means {post.clock@GRID:+.3f} to {post.ending@GRID:+.3f} s   P(redraw) {post.breaks.sum():.3f}"
    )
    print(f"Peak states {post.peak}   arcs {post.visits}")
    print(destination / "audit.png")


def main():
    parser = argparse.ArgumentParser(
        description="Link two CSV catalogs with a common uncertain clock."
    )
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--reset-prior", type=float, default=0.25)
    args = parser.parse_args()
    try:
        export(
            load(args.left),
            load(args.right),
            args.out,
            args.threshold,
            args.reset_prior,
        )
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
