import csv
import re
from dataclasses import dataclass

import numpy as np

HEADER = ["id", "time_s", "lat", "lon", "mag"]


@dataclass(frozen=True)
class Catalog:
    ids: tuple[str, ...]
    values: np.ndarray

    def __post_init__(self):
        n = len(self.ids)
        if not 1 <= n <= 10000 or self.values.shape != (n, 4):
            raise ValueError("expected 1..10000 events with four measurements each")
        if len(set(self.ids)) != n or any(
            not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,79}", x) for x in self.ids
        ):
            raise ValueError("invalid or duplicate event ID")
        if (
            not np.isfinite(self.values).all()
            or (np.abs(self.values) > [1e11, 90, 180, 12]).any()
        ):
            raise ValueError("non-finite or out-of-range measurement")
        if (np.diff(self.values[:, 0]) < 0).any():
            raise ValueError("events must be time ordered")


def load(path):
    with open(path, encoding="utf8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != HEADER:
            raise ValueError("expected " + ",".join(HEADER))
        rows = []
        for row in reader:
            if len(row) != 5 or len(rows) >= 10000:
                raise ValueError(f"invalid or excess row at line {reader.line_num}")
            rows.append((row[0], list(map(float, row[1:]))))
    rows.sort(key=lambda row: row[1][0])
    return Catalog(tuple(x[0] for x in rows), np.asarray([x[1] for x in rows]))
