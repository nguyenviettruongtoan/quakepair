"""Pinned SCEDC snapshots. Match IDs remain outside the inference graph."""

import hashlib
from pathlib import Path
import urllib.request

import numpy as np
from quakepair.catalog import Catalog

LATE = "0f3cf19b470ac550e9d60232e30ac171a7c1da52"
SNAPSHOTS = {
    "2019/07/07": (
        "a46218f2cb8e528f14b389397666f0d72a497fdd",
        "4addd1b830cbc9418bba9adcef7272ff779293676b5bedfc313dbb1ba21cfdb5",
        "1a4892367fb1c8099d1c99680584601ce3989c5f2c6b15ce503be91016f100a7",
    ),
    "2020/04/05": (
        "1341a35ae0af3023b66a41f0346018e5377d9acd",
        "5a47edd8913f6fc503859064650c33a70bfb770ba352c824e2c5a84c4d4664dd",
        "b8630b0daf90cb5b8e33efbe57e28ac7f9342a53f0dc2a5a7e3dfb85ae1557ef",
    ),
    "2023/04/30": (
        "5f61339d5e79c23ad19168ea2b45a34f9dd02222",
        "e9c579b79adb349cd9b7aae7a5cd719ddacad1b2d5c0877ee485d8fdf0318cb6",
        "26848025ae638a92c39662d66c2ad304a8ac9af1560774e5ce407d2ae357d9f9",
    ),
    "2019/07/06": (
        "488fcf42ccc330fae98c351e97a4998da2abf858",
        "5b491ecb6dbfc3f97ba5c387231f628e5730fef2308ef7a981581a6757048a51",
        "1a4892367fb1c8099d1c99680584601ce3989c5f2c6b15ce503be91016f100a7",
    ),
    "2020/04/04": (
        "0dba1df95a335507c8b27eccbe7b26f669fca41a",
        "78158c41b41811c0879d30d75af0f8938fa30397bc0f5da7a0c726ed3307252f",
        "b8630b0daf90cb5b8e33efbe57e28ac7f9342a53f0dc2a5a7e3dfb85ae1557ef",
    ),
}


def fetch(day, revision, digest):
    path = Path("data", day[:4] + "-" + revision + ".catalog")
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        raw = path.read_bytes()
    else:
        url = f"https://raw.githubusercontent.com/SCEDC/SCEDC-catalogs/{revision}/SCEC_DC/{day[:4]}.catalog"
        with urllib.request.urlopen(url, timeout=60) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"unexpected snapshot bytes for {path}")
    path.write_bytes(raw)
    events = []
    for line in raw.decode("latin1").splitlines():
        if not line.startswith(day):
            continue
        fields = line.split()
        if fields[2] != "eq":
            continue
        h, m, s = map(float, fields[1].split(":"))
        events.append(
            (
                fields[10],
                [
                    3600 * h + 60 * m + s,
                    float(fields[6]),
                    float(fields[7]),
                    float(fields[4]),
                ],
            )
        )
    return pack(events)


def pack(events):
    events.sort(key=lambda r: r[1][0])
    return Catalog(tuple(r[0] for r in events), np.asarray([r[1] for r in events]))


def day_pair(day):
    early, first, second = SNAPSHOTS[day]
    return fetch(day, early, first), fetch(day, LATE, second)


def perturb(left, right, hour, scenario, rng):
    """Split first, then perturb. ID membership is never used for sampling."""

    def window(cat):
        return [
            (key, row.copy())
            for key, row in zip(cat.ids, cat.values)
            if int(row[0] // 3600) == hour
        ]

    a = window(left)
    b = window(right)
    if not a or not b:
        return None
    shift = rng.choice([-10.0, -7.0, 7.0, 10.0])
    if scenario == "sparse":
        a = [a[k] for k in rng.choice(len(a), size=min(4, len(a)), replace=False)]
        b = [r for r in b if rng.random() < 0.65]
        if not b:
            return None
    for _, row in b:
        offset = shift if scenario != "reset" or row[0] % 3600 < 1800 else -shift
        row += rng.normal([offset, 0, 0, 0], [2.0, 0.021, 0.026, 0.32])
    return pack(a), pack(b), shift
