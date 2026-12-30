import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from quakepair.catalog import Catalog, load
from quakepair.model import candidates, decide, distances
from study.evaluate import metrics, assignment


class Audit(unittest.TestCase):
    def setUp(self):
        self.a = load("examples/west.csv")
        self.b = load("examples/east.csv")
        self.graph = candidates(self.a, self.b)

    def test_names_do_not_matter(self):
        other = Catalog(self.a.ids, self.b.values)
        g = candidates(self.a, other)
        np.testing.assert_array_equal(g.infer().pairs, self.graph.infer().pairs)

    def test_demo_and_mass(self):
        g = self.graph
        p = g.infer(reset_prior=0.25)
        self.assertAlmostEqual(p.breaks[2], p.breaks[3])
        self.assertGreater(p.breaks.sum(), 0.99)
        self.assertEqual(len(decide(g, p.pairs)), 6)
        self.assertEqual(len(decide(g, p.pairs, 0.9)), 2)
        for endpoints in (g.source, g.target):
            self.assertLessEqual(
                np.bincount(endpoints, weights=p.pairs).max(), 1 + 1e-10
            )
        with self.assertRaises(ValueError):
            decide(g, p.pairs, 0.4)

    def test_dateline(self):
        d = distances(np.array([0.0, 179.99]), np.array([[0.0, -179.99]]))
        self.assertAlmostEqual(d[0], 2.224, places=3)

    def test_outside_gate(self):
        a = Catalog(("a",), np.array([[0.0, 0, 0, 1]]))
        b = Catalog(("a",), np.array([[22.01, 0, 0, 1]]))
        g = candidates(a, b)
        p = g.infer(reset_prior=0.25)
        self.assertEqual(p.pairs.size, 0)
        result = metrics(g, a, b, [], p.pairs)
        self.assertEqual(result["truth"], 1)
        self.assertEqual(result["brier"], 2)
        self.assertEqual(assignment(g, g.scores()[:, 0]).size, 0)

    def test_bad_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events"
            for body in [
                "",
                "bad",
                "a,nan,0,0,0",
                "a,0,-91,0,0",
                "=x,1,2,3,4",
                "a,0,0,0,0\na,1,1,1,1",
            ]:
                path.write_text("id,time_s,lat,lon,mag\n" + body)
                with self.assertRaises(ValueError):
                    load(path)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "export"
            args = [
                sys.executable,
                "-m",
                "quakepair",
                "examples/west.csv",
                "examples/east.csv",
                "--out",
                dest,
            ]
            output = subprocess.check_output(args, text=True)
            self.assertIn("6 accepted", output)
            with (dest / "pairs.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(sum(int(r["selected"]) for r in rows), 6)
            self.assertTrue((dest / "audit.png").read_bytes().startswith(b"\x89PNG"))
            self.assertEqual(subprocess.run(args, capture_output=True).returncode, 2)
