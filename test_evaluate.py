import csv
from pathlib import Path
import unittest
from evaluate import evaluate


class Tests(unittest.TestCase):
    def test_example(self):
        with Path(__file__).with_name("example.csv").open() as f:
            m = evaluate(csv.DictReader(f))
        self.assertEqual([m[k] for k in ("tp","tn","fp","fn")], [2,2,1,1])
        for k in ("recall","precision","f1"):
            self.assertAlmostEqual(m[k], 2/3)

    def test_rare(self):
        m = evaluate(dict(star_id=str(i), label=str(int(i==0)), score="0") for i in range(200))
        self.assertEqual(m["accuracy"], .995)
        self.assertEqual(m["recall"], 0)
        self.assertIsNone(m["precision"])

    def test_bad_input(self):
        row = dict(star_id="a", label="0", score="0")
        for rows in ([], [row,row], [dict(row,score="nan")], [dict(row,label="2")]):
            with self.assertRaises(ValueError):
                evaluate(rows)
