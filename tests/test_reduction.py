import random
import unittest

from tiny_reasoner.expr import evaluate
from tiny_reasoner.reduction import (
    reducible_sites, apply_reduction, get_at, set_at, random_trace,
)
from tiny_reasoner.generator import GenConfig, gen_expr


class TestReduction(unittest.TestCase):
    def setUp(self):
        self.node = ("+", ("*", ("+", 3, 4), 2), ("*", 5, 6))

    def test_sites(self):
        sites = reducible_sites(self.node)
        self.assertIn(("L", "L"), sites)   # (+ 3 4)
        self.assertIn(("R",), sites)       # (* 5 6)
        self.assertEqual(len(sites), 2)

    def test_apply(self):
        new, sub, val = apply_reduction(self.node, ("L", "L"))
        self.assertEqual(sub, ("+", 3, 4))
        self.assertEqual(val, 7)
        self.assertEqual(new, ("+", ("*", 7, 2), ("*", 5, 6)))

    def test_get_set(self):
        self.assertEqual(get_at(self.node, ("L", "L")), ("+", 3, 4))
        self.assertEqual(
            set_at(self.node, ("R",), 99),
            ("+", ("*", ("+", 3, 4), 2), 99))

    def test_trace_correct(self):
        rng = random.Random(3)
        cfg = GenConfig(min_depth=2, max_depth=4, ops=("+", "*", "-"))
        for _ in range(500):
            node = gen_expr(rng, cfg)
            tr = random_trace(node, rng)
            self.assertEqual(tr.answer, evaluate(node))
            for st in tr.steps:
                self.assertEqual(set_at(st.from_state, st.site, st.value), st.to_state)
            self.assertEqual(tr.steps[-1].to_state, tr.answer)


if __name__ == "__main__":
    unittest.main()
