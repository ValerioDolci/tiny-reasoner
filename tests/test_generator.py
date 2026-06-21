import random
import unittest

from tiny_reasoner.generator import GenConfig, gen_expr
from tiny_reasoner.expr import is_leaf


def leaves_and_ops(node):
    if is_leaf(node):
        return [node], []
    op, left, right = node
    ll, lo = leaves_and_ops(left)
    rl, ro = leaves_and_ops(right)
    return ll + rl, [op] + lo + ro


def depth_of(node):
    if is_leaf(node):
        return 0
    return 1 + max(depth_of(node[1]), depth_of(node[2]))


class TestGenerator(unittest.TestCase):
    def test_bounds_full_trees(self):
        rng = random.Random(1)
        cfg = GenConfig(min_depth=2, max_depth=4, value_range=(0, 20), ops=("+", "*"))
        for _ in range(300):
            node = gen_expr(rng, cfg)
            leaves, ops = leaves_and_ops(node)
            self.assertTrue(all(0 <= v <= 20 for v in leaves))
            self.assertTrue(all(o in ("+", "*") for o in ops))
            # leaf_prob=0 -> alberi pieni di profondità esatta nel range
            self.assertTrue(2 <= depth_of(node) <= 4)
            self.assertGreaterEqual(len(ops), 1)

    def test_ragged_respects_min_depth(self):
        rng = random.Random(2)
        cfg = GenConfig(min_depth=2, max_depth=5, leaf_prob=0.5)
        for _ in range(300):
            node = gen_expr(rng, cfg)
            self.assertGreaterEqual(depth_of(node), 2)

    def test_determinism(self):
        a = gen_expr(random.Random(42), GenConfig())
        b = gen_expr(random.Random(42), GenConfig())
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
