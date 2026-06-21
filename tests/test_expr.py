import random
import unittest

from tiny_reasoner.expr import OPS, evaluate, render, parse


class TestExpr(unittest.TestCase):
    def test_eval_known(self):
        self.assertEqual(evaluate(("+", 3, 4)), 7)
        self.assertEqual(evaluate(("*", ("+", 3, 4), 2)), 14)
        self.assertEqual(
            evaluate(("+", ("*", ("+", 3, 4), 2), ("*", 5, 6))), 44)

    def test_render(self):
        self.assertEqual(
            render(("+", ("*", ("+", 3, 4), 2), ("*", 5, 6))),
            "(+ (* (+ 3 4) 2) (* 5 6))")
        self.assertEqual(render(7), "7")
        self.assertEqual(render(-3), "-3")

    def test_parse_roundtrip(self):
        rng = random.Random(0)

        def rnd(d):
            if d == 0 or rng.random() < 0.3:
                return rng.randint(-9, 20)
            op = rng.choice(list(OPS))
            return (op, rnd(d - 1), rnd(d - 1))

        for _ in range(500):
            node = rnd(4)
            self.assertEqual(parse(render(node)), node)
            self.assertEqual(evaluate(parse(render(node))), evaluate(node))

    def test_parse_negative(self):
        self.assertEqual(parse("(- 3 5)"), ("-", 3, 5))
        self.assertEqual(parse("(+ -3 4)"), ("+", -3, 4))

    def test_parse_errors(self):
        for bad in ["(+ 3)", "(+ 3 4", "3 4", "(? 3 4)", ")", "(+ a 4)"]:
            with self.assertRaises(ValueError):
                parse(bad)


if __name__ == "__main__":
    unittest.main()
