import random
import unittest

from tiny_reasoner.generator import GenConfig, gen_expr
from tiny_reasoner.reduction import random_trace
from tiny_reasoner.serialize import serialize_trace, validate_trace_text


class TestSerialize(unittest.TestCase):
    def test_fuzz_valid(self):
        rng = random.Random(7)
        cfg = GenConfig(min_depth=2, max_depth=4, ops=("+", "*", "-"))
        for _ in range(1000):
            node = gen_expr(rng, cfg)
            tr = random_trace(node, rng)
            text = serialize_trace(tr)
            v = validate_trace_text(text)
            self.assertTrue(v.ok, msg=f"{v.error}\n{text}")
            self.assertEqual(v.answer, tr.answer)
            self.assertEqual(v.n_steps, len(tr.steps))

    def test_detects_wrong_value(self):
        text = ("(+ (* (+ 3 4) 2) (* 5 6)) .\n"
                "(+ 3 4) = 8 ; (+ (* 8 2) (* 5 6)) .")  # 3+4=8 errato
        self.assertFalse(validate_trace_text(text).ok)

    def test_detects_bad_rewrite(self):
        text = ("(+ (* (+ 3 4) 2) (* 5 6)) .\n"
                "(+ 3 4) = 7 ; (+ (* 7 3) (* 5 6)) .")  # valore ok, stato incoerente
        self.assertFalse(validate_trace_text(text).ok)

    def test_detects_missing_eoc(self):
        text = "(+ 3 4) .\n(+ 3 4) = 7 ; 7"  # manca EOC finale
        self.assertFalse(validate_trace_text(text).ok)

    def test_detects_wrong_final_answer(self):
        # passo coerente ma la traccia si ferma prima: stato finale non numerico
        text = "(+ (* 2 3) 4) .\n(* 2 3) = 6 ; (+ 6 4) ."
        v = validate_trace_text(text)
        self.assertFalse(v.ok)  # stato finale (+ 6 4) non è un numero

    def test_minimal_valid(self):
        text = "(+ 3 4) .\n(+ 3 4) = 7 ; 7 ."
        v = validate_trace_text(text)
        self.assertTrue(v.ok)
        self.assertEqual(v.answer, 7)


if __name__ == "__main__":
    unittest.main()
