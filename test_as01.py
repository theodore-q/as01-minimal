"""Exact regressions and counterexamples for the computational extraction."""

import unittest
from fractions import Fraction as F

from as01 import (CoefficientMap, IDENTITY, Laurent as L, LineIsometry, Matrix2,
                  PrimeMark, Unit, cup_comparison, edge_matrix, o05_mark,
                  realize_word, shift, symbolic_marks, wedge)


class AS01Tests(unittest.TestCase):
    def setUp(self):
        self.e = L.variable("epsilon")
        self.marks = symbolic_marks()

    def test_universal_ring_exactness(self):
        x = self.e
        self.assertEqual((1 + x) ** 3, 1 + 3*x + 3*x*x + x**3)
        b = L.variable("beta5")
        self.assertEqual((3*b**2) * (3*b**2)**-1, 1)
        with self.assertRaises(ValueError):
            (1 + x) ** -1
        with self.assertRaises(ValueError):
            (x ** -1).truncate(5)

    def test_elementary_tate_and_hodge_images(self):
        for p in (5, 7, 11):
            b = self.marks[p].beta
            a = edge_matrix(p, self.e, b)
            self.assertEqual(a.det(), -self.e)
            zero = edge_matrix(p, 0, b)
            if p % 3 == 2:
                self.assertEqual(zero.apply((0, 1)), (b.value, 0))
            else:
                self.assertEqual(zero.apply((0, 1)), (0, b.value))

    def test_repeated_sources_and_coefficient_maps(self):
        w = realize_word((5, 11, 5, 11), {5: self.e, 11: self.e}, self.marks)
        a, b = shift(5, self.e), shift(11, self.e)
        self.assertEqual([o.target_point[o.mark.prime] for o in w.occurrences],
                         [self.e, self.e, a, b])
        self.assertEqual(w.source_point, {5: shift(5, a), 11: shift(11, b)})
        self.assertIs(w.occurrences[0].mark.coefficients, w.occurrences[2].mark.coefficients)
        self.assertIs(w.occurrences[1].mark.coefficients, w.occurrences[3].mark.coefficients)
        self.assertIs(w.occurrences[0].source, w.occurrences[1].target)
        with self.assertRaises(TypeError):
            w.target_point[5] = 0

    def test_p05_before_nilpotent_reduction(self):
        e = self.e
        w = realize_word((5, 11, 5, 11), {5: e, 11: e}, self.marks)
        z = realize_word((5, 5, 11, 11), {5: e, 11: e}, self.marks)
        a, b = shift(5, e), shift(11, e)
        r = self.marks[5].beta.value * self.marks[11].beta.inverse
        ri = self.marks[5].beta.inverse * self.marks[11].beta.value
        k = cup_comparison(w, z)
        self.assertEqual(w.source_point, z.source_point)
        self.assertEqual(k, Matrix2(e**3*b*r**2, 0, 0, e*a**2*b*ri**2))
        self.assertEqual(k.det(), e**4*a**2*b**2)
        self.assertEqual(z.matrix @ k, w.matrix.scale(z.tate_multiplier))
        reduced = k.truncate(5)
        self.assertEqual((reduced.a.order(), reduced.d.order()), (3, 1))
        expected = (5**5-5)**2 * (11**11-11)**2 * e**4
        self.assertEqual(reduced.det().truncate(5), expected)
        self.assertEqual(k.truncate(4).det().truncate(4), 0)

    def test_order_is_visible_at_a_singular_leg(self):
        point = {5: L(0), 11: L(1)}
        w = realize_word((5, 11), point, self.marks)
        z = realize_word((11, 5), point, self.marks)
        self.assertNotEqual(w.matrix, z.matrix)
        self.assertNotEqual(w.matrix.a, 0)
        self.assertEqual(w.matrix.d, 0)
        self.assertEqual(z.matrix.a, 0)
        self.assertNotEqual(z.matrix.d, 0)
        self.assertEqual(w.source.rank, 2)
        self.assertEqual(z.source.rank, 2)

    def test_independent_volumes_in_cup_comparison(self):
        e = self.e
        w = realize_word((5,), {5: e}, self.marks,
                         [LineIsometry(Unit(F(2), F(1, 2)), 1, 4)])
        z = realize_word((5,), {5: e}, self.marks,
                         [LineIsometry(Unit(F(3), F(1, 3)), 1, 9)])
        k = cup_comparison(w, z)
        self.assertEqual(k, IDENTITY.scale(F(2, 3)*(-e)))
        self.assertEqual(z.matrix @ k, w.matrix.scale(z.tate_multiplier))
        self.assertEqual(z.source.volume*k.det(),
                         z.tate_multiplier*w.tate_multiplier*w.source.volume)
        self.assertNotEqual(z.matrix.adjugate() @ w.matrix, k)

    def test_pairings_and_scaled_composition(self):
        marks = self.marks
        point = {5: self.e, 7: self.e+1, 11: self.e}
        w = realize_word((5, 11, 7), point, marks)
        z = realize_word((11, 5, 7), point, marks)
        t = realize_word((7, 5, 11), point, marks)
        kzw, ktz, ktw = cup_comparison(w, z), cup_comparison(z, t), cup_comparison(w, t)
        self.assertEqual(ktz @ kzw, ktw.scale(z.tate_multiplier))
        v, u = (1+self.e, self.e), (self.e**2, 1-self.e)
        self.assertEqual(wedge(kzw.apply(v), kzw.apply(u)),
                         w.tate_multiplier*z.tate_multiplier*wedge(v, u))

    def test_o05_marking_and_presentation_transport(self):
        b = self.marks[5].beta
        q = o05_mark(b)
        a = edge_matrix(5, self.e, b)
        normalized = Matrix2(0, self.e, 1, 0)
        self.assertEqual(q @ a, normalized @ q)
        v, w = (1, self.e), (self.e, 1)
        self.assertEqual(-b.value*wedge(q.apply(v), q.apply(w)), wedge(v, w))
        c = F(2)
        shifted_beta = Unit(c*c*b.value, F(1, 4)*b.inverse)
        back = Matrix2(1/c, 0, 0, c)
        self.assertEqual(q @ back, o05_mark(shifted_beta).scale(c))
        self.assertNotEqual(q @ back, o05_mark(shifted_beta))

    def test_marks_apply_coefficient_maps(self):
        coefficients = CoefficientMap("Q-to-universal", "Q", "R", L)
        marks = {5: PrimeMark(5, Unit(F(2), F(1, 2)), coefficients)}
        w = realize_word((5,), {5: self.e}, marks)
        self.assertEqual(w.matrix, Matrix2(0, L(2), self.e*F(1, 2), 0))
        self.assertIs(w.occurrences[0].mark.coefficients, coefficients)

    def test_empty_word_and_invalid_inputs(self):
        w = realize_word((), {5: self.e}, self.marks)
        self.assertEqual(w.matrix, IDENTITY)
        self.assertEqual(w.source, w.target)
        self.assertEqual(w.tate_multiplier, 1)
        with self.assertRaises(ValueError):
            Unit(2, 1)
        with self.assertRaises(TypeError):
            L(0.1)
        with self.assertRaises(ZeroDivisionError):
            LineIsometry(target_square=0, source_square=0)
        with self.assertRaises(ValueError):
            PrimeMark(9, Unit(1, 1), self.marks[5].coefficients)
        with self.assertRaises(ValueError):
            LineIsometry(Unit(2, F(1, 2)), 1, 1)
        with self.assertRaises(ValueError):
            realize_word((5, 11), {5: self.e, 11: self.e}, self.marks,
                         [LineIsometry(Unit(2, F(1, 2)), 1, 4), LineIsometry()])


if __name__ == "__main__":
    unittest.main()
