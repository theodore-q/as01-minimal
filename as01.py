"""AS01's ordinary marked correspondence model. Python standard library only.

Scalars are duck typed. CoefficientMap.apply must be a ring homomorphism;
the caller supplies that mathematical input. No p-adic embedding is inferred.
"""

from dataclasses import dataclass
from fractions import Fraction
from math import isqrt
from types import MappingProxyType


class Laurent:
    """Exact sparse Q[variables^+-1], without a nilpotent quotient.

    truncate() is an explicit later operation. Inverses are implemented only
    for nonzero monomials, the units of this universal coefficient ring.
    """

    def __init__(self, terms=0):
        if isinstance(terms, float):
            raise TypeError("Use Fraction for an exact rational scalar")
        if not isinstance(terms, dict):
            terms = {(): Fraction(terms)}
        clean = {}
        for monomial, coefficient in terms.items():
            powers = {}
            for name, exponent in monomial:
                powers[name] = powers.get(name, 0) + exponent
            key = tuple(sorted((n, e) for n, e in powers.items() if e))
            clean[key] = clean.get(key, Fraction(0)) + Fraction(coefficient)
        self._terms = {k: v for k, v in clean.items() if v}

    @classmethod
    def variable(cls, name):
        return cls({((name, 1),): 1})

    @staticmethod
    def _coerce(other):
        if isinstance(other, Laurent):
            return other
        if isinstance(other, (int, Fraction)):
            return Laurent(other)
        raise TypeError("Use an exact integer, Fraction or Laurent scalar")

    def __add__(self, other):
        terms = dict(self._terms)
        for k, v in self._coerce(other)._terms.items():
            terms[k] = terms.get(k, Fraction(0)) + v
        return Laurent(terms)

    __radd__ = __add__

    def __neg__(self):
        return Laurent({k: -v for k, v in self._terms.items()})

    def __sub__(self, other):
        return self + -self._coerce(other)

    def __rsub__(self, other):
        return self._coerce(other) + -self

    def __mul__(self, other):
        terms = {}
        for k, v in self._terms.items():
            for l, w in self._coerce(other)._terms.items():
                key = tuple(k) + tuple(l)
                terms[key] = terms.get(key, Fraction(0)) + v * w
        return Laurent(terms)

    __rmul__ = __mul__

    def __pow__(self, n):
        if not isinstance(n, int):
            raise TypeError("Integer exponent required")
        if n < 0:
            if len(self._terms) != 1:
                raise ValueError("Only nonzero monomials are invertible here")
            (m, c), = self._terms.items()
            return Laurent({tuple((v, e * n) for v, e in m): c ** n})
        out, base = Laurent(1), self
        while n:
            if n % 2:
                out = out * base
            base = base * base
            n //= 2
        return out

    def __eq__(self, other):
        try:
            return self._terms == self._coerce(other)._terms
        except TypeError:
            return False

    def __repr__(self):
        if not self._terms:
            return "0"
        return " + ".join(
            str(c) + ("*" + "*".join(f"{v}^{e}" for v, e in m) if m else "")
            for m, c in sorted(self._terms.items())
        )

    def order(self, variable="epsilon"):
        return min((dict(m).get(variable, 0) for m in self._terms), default=None)

    def truncate(self, precision, variable="epsilon"):
        if precision < 1:
            raise ValueError("Precision must be positive")
        if any(dict(m).get(variable, 0) < 0 for m in self._terms):
            raise ValueError("Cannot impose a nilpotent quotient on an invertible variable")
        return Laurent({m: c for m, c in self._terms.items()
                        if dict(m).get(variable, 0) < precision})


def scalar_inverse(value):
    inverse = Fraction(1, value) if isinstance(value, (int, Fraction)) else value ** -1
    if value * inverse != 1 or inverse * value != 1:
        raise ValueError("A volume coefficient must be a unit")
    return inverse


@dataclass(frozen=True)
class Unit:
    value: object
    inverse: object

    def __post_init__(self):
        if self.value * self.inverse != 1 or self.inverse * self.value != 1:
            raise ValueError("The supplied unit and inverse do not multiply to one")


@dataclass(frozen=True)
class Matrix2:
    a: object
    b: object
    c: object
    d: object

    def __matmul__(self, other):
        return Matrix2(self.a * other.a + self.b * other.c,
                       self.a * other.b + self.b * other.d,
                       self.c * other.a + self.d * other.c,
                       self.c * other.b + self.d * other.d)

    def det(self):
        return self.a * self.d - self.b * self.c

    def adjugate(self):
        return Matrix2(self.d, -self.b, -self.c, self.a)

    def scale(self, scalar):
        return Matrix2(*(scalar * x for x in (self.a, self.b, self.c, self.d)))

    def apply(self, vector):
        x, y = vector
        return self.a * x + self.b * y, self.c * x + self.d * y

    def truncate(self, precision, variable="epsilon"):
        return Matrix2(*(x.truncate(precision, variable) if isinstance(x, Laurent) else x
                         for x in (self.a, self.b, self.c, self.d)))


IDENTITY = Matrix2(1, 0, 0, 1)


def wedge(v, w):
    return v[0] * w[1] - v[1] * w[0]


@dataclass(frozen=True)
class CoefficientMap:
    name: str
    source: str
    target: str
    apply: object

    def map_unit(self, unit):
        return Unit(self.apply(unit.value), self.apply(unit.inverse))


@dataclass(frozen=True)
class PrimeMark:
    prime: int
    beta: Unit
    coefficients: CoefficientMap

    def __post_init__(self):
        p = self.prime
        if p < 5 or any(p % d == 0 for d in range(2, isqrt(p) + 1)):
            raise ValueError("The core model uses good primes p >= 5")


@dataclass(frozen=True)
class LineIsometry:
    coefficient: Unit = Unit(1, 1)
    target_square: object = 1
    source_square: object = 1

    def __post_init__(self):
        scalar_inverse(self.target_square)
        scalar_inverse(self.source_square)
        if self.target_square * self.coefficient.value ** 2 != self.source_square:
            raise ValueError("The quadratic line isometry does not preserve its marking")


@dataclass(frozen=True)
class FreeSource:
    """An abstract free rank-two module, retained even at a singular leg."""
    name: str
    volume: object = 1
    frame: tuple = ("omega", "eta")
    rank: int = 2

    def __post_init__(self):
        scalar_inverse(self.volume)


@dataclass(frozen=True)
class Occurrence:
    mark: PrimeMark
    target_point: object
    source_point: object
    target: FreeSource
    source: FreeSource
    line_isometry: LineIsometry
    matrix: Matrix2
    tate_multiplier: object


@dataclass(frozen=True)
class Word:
    occurrences: tuple
    matrix: Matrix2
    target_point: object
    source_point: object
    target: FreeSource
    source: FreeSource
    tate_multiplier: object


def shift(prime, x):
    return (x + prime) ** prime - prime


def edge_matrix(prime, x, beta):
    if prime % 3 == 2:
        return Matrix2(0, beta.value, x * beta.inverse, 0)
    return Matrix2(-x * beta.inverse, 0, 0, beta.value)


def realize_word(primes, point, marks, line_isometries=None, volume=1):
    """Words start at the target; the composite is A1 @ ... @ Am.

    Each later occurrence sees the state reached after earlier source
    substitutions. All coefficient images live in one declared ambient ring.
    This is ordinary incidence, with identity ambient scalar action.
    """
    primes = tuple(primes)
    isometries = tuple(line_isometries) if line_isometries is not None else (
        LineIsometry(),) * len(primes)
    if len(isometries) != len(primes):
        raise ValueError("Supply one quadratic isometry per occurrence")
    ambient = {marks[p].coefficients.target for p in primes}
    if len(ambient) > 1:
        raise ValueError("Coefficient maps must have the same declared target")
    state = dict(point)
    root_point = MappingProxyType(dict(state))
    root = endpoint = FreeSource("N0", volume)
    product, multiplier, occurrences = IDENTITY, 1, []
    for i, (p, iso) in enumerate(zip(primes, isometries)):
        mark = marks[p]
        if mark.prime != p:
            raise ValueError("PrimeMark does not match its occurrence")
        if iso.target_square != endpoint.volume:
            raise ValueError("Quadratic frames disagree at an intermediate vertex")
        before = MappingProxyType(dict(state))
        x = state[p]
        beta = mark.coefficients.map_unit(mark.beta)
        matrix = edge_matrix(p, x, beta).scale(iso.coefficient.value)
        state[p] = shift(p, x)
        after = MappingProxyType(dict(state))
        source = FreeSource(f"N{i + 1}", iso.source_square)
        occurrences.append(Occurrence(mark, before, after, endpoint, source, iso, matrix, -x))
        product = product @ matrix
        multiplier = multiplier * -x
        endpoint = source
    return Word(tuple(occurrences), product, root_point, MappingProxyType(dict(state)),
                root, endpoint, multiplier)


def cup_comparison(w, z):
    """Map source(w) -> source(z) over their shared marked target.

    The coefficient in adj(Z) W is q_target/q_source(z). Only these
    volume coefficients are inverted; the receiving determinant is retained.
    """
    if w.target_point != z.target_point or w.target.volume != z.target.volume:
        raise ValueError("Comparisons require the same marked target")
    q = z.source.volume
    inverse = scalar_inverse(q)
    return (z.matrix.adjugate() @ w.matrix).scale(z.target.volume * inverse)


def o05_mark(beta):
    return Matrix2(0, 1, beta.inverse, 0)


def symbolic_marks(primes=(5, 7, 11)):
    """Universal unit variables, not invented digits of geometric periods."""
    ring = "Q[beta_p^+-1,epsilon]"
    out = {}
    for p in primes:
        b = Laurent.variable(f"beta{p}")
        coefficients = CoefficientMap(f"universal-{p}", ring, ring, lambda value: value)
        out[p] = PrimeMark(p, Unit(b, b ** -1), coefficients)
    return out


def demo():
    epsilon = Laurent.variable("epsilon")
    marks = symbolic_marks()
    point = {5: epsilon, 11: epsilon}
    w = realize_word((5, 11, 5, 11), point, marks)
    z = realize_word((5, 5, 11, 11), point, marks)
    k = cup_comparison(w, z).truncate(5)
    print("AS01 ordinary marked correspondence model; universal coefficient units")
    print("P05 diagonal epsilon orders:", (k.a.order(), k.d.order()))
    print("P05 determinant epsilon order:", k.det().truncate(5).order())
    print("Sources retained:", w.source.rank, z.source.rank)
    print("Geometric realization inputs and scope: candidate.json")


if __name__ == "__main__":
    demo()
