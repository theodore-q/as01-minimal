# AS01 minimal

A small executable model of the ordinary marked correspondence data in the
AS01 elliptic candidate. Python 3.10+, standard library only.

The underlying curve is **E: y² = x³ + 1 over Z[1/6]**. The model retains
ordered prime occurrences, their coefficient maps, shifted intermediate
points, full free sources, quadratic line isometries, separate source and
target volumes, and the cup-defined comparison at singular legs.

## Run

```sh
python3 as01.py
python3 -m unittest -v
```

The demo rebuilds P05's words `(5,11,5,11)` and `(5,5,11,11)`. It computes
their comparison before applying a nilpotent quotient, and prints diagonal
epsilon orders `(3, 1)` and determinant order `4` modulo epsilon^5.

## Use

```python
from as01 import Laurent, cup_comparison, realize_word, symbolic_marks

epsilon = Laurent.variable("epsilon")
marks = symbolic_marks()
point = {5: epsilon, 11: epsilon}
w = realize_word((5, 11, 5, 11), point, marks)
z = realize_word((5, 5, 11, 11), point, marks)
k = cup_comparison(w, z)  # full numerator; no receiving determinant inverted

assert (k.a.order(), k.d.order()) == (3, 1)
assert k.det().truncate(5).order() == 4
assert w.occurrences[0].source is w.occurrences[1].target
```

The default example uses the **universal ring Q[beta_p^±1, epsilon]**.
These variables are not computed p-adic periods or an embedding of Q5
into Q11. Actual coefficient units and ring maps can be supplied through
`PrimeMark`, `Unit` and `CoefficientMap`. The caller is responsible for
providing genuine ring homomorphisms into the common ambient ring.

## Mathematical convention

Words start at the target. The product is A1 A2 ... Am, and each occurrence
uses the point reached by all preceding source substitutions. A p-edge
changes only its own coordinate by `x_p -> (x_p+p)^p-p`.

In aligned trace-one frames, inert p=2 mod3 has matrix
`[[0,beta_p],[x_p/beta_p,0]]`; split p=1 mod3 has matrix
`[[-x_p/beta_p,0],[0,beta_p]]`. Its determinant and relative Tate
multiplier are `-x_p`. A quadratic line isometry with coefficient a scales
the matrix by a and satisfies `q_target*a²=q_source`.

The full source stays free of rank two even where the matrix loses rank.
The code never replaces that source by its image. Comparison uses the
marked cup forms: `K=(q_target/q_source(z))*adj(Z)*W`, so
`Z*K=d_z*W`. This retains independent volume coefficients and the scale
at singular points. The normalized comparison requires additional
invertibility; it is not silently substituted for this numerator.

`candidate.json` states the curve, frames, O05 convention and scope.
`PROVENANCE.json` pins the source documents used for this extraction.

## Proof boundary

This package implements the **ordinary incidence algebra**. It does not
implement a general prismatic cohomology theory, semilinear graph
realization, geometric descent, complex-period evaluation or the open
bad-place extension at 2 and 3.

The parent project gives a written marked realization for a fixed elliptic
section over Z[1/6], supported by conditional Lean algebra. Its geometric
comparison and descent inputs are external to these executable files.
The Python tests are exact regressions, not a replacement for those proofs.
Originality and independent specialist assessment remain open questions.

There are no research dashboards, credentials, historical bundles or local
machine paths in this export. No software license has yet been selected.
