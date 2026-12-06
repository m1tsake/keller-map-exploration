# Exploring Low-Dimensional Cubic Keller Maps

Independent reconstruction, homogenization, and reduction obstructions — 2026-12-06.

[中文研究笔记](notes/research.zh.md) · [Detailed sparse-slice classification (Chinese)](notes/keller_stage_final/README.md) · [独立推导与来源说明](notes/independent-construction.zh.md)

Starting from the three-dimensional seed announced by Levent Alpöge in July 2026, we derived an explicit ten-dimensional cubic map, homogenized it, and explored further dimension reductions.

A Keller map here means a polynomial map over a characteristic-zero field with nonzero constant Jacobian determinant. All explicit maps have rational coefficients and exhibit distinct rational points in a common fiber, so they are noninjective over both R and C (and indeed over any characteristic-zero field).

## Results

| Dimension | Degree / form | Result |
|---:|---|---|
| 10 | 3 | Explicit map; determinant −2; 49 monomials; three rational preimages of one point |
| 18 | identity + homogeneous cubic | Explicit map; determinant 1; 52 nonlinear monomials; three rational preimages |
| 9 | 4 | Explicit map by eliminating the H carrier; determinant −2 |
| 8 | 4 | Explicit map by eliminating H and B; determinant −2 |
| 9 | 3 | Not constructed; exact obstructions to specific completion and carrier-extension strategies |
| 17 | identity + homogeneous cubic | Not constructed; archived computer-assisted classification for support ≤ 3 slices of the fixed 18D map |

Neither dimension minimality nor novelty of any result is asserted. In particular, the sparse-slice classification is a claim about one fixed map in one fixed coordinate system, not about all 17-dimensional maps. It is included with the original proof scripts and logs; the whole classification has not been rerun during this compilation.

## Construction in brief

Write $t=xy$, $U=(1+t)^2z+y^2(4+3t)$, and start from

$$f=((1+t)U,\ y+3xU,\ 2x-3x^2y-x^3z).$$

The determinant is −2. Introduce seven auxiliary coordinates and make triangular changes on the input and output of $f\times\mathrm{Id}_7$. The key is to reuse auxiliary expressions across multiple components, and cancel degree-four and higher terms before expanding. The result is the explicit cubic map in `certificates/keller_cubic_10_standalone.py`. The detailed formulas and the determinant argument appear in the Chinese research note.

Normalize the linear part of the cubic map, write $g(X)=X+Q(X)+MC(X)$ with seven independent cubic components, and use

$$F(X,u,s)=(X+sQ(X)+s^2Mu,\ u-C(X),\ s).$$

Every nonlinear term has degree three. The Schur complement is $Jg(sX)$; hence the determinant is 1. The original fiber lifts by $X\mapsto(X,C(X),1)$.

## Reproduce

Use Python 3 and install the dependencies:

```sh
python -m pip install -r requirements.txt
python certificates/keller_cubic_10_standalone.py
python certificates/keller_quartic_9.py
python notes/keller_stage_final/keller_homogeneous_18.py
python certificates/keller_9d_cubic_completion.py
python certificates/keller_quartic_8_carrier_obstruction.py
```

Other scoped obstructions are in `certificates/`. To reproduce the archived support-≤3 classification, run from its own directory:

```sh
cd notes/keller_stage_final
python verify_all.py
```

`experiments/` contains earlier exploratory scans, not a list of established theorems. Some use finite parameter grids or modular filters; these cannot by themselves exclude all complex parameters. Exact inconsistent linear systems over Q, by contrast, remain inconsistent over C. The random seed 8671 is used to select candidate certificate points, not as a probabilistic assumption in exact rank proofs. Do not run Python with `-O`, which disables assertions.

See [verification status](notes/verification.md) for what was rerun during assembly. The archived classification uses exact and finite-field calculations with additional algebraic arguments; it has not received independent review.

## Attribution and scope

- Levent Alpöge, original three-dimensional counterexample announcement, July 2026: <https://x.com/__alpoge__/status/2079028340955197566>.
- Independent formal verification of the seed: [Archive of Formal Proofs](https://devel.isa-afp.org/entries/Jacobian_Counterexample.html).
- Background on constructive cubic reduction: H. Bass, E. H. Connell, D. Wright, *The Jacobian conjecture: reduction of degree and formal expansion of the inverse*, Bull. Amer. Math. Soc. 7 (1982), 287–330.

Research was steered by a human user and developed with ChatGPT assistance. The symbolic checks are provided for inspection and independent reproduction. Corrections and counterexamples to the scoped claims are welcome.

## License

- The project's original Python code is licensed under the [GNU General Public License, version 3 only](LICENSE) (`GPL-3.0-only`). This includes excerpts from those scripts in the documentation.
- The original documentation in this README and the Markdown files under `notes/` is licensed under [Creative Commons Attribution 4.0 International](LICENSES/CC-BY-4.0.txt) (`CC BY 4.0`). For attribution, credit [m1tsake / Keller Map Exploration](https://github.com/m1tsake/keller-map-exploration).

Third-party material is governed by its own terms.
