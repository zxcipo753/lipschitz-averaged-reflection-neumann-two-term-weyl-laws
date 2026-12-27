# Averaged reflection and sharp Weyl counts on Lipschitz domains

[Peiwei Wu](https://orcid.org/0009-0008-3096-1669) and [Qian Peng](https://orcid.org/0009-0009-2486-2485) · December 28, 2026  
Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

[Preprint](main.pdf) · [LaTeX source](main.tex) · [Verification program](verify.py) · [Citation](CITATION.cff) · [Checksums](SHA256SUMS.txt)

## Results and hypotheses

Let $N_B(R)$ count eigenfrequencies at most $R$, with multiplicities, for the Dirichlet or Neumann Laplacian on a bounded nonempty Lipschitz open set $\Omega\subset\mathbb R^d$, $d\ge2$. Put $m=d-1$, $c_j=|B^j|/(2\pi)^j$, $\epsilon_D=-1$ and $\epsilon_N=1$.

**On every such set**, Theorem 4 gives, with $I_m=\int_0^{\pi/2}\cos^m t\,dt$,

$$
\liminf_{R\to\infty}\epsilon_B\frac{N_B(R)-c_d|\Omega|R^d}{R^m}
\ge \left(\frac14-\min\left\{\frac18,\frac{I_m}{2\pi}\right\}\right)c_m|\partial\Omega|
\ge \frac{c_m}{8}|\partial\Omega|,
$$

strictly exceeding $c_m|\partial\Omega|/8$ for every $d\ge4$ (as $I_3=2/3<\pi/4$) and approaching $c_m|\partial\Omega|/4$ as $d\to\infty$.

Both strict Pólya signs follow at sufficiently high frequency. The threshold may depend on the domain.

**Under regular periodic nullity**, Theorem 3 gives the unsmoothed asymptotic

$$
N_B(R)=c_d|\Omega|R^d+\epsilon_B\frac{c_m}{4}|\partial\Omega|R^m+o(R^m).
$$

Both results also hold with strict frequency cutoffs. Nullity means that the union of the regular periodic states has zero Liouville measure. The paper does not establish the quarter coefficient unconditionally for arbitrary fixed Lipschitz domains.

## Reading guide

| Question | Argument |
| --- | --- |
| Which ensembles reflect specularly? | Theorems 1–2 and Sections 2–7 give the jump equation, remove the exceptional trace subspace and prove transport under the additional differentiated bounds. |
| How do returns affect the sharp step? | Sections 8–12 combine the boundary collar with positive frequency windows and exclude triangular returns up to a null set. |
| When is periodic nullity available? | Section 13 gives a criterion using the distribution of normals. Section 15 proves almost-sure and residual conclusions for varying embeddings of a fixed initial table. Neither conclusion singles out the undeformed table. |
| How large is the physical trace? | Sections 16 and 18–20 give the boundary energy and the Jacobi representation. Theorem 12 in Section 22 gives the cubic tail and the ball constant. |
| Why is nullity at each fixed time insufficient for the scalar argument? | Sections 14, 17 and 21 describe the phase relation and translated counts. Theorem 13 in Section 23 constructs integer spectra with synchronized phases. The construction gives no geometric counterexample. |

For $T_{R,\tau}=R\gamma(A_N-(R+i\tau)^2)^{-1}$ with $\tau>0$ fixed, including $\tau=1$, the frequency limsup of $R^{-m}\#\{j:s_j(T_{R,\tau})>M\}$ is $O_{\Omega,\tau}(M^{-3})$ for $M\ge1$. The unit ball establishes optimality as $M\to\infty$ **after** the frequency limit. No uniform estimate for a moving threshold is asserted.

## Reproduction

Run from the directory containing the preprint. Check the supplied hashes before rebuilding, since the PDF records a creation timestamp.

```sh
shasum -a 256 -c SHA256SUMS.txt
python3 verify.py
tectonic main.tex
```

The program uses Python 3.8 or later with SymPy, NumPy and mpmath. The full run was tested with SymPy 1.13.3, NumPy 1.24.4 and mpmath 1.3.0. Keep assertions enabled. Run `python3 verify.py --exact-only` for the rational and symbolic subset with SymPy.

- Exact tests cover inclined graphs, rectangular trace ranks, longitudinal translation, triangle differentials, phase shifts, pressure identities, polynomial jets, Jacobi recurrences and Fejér coefficients.
- Numerical tests sample a reentrant polygon, finite rough graphs, the square resolvent, finite Jacobi matrices, the ball integral and smooth period distributions. They use floating-point or multiprecision tolerances.
- The proofs of compactness, boundary limits, transport, nullity, quantile rounding and spectral asymptotics are analytic. The program checks selected identities and examples. It does not certify the continuum arguments.

## Lean 4 Stage-1 formalization archive (`v1.1.0`)

The archive `lipschitz-averaged-reflection-weyl-lean4-v110.tar.gz` accompanies this release with a Stage-1 Lean 4 formalization of the 53-theorem finite algebraic, projection, and spectral-tail core (12,674 declarations independently checked under `lake --wfail build`, `lean4checker`, and `nanoda_bin` using only standard axioms `propext`, `Classical.choice`, `Quot.sound`; continuum billiard propagation and Weyl counting remain in the manuscript). Full scope boundaries are documented in `LEAN_BUNDLE/SCOPE.md`.
