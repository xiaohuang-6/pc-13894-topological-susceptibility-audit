# Proofs, Archive Audit, and Primary-Source Lattice Verification for PC-13894

This document establishes four exact results supporting our **partial result** submission to `PC-013894` (*Continuum normalization of hot-QCD topological susceptibility across temperatures*), together with a full forensic audit of the 32,768-row archived synthetic sampler (`archive/solve.cpp`, `archive/results_0..3.json.gz`) and a programmatic primary-source audit of six arXiv lattice-QCD papers.

All numerical claims are verified offline by `PYTHONDONTWRITEBYTECODE=1 bash verify.sh` (`scripts/verify_all.py`, `data/verification_results.json`).

---

## 0. Scope and Forensic Audit of the Archived Package

The archived executable source `archive/solve.cpp` simulates i.i.d. integer net topological charges $Q = (N_1^+ - N_1^-) + 2(N_2^+ - N_2^-)$ with $N_1^\pm \sim \mathrm{Poisson}(\lambda(1-b)/2)$ and $N_2^\pm \sim \mathrm{Poisson}(\lambda b/8)$. For `id = 13894`, it sets $b = 0$ identically, $N_t = 6 + 2t$ ($t \in \{0,1,2,3\}$), $V \sim \mathrm{Uniform}(40, 160)$, $\chi_{\mathrm{cont}} = 0.0003 \cdot 300^{U}$ ($U \sim \mathrm{Uniform}(0,1)$), and
$$\frac{\lambda}{V} = \chi_{\mathrm{cont}}\left(1 + \frac{c}{N_t^2}\right), \qquad c = 30 U' - 10 \sim \mathrm{Uniform}(-10, 20).$$
Each shard generates $n = 8{,}192$ independent rows ($32{,}768$ total) with $B = 64$ blocks of $N = 4{,}096$ draws each. There are no gauge links, Dirac operators, quark flavors, or autocorrelation effects.

### Defects Identified in `archive/solve.cpp` and Repaired in `src/solve_fixed.cpp`

1. **Non-portable headers and POSIX extensions:** `#include<bits/stdc++.h>` (GCC-only) and unused `constexpr double pi=M_PI;` (non-ISO C++17). Replaced by standard ISO C++17 headers; compiles cleanly under `-O3 -std=c++17 -Wall -Wextra -Wpedantic -Werror` (OpenMP optional via `#ifdef _OPENMP`).
2. **Dead code and cross-problem branching:** unused `normal_distribution<double> norm` and lambda `G`, unused construction of `poisson_distribution<int> two(1.)` when $b=0$, and an embedded `id == 3736` branch.
3. **Unguarded CLI/I/O and silent `test` trigger:** unchecked `argv[1..3]`, `atoi` UB, unchecked `ofstream`, and `bool test = argc > 4`. Replaced by strict integer parsing (`strtol` + range checks), `task in [0, 255]` seed-collision guard, explicit `test` keyword, and checked writes (6/6 negative CLI checks return exact exit codes `2` or `1`).
4. **Precision truncation:** `setprecision(11)` drops ~6 decimal digits relative to lossless IEEE-754 `double` round-trip (`setprecision(17)`). Across a 64-row, 4-shard replay (`16.8M` Poisson draws), `max_rel = 4.601e-11` is accounted for entirely by `setprecision(11)`.
5. **Cancellation-prone moment and variance formulas:** floating-point `h - 3*(m*m - h)/(N-1)` cancels $O(N\lambda^2)$ when $\lambda$ is large; naive one-pass `y/B - (x/B)^2` with silent `max(0., ...)` loses digits at low CV (our shifted stress test `1e7 + N(0,1)` exhibits a `1.50%` variance error vs. Welford). `src/solve_fixed.cpp` accumulates integer sums $M = \sum Q_k^2$ and $H = \sum Q_k^4$ in exact overflow-checked `int64_t` (with `long double` fallback) and computes block standard errors via Welford's algorithm, with an optional `--c4-correction` flag matching $1/c_4(8)$ to `2.220e-16`.
6. **Zero-cluster degeneracy:** $b = 0$ and `charge2_true = 0` identically on all `32,768` rows, so `archive/solve.cpp` never exercises the $|Q|=2$ cluster branch. Our replay verifies `id = 3736` separately (`|mean(z_y)| = 0.2452` on 32 rows).

### Full 32,768-Row Archive Statistics

| Shard | $N_t$ | Mean $\lambda/(V\chi_{\mathrm{cont}})$ (Theory) | Mean $c$ (Theory $5.0$) | Std $c$ (Theory $\sqrt{75} = 8.6603$) |
|---:|---:|---:|---:|---:|
| 0 | 6 | `1.140448` (`1.138889`) | `5.0561` | `8.6631` |
| 1 | 8 | `1.076827` (`1.078125`) | `4.9170` | `8.6873` |
| 2 | 10 | `1.049358` (`1.050000`) | `4.9358` | `8.6988` |
| 3 | 12 | `1.034831` (`1.034722`) | `5.0157` | `8.6625` |

Global parameters span $\lambda \in [0.01057, 20.22456]$, zero non-positive SEs occur, and `16,698 / 32,768` rows have `charge2_observed < 0`.

---

## Theorem 1: Exact Zero-Mean $h$-Statistics, Variance Wall, Rare-Sector Trap, and Skewness-Induced $t$-Bias

**Statement.** Let $Q_1, \dots, Q_N$ be i.i.d. symmetric random variables ($Q \stackrel{d}{=} -Q$) with finite eighth moment $\mu_8 = \mathbb{E}[Q^8]$ and even moments $\mu_{2r} = \mathbb{E}[Q^{2r}]$. Define $M = \sum_{k=1}^N Q_k^2$, $H = \sum_{k=1}^N Q_k^4$, and for volume $V > 0$,
$$\hat{k}_2 = \frac{M}{NV}, \qquad \hat{k}_4 = \frac{H - 3(M^2 - H)/(N-1)}{NV}, \qquad \hat{y} = \frac{\hat{k}_4 - \hat{k}_2}{12}.$$
Then for all $N \ge 2$:

1. **Exact unbiasedness.** $\mathbb{E}[\hat{k}_2] = \kappa_2(Q)/V$ and $\mathbb{E}[\hat{k}_4] = \kappa_4(Q)/V$.
2. **Exact finite-sample covariance.** With $\hat{\kappa}_2 = V\hat{k}_2$, $\hat{\kappa}_4 = V\hat{k}_4$:
   $$\mathrm{Var}(\hat{\kappa}_2) = \frac{\mu_4 - \mu_2^2}{N}, \qquad \mathrm{Cov}(\hat{\kappa}_2, \hat{\kappa}_4) = \frac{\mu_6 - 7\mu_4\mu_2 + 6\mu_2^3}{N},$$
   $$\mathrm{Var}(\hat{\kappa}_4) = \frac{(N-1)(\mu_8 - \mu_4^2 - 12\mu_6\mu_2 + 12\mu_4\mu_2^2) + 18(\mu_4^2 - 4\mu_4\mu_2^2 + 3\mu_2^4) + 36N\mu_2^2(\mu_4 - \mu_2^2)}{N(N-1)}.$$
3. **Skellam-cluster cumulant inversion.** For $Q = (N_1^+ - N_1^-) + 2(N_2^+ - N_2^-)$ with $N_1^\pm \sim \mathrm{Poisson}(\lambda(1-b)/2)$ and $N_2^\pm \sim \mathrm{Poisson}(\lambda b/8)$, every even cumulant obeys
   $$\kappa_{2r}(Q) = \lambda\bigl[1 + (4^{r-1} - 1)b\bigr] \qquad (r \ge 1),$$
   so $\mathbb{E}[\hat{k}_2] = \lambda/V$ and $\mathbb{E}[\hat{y}] = \lambda b/(4V) = \chi_{|Q|=2}$ identically.
4. **Pure-Skellam ($b=0$) variance polynomial and strict large-$V_4\chi$ variance wall.** At $b = 0$,
   $$V^2 \mathrm{Var}(\hat{y}) = \frac{\lambda^2\bigl[(4N + 8)\lambda^2 + 12N\lambda + 6N - 3\bigr]}{24 N (N - 1)} \xrightarrow{N\to\infty} \frac{\lambda^2(2\lambda^2 + 6\lambda + 3)}{12 N}.$$
   In the **leading small-$b$ regime $b \ll \min(1, \lambda)$** (fixed $\lambda > 0$ with $b \to 0^+$, so the $b\lambda/4$ Poisson shot-noise term below is negligible relative to $\lambda^2/4$) and fixed total sample count $M_{\mathrm{tot}} = BN$ (large $N$), the single-shot signal-to-noise ratio satisfies
   $$\frac{\mathrm{SNR}(\hat{y})}{b\sqrt{M_{\mathrm{tot}}}} \simeq \frac{\sqrt{3}}{2\sqrt{2\lambda^2 + 6\lambda + 3}}, \qquad \frac{d(\mathrm{SNR}^2)}{d\lambda} \propto -3(2\lambda + 3) < 0 \;\;\forall \lambda > 0.$$
   Only in this $b \ll \min(1, \lambda)$ limit is the fixed-$M_{\mathrm{tot}}$ SNR strictly decreasing in $\lambda = V_4\chi$ with supremum $1/2$ as $\lambda \to 0^+$ (after taking $b \to 0^+$ first), dropping to half that ceiling at $\lambda_{1/2} = \frac{-3 + \sqrt{27}}{2} \approx 1.098076211353316$ and collapsing as $\frac{\sqrt{6}}{4\lambda} b\sqrt{M_{\mathrm{tot}}}$ for $\lambda \gg 1$. For general $b > 0$,
   $$\lim_{N\to\infty} N V^2 \mathrm{Var}(\hat{y}) = \frac{b\lambda}{4} + \frac{\lambda^2}{4}\left(1 + 11b + \frac{17}{2}b^2\right) + \frac{\lambda^3}{2}(1 + 3b) + \frac{\lambda^4}{6}.$$
   Consequently, for **any fixed $b > 0$** at fixed sample count $M_{\mathrm{tot}}$, the $b\lambda/4$ shot-noise term dominates as $\lambda \to 0^+$, so $\mathrm{SNR}(\hat{y})/(b\sqrt{M_{\mathrm{tot}}}) = \sqrt{\lambda/(4b)}(1 + O(\lambda)) \to 0$ (the limits do not commute: $\lim_{\lambda\to 0^+}\lim_{b\to 0^+} = 1/2$ vs. $\lim_{b\to 0^+}\lim_{\lambda\to 0^+} = 0$). Differentiating the exact general-$b$ expression gives a numerator proportional to $-g(\lambda)$ with $g(\lambda) = 4\lambda^3 + 6(1+3b)\lambda^2 - 3b$; since $g(0) = -3b < 0$, $g'(\lambda) > 0$ for all $\lambda > 0$, and $g(\sqrt{b/2}) = \sqrt{2}\,b^{3/2} + 9b^2 > 0$, the fixed-$M_{\mathrm{tot}}$ SNR has a **unique interior global maximum** $\lambda_*(b) \in (0, \sqrt{b/2})$ with $\lambda_*(b) \sim \sqrt{b/2}$ as $b \to 0^+$ (for example, at $b = 0.01$, $\lambda_* = 0.068185$, peaking at $\mathrm{SNR}/(b\sqrt{M_{\mathrm{tot}}}) = 0.422416$ before falling to $0.149988$ at $\lambda = 0.001$). By contrast, at fixed total spacetime-volume cost $C_{\mathrm{vol}} = M_{\mathrm{tot}}\lambda$, $\mathrm{SNR}^2/C_{\mathrm{vol}} = \frac{3b^2}{2[6b + 3\lambda(17b^2+22b+2) + 12\lambda^2(3b+1) + 4\lambda^3]}$ remains strictly decreasing in $\lambda$ for **all** $b \ge 0$ and $\lambda > 0$ (sub-volume decomposition strictly increases power up to boundary effects).
5. **Rare-sector false-DIGA trap.** Any symmetric distribution supported on $Q \in \{0, \pm 1\}$ with $\mathbb{P}(|Q| = 1) = 2p$ satisfies
   $$b_2 = -\frac{\mu_4 - 3\mu_2^2}{12\mu_2} = -\frac{1}{12} + \frac{p}{2}, \qquad V\,\mathbb{E}[\hat{y}] = -p^2 < 0.$$
   Hence $b_2 \to -1/12$ as $p \to 0$ even without Poisson/DIGA $|Q| \ge 2$ fluctuations (corroborating `arXiv:2609.21907`).
6. **Finite-$B$ Jensen and Edgeworth skewness biases on block Student-$t$ ratios.** For Gaussian block means, $\mathbb{E}[\widehat{\mathrm{SE}}] = c_4(B)\,\mathrm{SE}$ with $c_4(B) = \sqrt{\frac{2}{B-1}}\frac{\Gamma(B/2)}{\Gamma((B-1)/2)}$ ($c_4(64) = 0.996040$, $c_4(8) = 0.965030$). For right-skewed, leptokurtic block estimators $\hat{y}_j$, the sample standard error correlates positively with $\bar{y}$, inducing a negative Edgeworth mean bias $\mathbb{E}[t_B] = -\gamma_1(\bar{y})/2 + O(B^{-3/2})$ and kurtosis-enhanced downward SE bias $\mathbb{E}[s_B]/\sigma \approx 1 - (2 + \gamma_2(\hat{y}_j))/(8B)$.

**Proof.**
(1) By symmetry all odd moments vanish, so $\kappa_2 = \mu_2$ and $\kappa_4 = \mu_4 - 3\mu_2^2$. Since $M^2 - H = \sum_{k\ne \ell} Q_k^2 Q_\ell^2$ contains $N(N-1)$ independent pairs, $\mathbb{E}[(M^2-H)/(N(N-1))] = \mu_2^2$, proving unbiasedness of $\hat{\kappa}_2$ and $\hat{\kappa}_4$.

(2) Write $\hat{\kappa}_4 = T_1 - 3 T_2$ with $T_1 = H/N$ and $T_2 = (M^2 - H)/(N(N-1))$. Direct combinatorial counting over index pairs $(i,j)$ and $(k,\ell)$ yields: $\mathrm{Var}(T_1) = (\mu_8 - \mu_4^2)/N$; $\mathrm{Cov}(T_1, T_2) = 2(\mu_6\mu_2 - \mu_4\mu_2^2)/N$ (each ordered pair $(j,k)$ intersects $i$ in 2 ways); and
$$\mathbb{E}[(M^2-H)^2] = 2N(N-1)\mu_4^2 + 4N(N-1)(N-2)\mu_4\mu_2^2 + N(N-1)(N-2)(N-3)\mu_2^4.$$
Similarly $\mathbb{E}[\hat{\kappa}_2\hat{\kappa}_4] = (N\mu_6 + N(N-1)\mu_2\mu_4)/N^2 - 3(2\mu_4\mu_2 + (N-2)\mu_2^3)/N$. Simplifying in SymPy gives the exact formulas above.

(3) The cumulant-generating function is $K_Q(t) = \lambda(1-b)(\cosh t - 1) + \frac{\lambda b}{4}(\cosh 2t - 1)$. Expanding $\cosh(mt) - 1 = \sum_{r\ge 1} \frac{m^{2r}}{(2r)!} t^{2r}$ gives $\kappa_{2r}(Q) = \lambda[(1-b) + \frac{b}{4}4^r] = \lambda[1 + (4^{r-1}-1)b]$. Thus $(\kappa_4 - \kappa_2)/(12V) = \lambda b/(4V)$.

(4)–(5) Substituting the raw moments from $M_Q(t) = e^{K_Q(t)}$ into (2) yields the stated polynomials directly (verified in `scripts/verify_all.py`). Setting $b \to 0^+$ at fixed $\lambda > 0$ gives the leading ratio $\sqrt{3}/(2\sqrt{2\lambda^2+6\lambda+3})$, while keeping $b > 0$ fixed yields the numerator $-6g(\lambda)$ for $d(\mathrm{SNR}^2/(b^2 M_{\mathrm{tot}}))/d\lambda$ and a strictly negative numerator $-9b^2(17b^2+24b\lambda+22b+4\lambda^2+8\lambda+2)$ for $d(\mathrm{SNR}^2/C_{\mathrm{vol}})/d\lambda$. For (5), $\mu_2 = \mu_4 = 2p$ yields $b_2 = -(2p - 12p^2)/(24p) = p/2 - 1/12$ and $V\mathbb{E}[\hat{y}] = (2p - 12p^2 - 2p)/12 = -p^2$. $\square$

**Certification.**
- Exact Bessel-$I$ discrete probability quadrature at finite $N = 4, \lambda = 0.6, b = 0.15$ matches SymPy to `4.441e-16`.
- At $\lambda_{\max} = 20.2246$ in the archive, the leading $b \ll \min(1, \lambda)$ SNR drops by `17.72×` relative to the $\lim_{\lambda\to 0^+}\lim_{b\to 0^+}$ ceiling (`314.1×` more configurations required), whereas at $\lambda_{\min} = 0.01057$ it retains `98.96%` of that ceiling (`0.4948` vs `0.5000`, valid when $b \ll 0.01$). At fixed $b = 0.01$, the exact general-$b$ fixed-$M_{\mathrm{tot}}$ SNR peaks at $\lambda_* = 0.068185$ (`0.422416`), falling to `0.346790` at $\lambda_{\min}$ and `0.149988` at $\lambda = 0.001$.
- **Archive confirmation of (6):**
  - `z_k2 = (k2_obs - k2_true)/k2_err`: mean `-0.00404`, std `1.01638` (vs. $t_{63}$ std $\sqrt{63/61} = 1.01626$), KS $p = 0.9126$, `k2_err / SE_th = 0.996269` (vs. $c_4(64) = 0.996040$).
  - `z_y = charge2_obs / charge2_err`: mean **`-0.05233` (`-9.34σ`)**, std `1.01458`, skew **`-0.16538`**, excess kurtosis `+0.15565`, KS $p = 3.83\times 10^{-7}$, with **`1,040`** negative vs. **`592`** positive $|z_y| > 2$ excursions (`1.76×` asymmetry).
  - Normalizing by the exact theoretical SE instead removes the denominator correlation: `z_y_true` has mean `-0.00529`, std `0.99173`, skew `+0.12240`. Its Edgeworth prediction $-\mathrm{skew}(z_{y,\mathrm{true}})/2 = -0.06120$ matches the observed `-0.05233` in sign and magnitude, and `y_err / SE_th = 0.992460` falls below $c_4(64)$ toward the kurtosis-corrected Jensen prediction `0.988454`.

---

## Theorem 2: Exact Continuum-Extrapolation Lever-Arm VIF and $O(1/N_t^4)$ MSE Tradeoff

**Statement.** For ordinary least-squares extrapolation $y_i = a_0 + a_1 x_i + \varepsilon_i$ ($i = 1, \dots, K$; homoscedastic noise $\sigma^2$) to $x = 0$ (where $x_i = 1/N_{t,i}^2$ or $a_i^2$),
$$\mathrm{Var}(\hat{a}_0) = \sigma^2 \cdot \mathrm{VIF}(\{x_i\}), \qquad \mathrm{VIF}(\{x_i\}) = \frac{\sum_{i=1}^K x_i^2}{K \sum_{i=1}^K (x_i - \bar{x})^2}.$$
Under an omitted $O(x^2)$ cutoff term $c_4 x_i^2$, the intercept bias is $c_4 \sum_{i=1}^K w_i x_i^2$ with hat weights $w_i = K^{-1} - \bar{x}(x_i - \bar{x}) / \sum_j (x_j - \bar{x})^2$. Adding a coarser point lowers continuum-extrapolation MSE iff $|c_4|/\sigma < \sqrt{(\mathrm{VIF}_{\mathrm{trim}} - \mathrm{VIF}_{\mathrm{full}})/(B_{\mathrm{full}}^2 - B_{\mathrm{trim}}^2)}$.

**Proof.** $(X^T X) = \begin{pmatrix} K & \sum x_i \\ \sum x_i & \sum x_i^2 \end{pmatrix}$ has determinant $K\sum(x_i - \bar{x})^2$, so $(X^T X)^{-1}_{00} = \mathrm{VIF}$ and $w_i = [(X^T X)^{-1} X^T]_{0i}$. Expanding $\mathrm{MSE} = \mathrm{Var}(\hat{a}_0) + \mathrm{Bias}(\hat{a}_0)^2$ gives the threshold immediately. $\square$

### Exact Rational VIF Comparison Across Designs (`fractions.Fraction`)

| Design | Coordinate | Grid | Exact VIF | $\sqrt{\mathrm{VIF}}$ |
|---|---|---|---:|---:|
| BMWc direct (`1606.07494`) | $1/N_t^2$ | $\{6,8,10,12,16,20\}$ | `0.446` | `0.668` |
| Athenodorou `T=430` (`2208.08921`) | $1/N_t^2$ | $\{8,10,12,14,16\}$ | `0.987` | `0.993` |
| Archive `PC-13894` | $1/N_t^2$ | $\{6,8,10,12\}$ | `1.148` | `1.071` |
| Bonanno `T=570` (`2404.14151`) | $a^2$ [fm$^2$] | $\{0.0429,0.0343,0.0286,0.0215\}$ | `1.362` | `1.167` |
| JLQCD `T=250` (`2603.23022`) | $1/N_t^2$ | $\{10,12,16\}$ | `2.935` | `1.713` |
| Archive trimmed (no $N_t=6$) | $1/N_t^2$ | $\{8,10,12\}$ | `3.373` | `1.837` |
| Kotov B,C,D (`2502.15407`) | $a^2$ [fm$^2$] | $\{0.07957,0.06821,0.05692\}$ | `5.026` | `2.242` |
| TWQCD (`2204.01556`) | $a^2$ [fm$^2$] | $\{0.0748,0.0685,0.0636\}$ | **`19.161`** | **`4.377`** |

TWQCD's narrow spacing window has `42.9×` the continuum-intercept variance of BMWc's direct grid (`6.55×` in error bar per equal-precision datum). For the archived model, `bias_4 = -2.459e-4`, `bias_3 = -1.184e-4`, giving $|c_4|/\sigma_{\mathrm{crit}} = 6919.89$ for keeping vs. dropping $N_t=6$. On the `32,768` archived rows (independent draws per row preclude single-row extrapolation), GLS recovery of $\chi_{\mathrm{lat}}/\chi_{\mathrm{cont}} = a_0 + a_1/N_t^2$ with exact variance $\frac{75}{N_t^4} + (1 + \frac{5}{N_t^2})^2 \frac{1/\lambda + 2}{NB}$ yields $a_0 = 0.999989(1186)$ (exact `1`) and $a_1 = 4.9867(1126)$ (exact `5`).

---

## Theorem 3: Exact Isospin-Breaking Ordering, DIGA Exponent/RG Invariance, and Charm Matching

**Statement.** Let $r = m_u/m_d \in (0, 1)$, $m_\ell = (m_u + m_d)/2$, and $s = m_s/m_\ell > 0$. Define the isospin-broken-to-symmetric susceptibility ratios in high-$T$ DIGA ($\chi \propto m_u m_d m_s$) and LO 3-flavor $\chi$PT ($\chi \propto (m_u^{-1} + m_d^{-1} + m_s^{-1})^{-1}$):
$$R_{\mathrm{iso}}^{\mathrm{DIGA}}(r) = \frac{4r}{(1+r)^2}, \qquad R_{\mathrm{iso}}^{\mathrm{LO}\,\chi\mathrm{PT}}(r, s) = \frac{4r + 2r/s}{(1+r)^2 + 2r/s} = \frac{2r(2s+1)}{s(1+r)^2 + 2r}.$$
Then:
1. **Strict ordering:** for all $r \in (0, 1)$ and $s > 0$,
   $$R_{\mathrm{iso}}^{\mathrm{LO}\,\chi\mathrm{PT}}(r, s) - R_{\mathrm{iso}}^{\mathrm{DIGA}}(r) = \frac{2r(1-r)^2}{(1+r)^2\bigl[s(1+r)^2 + 2r\bigr]} > 0, \qquad 1 - R_{\mathrm{iso}}^{\mathrm{LO}\,\chi\mathrm{PT}}(r, s) = \frac{s(1-r)^2}{s(1+r)^2 + 2r} > 0,$$
   so $0 < R_{\mathrm{iso}}^{\mathrm{DIGA}}(r) < R_{\mathrm{iso}}^{\mathrm{LO}\,\chi\mathrm{PT}}(r, s) < 1$ strictly, and $\lim_{r\to 0^+} R_{\mathrm{iso}}^{\mathrm{LO}\,\chi\mathrm{PT}}(r, s) = 0$.
2. **1-loop DIGA exponent & 2-loop RG invariance:** With $\beta_0 = \frac{11}{3}N_c - \frac{2}{3}N_f$ and $\gamma_{m,0} = 6 C_F$ ($= 8$ for $N_c = 3$), the 1-loop DIGA decay exponent in $\chi(T) \propto T^{-\gamma}$ is exactly
   $$\gamma_{\mathrm{DIGA}}(N_c, N_f) = \beta_0 + N_f - 4 = \frac{11}{3}N_c - 4 + \frac{1}{3}N_f,$$
   giving $\gamma = 7, 23/3, 8, 25/3, 26/3$ for $N_f = 0, 2, 3, 4, 5$ ($N_c = 3$) and proving the exact $+1/3$ increment per active flavor. For the 2-loop instanton density $D(\rho) \propto a^{-2N_c} e^{-1/(2a)} (\rho\mu)^{\beta_0 + c_1 a} \prod_{i=1}^{N_f} m_i(\mu)$ ($a = \alpha_s/(4\pi)$, $\mu\,da/d\mu = -2\beta_0 a^2 - 2\beta_1 a^3$, $\mu\,d\ln m/d\mu = -8a$), $d\ln D/d\ln\mu = O(a^2)$ uniquely fixes $c_1(N_c = 3) = \beta_1 - 12\beta_0 + 8N_f$.
3. **1-loop charm threshold scaling:** Matching $\Lambda^{(3)}$ and $\Lambda^{(4)}$ continuously at $\mu = m_c$ gives $(\Lambda^{(3)})^{\beta_0^{(3)}} = (\Lambda^{(4)})^{\beta_0^{(4)}} m_c^{2/3}$, so the light-charm-to-decoupled instanton-density factor is $(\rho m_c)^{1/3} = (m_c/(\pi T))^{1/3}(\rho\pi T)^{1/3}$ before Debye-screening modulation; at $m_c(m_c) = 1.29\;\mathrm{GeV}$ (`arXiv:1606.07494`), $(m_c/(\pi T))^{1/3} = 0.7433$ at $T = 1\;\mathrm{GeV}$.

**Proof.** Direct rational reduction in SymPy confirms both exact differences in (1), exact exponent $\beta_0 + N_f - 4$ and $O(a)$ cancellation in (2), and power counting $\beta_0^{(3)} - \beta_0^{(4)} = 2/3$ in (3). $\square$

**Numerical evaluation.** Using $z = m_u/m_d = 0.48(3)$ (`arXiv:1511.02867`) and $s = m_s/m_\ell = 27.42(12)$ (FLAG 2024 as cited in `arXiv:2611.09150`), linear error propagation gives
$$R_{\mathrm{iso}}^{\mathrm{DIGA}} = 0.87655(1925), \qquad R_{\mathrm{iso}}^{\mathrm{LO}\,\chi\mathrm{PT}} = 0.87849(1899), \qquad \Delta = +0.00194,$$
explaining why both regimes agree within `~0.22%` around BMWc's constant rescaling factor `0.88` (~12.2% shift). For the free-quark charm threshold function $F_Q(m_c/T)/SB(1) = \frac{120}{7\pi^4}\int_0^\infty x^2 \ln(1 + e^{-\sqrt{x^2 + (m_c/T)^2}})\,dx$ (`arXiv:1606.07494`, Eq. `(eq:charmcorr3)`), numerical quadrature yields `0.0206` ($250$ MeV), `0.0393` ($300$ MeV), `0.1260` ($500$ MeV), and `0.2470` ($1000$ MeV). Note that the full 1-loop massive-charm instanton determinant $K(\rho m_c)$ is not computed here and remains part of the open systematic budget.

---

## Theorem 4 / Primary-Source Lattice-QCD Audit (155–1000 MeV)

All comparisons below parse published tables transcribed verbatim into `data/published_lattice_data.json` from downloaded arXiv LaTeX sources, aligned to the isospin-symmetric convention **only** ($m_u = m_d = m_\ell^{\mathrm{phys}}$; BMWc Table S9 divided by `0.88`; PSS 2016 rescaled by $135/160$ in $\chi^{1/4}$). **No charm/bottom matching is applied** above $T \approx 250\;\mathrm{MeV}$, so the table and all $\sigma$ tensions below are **not charm-matched** (each column's active flavor content is stated explicitly).

### Cross-Collaboration Isospin-Corrected Summary — NOT Charm-Matched ($\chi^{1/4}$ in MeV)

| $T$ [MeV] | BMWc `1606.07494` ($u,d,s,c,b$; no-iso) | PSS `1606.03145` gauge ($N_f=2+1$; $\times 135/160$) | Athenodorou `2208.08921` SP ($N_f=2+1$) | Bonanno `2404.14151` ($N_f=2+1$) | SP ($2+1$) vs BMWc ($u,d,s,c,b$) | PSS-g ($2+1$) vs BMWc ($u,d,s,c,b$) |
|---:|---:|---:|---:|---:|---:|---:|
| 230 | `31.67(1.09)` | — | `49(11)` | — | `+1.57σ` | `+0.59σ` |
| 300 | `17.91(0.62)` | — | `41(8)` | — | **`+2.88σ`** | `+1.28σ` |
| 365 | `12.29(0.44)` | — | `26.5(5.5)` | — | **`+2.58σ`** | `+1.07σ` |
| 430 | `9.02(0.37)` | — | `15(5)` | — | `+1.19σ` | `+0.89σ` |
| 570 | `5.35(0.27)` | — | `8(6)` | `6.15(1.24)` | `+0.44σ` | — |

*(PSS exact continuum rows from `cont_gauge.dat` and `cont_fermion.dat` are stored in `data/published_lattice_data.json`; PSS $N_f=2+1$ fermion vs. BMWc $u,d,s,c,b$ no-iso tensions — likewise **not charm-matched** — are `+0.13σ` at 230 MeV, `+0.01σ` at 300 MeV, `-0.20σ` at 365 MeV, `-0.29σ` at 430 MeV, and `-0.35σ` at 500 MeV. Note that PSS `m_pi = 160 -> 135` MeV rescaling assumes DIGA $\chi^{1/4} \propto m_\pi$, and BMWc includes charm and bottom while PSS, Athenodorou, and Bonanno are $N_f=2+1$.)*

### Key Independent Checks

- **BMWc `1606.07494` Table S9:** At $T = 100$ MeV, $10^{-1.66/4}\hbar c = 75.89\;\mathrm{MeV}$ (proving the table header's minus sign is a typo). Uncorrelated power-law fit for $T \ge 170$ MeV gives $b = 1.959(20)$, $\chi^2/\mathrm{dof} = 5.64/15$ (matching `2208.08921`'s `1.945(23)`). Our isospin-removed interpolations match `9.02(37)` vs `9.0(4)` MeV at 430 MeV (`2208.08921`), `5.18(26)` (iso) vs `5.5(3)` MeV at 570 MeV (`2404.14151`), and `0.00122(17)` (iso) vs `0.00133(14)` fm$^{-4}$ at 210.8 MeV (`2611.09150`).
- **Athenodorou et al. `2208.08921` Table 3:** Refitting gives $b_{\mathrm{SP}} = 1.823(435)$ ($\chi^2/\mathrm{dof} = 1.78/3$) all points and `2.630(810)` (`0.15/2`) excluding 230 MeV; $b_{\mathrm{gluo}} = 1.671(503)$ (`0.72/3`) and `2.430(1.086)` (`0.03/2`).
- **Bonanno et al. `2404.14151` Table 5 ($T = 570$ MeV):** Linear-in-$a^2$ WLS gives `6.15(1.24)` MeV (4 pts, $\chi^2/\mathrm{dof} = 3.07/2$) and `5.88(1.45)` MeV (3 pts, `2.94/1`), reproducing `6.2(1.2)` and `6.0(1.5)` MeV.
- **Ding et al. `2611.09150` ($T = 210.8$ MeV):** Rescaling $0.00833(54)\times(10/27.42(12))^{1.81(10)}$ yields `0.001342(161)` fm$^{-4}$, matching the reported `0.00134(15)` fm$^{-4}$.
- **TWQCD `2204.01556` Table 1 (15 ensembles, $N_f = 2+1+1$):** Nonlinear WLS refit of $\chi_t^{1/4}(a,T) = (c_0 + c_1 a^2)\frac{(T_c/T)^p}{1 + b_1(T_c/T) + b_2(T_c/T)^2}$ reproduces central values (`c0 = 1.882`, `c1 = 30.65`, `p = 2.038`, `b1 = -2.464`, `b2 = 6.282`, $\chi^2/\mathrm{dof} = 2.405/10 = 0.241$, `corr(c0, c1) = +0.2312`, continuum `47.99` MeV at 430 MeV). Comparing against the paper's quoted uncertainties (`0.03, 6.8, 0.05, 0.19, 0.14`) before any $\sqrt{\chi^2/\mathrm{dof}} = 0.4904$ rescaling:
  - **Full marginalized covariance errors** (`0.3180, 17.52, 0.2084, 0.6383, 1.322`) are **`10.60×` (`c0`) and `9.44×` (`b2`) larger** (`~9–11×` holds for `c0` and `b2` **only**), versus **`2.58×` (`c1`), `4.17×` (`p`), and `3.36×` (`b1`)** (after $\sqrt{\chi^2/\mathrm{dof}}$ rescaling, the ratios are `5.20×, 1.26×, 2.04×, 1.65×, 4.63×`).
  - **Conditional (fixed-other-four-parameters) errors** $1/\sqrt{(J^T J)_{ii}}$ are `0.0091` (`c0`), `1.994` (`c1`), `0.0069` (`p`), `0.0133` (`b1`), and `0.0239` (`b2`) — only **`0.070×` to `0.304×`** of the quoted values (`0.304×, 0.293×, 0.138×, 0.070×, 0.171×`), so the quoted errors are **not** consistent with conditional/fixed-parameter uncertainties either (they lie strictly between conditional and marginalized uncertainties).

### Verbatim Upstream Error Catalogue (14 Entries Verified Directly from arXiv LaTeX)

| # | Source & Line | Verbatim Issue | Correction / Proof |
|---:|---|---|---|
| 1 | `1606.07494/som_ana.tex:306` | Header `-\log_{10}(\chi[fm^{-4}])` with negative values (`-1.66(5)`) | Sign typo: entries are $+\log_{10}(\chi)$ ($10^{-1.66/4}\hbar c = 75.89$ MeV) |
| 2 | `1606.07494/som_axion.tex:13` | `3H(T)\theta\frac{d\theta}{dt}` | Spurious factor $\theta$; should be `3H(T)\frac{d\theta}{dt}` |
| 3 | `1606.07494/som_ana.tex:89` | `$N_s\times N_t$` header for `10\times40`..`20\times80` | Transposed; should be `$N_t\times N_s$` |
| 4 | `1606.03145/qcdtop9.tex:114` | `\gamma=11/3 N_c-5+2 N_f/3` | Fails for all $N_f\ne 3$ (error $N_f/3 - 1$); exact: $\frac{11}{3}N_c - 4 + \frac{1}{3}N_f$ |
| 5 | `1606.03145/qcdtop9.tex:232` | `$ft=0.1$` | Typo in flow-time notation (`f = sqrt(8t)`) |
| 6 | `1606.03145/qcdtop9.tex:604` | `$K$-factor of $1.9(35)$` | Missing decimal point; line 551 has `1.90(35)` |
| 7 | `2208.08921/main.tex:737,1079` | `$\hat{m}_s \cdot 10^{-2}$` (two tables) | Sign flip in exponent; compare $T=0$ line 594 (`10^{2}`) |
| 8 | `2404.14151/main.tex:188` | `\mathcal{K}_{\mu\nu}^{(1\times 1)}` repeated twice | Second should be `1\times 2` |
| 9 | `2502.15407/main.tex:63` | `\theta= \theta + \text{Arg\, det}\,M` | Missing bar (`\bar{\theta}`) on LHS |
| 10 | `2502.15407/main.tex:299` | `latest spacing` | Typo for `lattice spacing` |
| 11 | `2502.15407/main.tex:378` | `shown in Fig.~\ref{fig:chiferm}` (logistic fits) | Wrong figure ref; logistic fits are in `fig:comparediga` |
| 12 | `2502.15407/main.tex:494` | `\tau/a^2=0.063 fm^2 and 0.444 fm^2` | Dimensionless ratio given units of `fm^2` (should be `\tau`) |
| 13 | `2502.15407/main.tex:585` | `f(\theta, T)-f(\theta, 0)` | Should be `f(\theta, T)-f(0, T)` |
| 14 | `2604.28035/sec3_analytic_res.tex:225,233,255,256` | Missing `^2` on `(1+z)` in $m_\pi^2(\theta)$ & $\chi$; `(1+z)m_u` instead of `(1+z)m_d`; `b_2=-0.29(2)` and `-0.22(1)` | Gives $m_\pi^2(\pi)<0$ at $z=1$, `2×` error in $\chi(z=1)$, and **`10×` decimal error** in $b_2$ (exact LO: `-0.02855`, `-0.02083`; `1511.02867`: `-0.029(2)`) |

**Terminological remark (not counted as an error).** Our initial draft listed `2502.15407/main.tex:72` (`b_2(T)\equiv\frac{c_4(T)}{12c_2(T)}`) as a sign error. Under `2502.15407`'s Eq. (2) (`main.tex:69`), where $c_{2n}$ are the Taylor coefficients of the free energy density $f(\theta, T) = -\frac{1}{V}\ln\langle e^{iQ\theta}\rangle = \sum_n c_{2n}(T)\theta^{2n}/(2n)!$, one has $c_2 = \kappa_2/V = \langle Q^2\rangle/V$ and $c_4 = -\kappa_4/V = -(\langle Q^4\rangle - 3\langle Q^2\rangle^2)/V$, so $b_2 = c_4/(12c_2)$ has the **correct** sign and agrees identically with Eq. `\ref{eq:b2}` (`main.tex:524`) and DIGA ($f = \chi(1-\cos\theta) \implies b_2 = -1/12$). Only the prose on lines 67 and 72 loosely refers to the free-energy Taylor coefficients $c_{2n}$ as "cumulants of the distribution of the topological charge" (and to $b_2$ as "the second cumulant").
