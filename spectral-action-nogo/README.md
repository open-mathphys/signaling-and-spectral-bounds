# 4D Dirac Spectral Action: Dual Sum-Rule Obstructions & CBF Phase Structure

Standalone manuscript and verification code for:
**Dual Sum-Rule Obstructions and Complete-Bernstein Phase Structure of the 4D Barvinsky–Vilkovisky Dirac Spectral Action**.

## Contents
- `PAPER_SPECTRAL_ACTION_NOGO.md` — Full manuscript with analytical proofs of Theorems 1–4, explicit gauge cut counterexamples ($f(u)=(1+u)^{-5/2}$ and $3(1+u)^{-1.4}-(1+u)^{-1.2}$), critical-curve boundary analyses, scope delimitation, and directly used references.
- `verify_spectral_action_nogo.py` — Standalone 4-suite Python verification script.
- `requirements.txt` — Minimal Python dependencies.
- `../LICENSE` — Repository-level MIT License.

## Quick Verification

Install minimal dependencies and run from inside this directory:
```bash
pip install -r requirements.txt
python3 -B -W error verify_spectral_action_nogo.py
```

### Expected Output & Tolerances
- Tested environment: `Python 3.12.3`, `numpy 2.4.6`, `scipy 1.17.1`
- Exit code: `0`, zero warnings
- Maximum aggregate residual across all exact algebraic, Mellin, gauge-integral, counterexample, contour, spin-2 CBF, spin-0 KL/critical-curve, and $S^2\times S^2$ Richardson checks: `8.438e-12` (`<= 3.535e-13` excluding the $S^2\times S^2$ Richardson check; finite-$\xi=10^6$ Vassilevich $O(1/\xi)$ offset `3.00e-6` and branch-edge log-log scaling exponents are reported separately)

## Main Results Summary

| Sector / Regime | Exact Result | Caveat / Boundary Behavior |
| :--- | :--- | :--- |
| Spin-2, general $f$ ($\int_0^\infty (1+\sqrt{u})\lvert f\rvert\,du<\infty$, $f\not\equiv 0$ a.e.) | $\int_0^\infty z^{-3/2}\widetilde{\Pi}_2(z)\,dz \equiv 0 \implies \exists\,z_*>0:\,\widetilde{\Pi}_2(z_*)=0$ | Kernel extension (2.6); excludes distributional atoms at $u=0$ |
| Gauge, general $f$ ($f\in L^1\cap L^\infty_{\mathrm{loc}}$, continuous at $0$, $f(0)>0$) | $\int_0^\infty (\Pi_A/z)\,dz = 6f_2/f_0$; neither $\Pi_A$ nor $\Pi_A+c_{\mathrm{YM}} z$ is CBF | No universal negative cut: $f=(1+u)^{-5/2}$ gives $\operatorname{Im}\Pi_A\equiv 0$ (contact propagator $1/z+\frac{1}{2}+z/16$); signed $f$ can have $\operatorname{Im}\Pi_A>0$ at high $s$ |
| Spin-2, $f=(1+u)^{-p}$ ($1<p<2$) | $\Pi_2$ is CBF $\iff 1<p\le\frac{3}{2}$; $G_2 = c_\infty(p) + \frac{1}{z} + \int_4^\infty \frac{\rho_2(s)}{z+s}\,ds$ | $c_\infty(\frac{3}{2})=\frac{1}{12}$; spin-2 UV potential $V_{\mathrm{UV}}^{(2)}\sim -r^{-(2p-1)}$ |
| Gauge, $f=(1+u)^{-p}$ ($1<p<2$) | $\operatorname{Im}\Pi_A(-s+i0^+)<0$ for $s > \max(4, 2/(p-1))$ | $p<\frac{3}{2}$: zero-sum rule; $p=\frac{3}{2}$: $-6\pi$ cut + $+24\pi\delta(s-4)$ atom; $p>\frac{3}{2}$: non-integrable threshold |
| Spin-0 + Starobinsky $\Delta\Pi_0$ ($1<p<\frac{3}{2}$) | Positive extra-scalar measure ($Z_0+\int_4^\infty \rho_0\,ds=\frac{1}{2}$) for $c_{\mathrm{nm}}\ge c_{\mathrm{nm}}^*(p)$; $p_{\mathrm{tri}}=15\sqrt{2}-20$ | $c_{\mathrm{nm}}=c_{\mathrm{nm}}^*$: $\rho_0(20/p)=0$ (no atom); $c_{\mathrm{nm}}=c_{\mathrm{edge}}$: $(z+4)^{p-3/2}$ branch singularity; gauge sector unrepaired |

## License
Released under the MIT License (anonymous academic preprint repository).
