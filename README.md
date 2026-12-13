# signaling-and-spectral-bounds

This repository collects standalone manuscripts and self-contained Python verification scripts establishing exact quantitative obstruction theorems and analytic phase/witness constructions in two areas:

1. **Quantum Foundations ([`bulk-perturbation-signaling/`](bulk-perturbation-signaling/)):** Proves a sharp three-tier hierarchy of exact first-order $L^\infty$ bulk-perturbation signaling lower bounds for measurement-dependent hidden-variable models reproducing Bell–CHSH violations ($S > 2$)—$\frac{1}{2}(S-2)$ for general biased-marginal models, $\frac{2}{3}(S-2)$ for general unbiased-marginal models, and **$S - 2$ for factorized two-boundary Gibbs models with unbiased marginals** (simultaneously saturated for all $S\in[2,4]$ by an explicit rank-1 Gibbs witness)—illustrated on two classical toy Gibbs models and contrasted with all-orders quantum CPTP/POVM no-signaling stability.
2. **Non-Local Spectral Action Field Theory ([`spectral-action-nogo/`](spectral-action-nogo/)):** Proves a double-sided sum-rule obstruction for the flat-background quadratic bosonic Hessian of a single fixed 4D Dirac spectral action $\operatorname{Tr} f(D_A^2/\Lambda^2)$—combining a universal spin-2 Mellin sum-rule no-go with a cut-free gauge Complete-Bernstein obstruction (including explicit counterexamples to universal negative gauge cuts)—together with the exact spin-2 Complete-Bernstein window ($1 < p \le \frac{3}{2}$) of the completely monotone power-law family $f(u)=(1+u)^{-p}$ and the analytic spin-0 tricritical phase structure ($p_{\mathrm{tri}} = 15\sqrt{2}-20$) obtained upon adding an external Starobinsky-sign scalar deformation.

## Papers

| Directory | Title | Core Results | Verification (`python3 -B -W error`) |
| :--- | :--- | :--- | :--- |
| [`bulk-perturbation-signaling/`](bulk-perturbation-signaling/) | [Quantitative No-Signaling Instability of Measurement-Dependent and Two-Boundary Gibbs Hidden-Variable Models](bulk-perturbation-signaling/PAPER_BULK_PERTURBATION_SIGNALING.md) | Three-tier first-order $L^\infty$ bulk-perturbation signaling bounds ($\frac{1}{2}$ biased Class I, $\frac{2}{3}$ unbiased Class I, $1$ unbiased factorized Gibbs Class II), rank-1 Gibbs simultaneous saturation for all $S\in[2,4]$, scalar & $O(3)$ toy models, and quantum CPTP/POVM contrast | `exit 0`, 0 warnings, max exact residual `3.553e-15` |
| [`spectral-action-nogo/`](spectral-action-nogo/) | [Dual Sum-Rule Obstructions and Complete-Bernstein Phase Structure of the 4D Barvinsky–Vilkovisky Dirac Spectral Action](spectral-action-nogo/PAPER_SPECTRAL_ACTION_NOGO.md) | Universal spin-2 Mellin sum-rule no-go ($\operatorname{Re}s=\frac{1}{2}$ injectivity), cut-free gauge CBF drift obstruction + explicit counterexamples ($f=(1+u)^{-5/2}$ & signed high-$s$ cut), sharp spin-2 CBF window $1<p\le\frac{3}{2}$, and spin-0 tricritical phase diagram ($p_{\mathrm{tri}}=15\sqrt{2}-20$) under external Starobinsky deformation | `exit 0`, 0 warnings, max aggregate residual `8.438e-12` (Mellin `1.272e-14`) |

## Quick Verification (All Suites)

Tested under `Python 3.12.3`, `numpy 2.4.6`, `scipy 1.17.1`:

```bash
pip install -r requirements.txt
(cd bulk-perturbation-signaling && python3 -B -W error verify_bulk_perturbation_signaling.py)
(cd spectral-action-nogo && python3 -B -W error verify_spectral_action_nogo.py)
```

Each paper directory is self-contained and includes its own `README.md`, manuscript, verification script, and `requirements.txt`.

## Authorship & Review Transparency

These manuscripts and verification suites were developed with AI assistance and subjected to multi-round adversarial mathematical, numerical, and literature review using `GPT-6.2-sol` (identifying and resolving subtle edge cases and explicit counterexamples prior to release). The companion Python scripts (`python3 -B -W error`, zero warnings) check explicit witnesses, counterexamples, and representative algebraic and numerical cases; the manuscripts contain the analytical proofs, and all claims should be evaluated directly on those proofs and executable checks.

## License

Released under the [MIT License](LICENSE).
