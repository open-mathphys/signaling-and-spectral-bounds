# Quantitative Bulk-Perturbation No-Signaling Instability

Standalone manuscript and verification code for:
**Quantitative No-Signaling Instability of Measurement-Dependent and Two-Boundary Gibbs Hidden-Variable Models**.

## Contents
- `PAPER_BULK_PERTURBATION_SIGNALING.md` — Full manuscript with complete analytical proofs of Theorems 1–3, illustrative classical scalar Gaussian and $O(3)$ vector two-boundary Gibbs toy models, quantum CPTP/POVM stability contrast, and bibliography.
- `verify_bulk_perturbation_signaling.py` — Standalone verification suite covering Theorems 1–3, 81-corner pointwise checks, saturating witnesses, 81-strategy linear programs, toy wormhole models (with adaptive quadrature and grid-refinement checks), and quantum channel stability.
- `requirements.txt` — Minimal Python dependencies.
- `../LICENSE` — Repository-level MIT License.

## Quick Verification

Run from inside this directory:
```bash
python3 -B -W error verify_bulk_perturbation_signaling.py
```

### Expected Output & Tolerances
- Tested environment: `Python 3.12.3`, `numpy 2.4.6`, `scipy 1.17.1`
- Exit code: `0`, zero warnings
- Maximum exact algebraic / LP / discrete complex-step derivative residual: `< 1e-13` (measured `3.553e-15`)
- Scalar wormhole split adaptive quadrature aggregated QUADPACK error estimate (4 edges on $[0, 26]$, omitted Gaussian tail $\ll 10^{-21}$): `2.18e-13` ($\Sigma_{\mathrm{bulk}}^{\mathrm{tot}} = 3.110309$)
- $O(3)$ $S^2$ quadrature checks ($n=48 \to 96$): nonsmooth $\Sigma_{\mathrm{bulk}}^{\mathrm{tot}}$ / $\Sigma_{\mathrm{bulk}}^{\max}$ refinement differences `< 5e-4` (measured `1.59e-4` and `2.25e-4`), and smooth $n_x$ bulk-slope refinement difference `3.77e-15`

## Main Results Summary

| Model Class | Marginals | Total Bulk Sensitivity $\Sigma_{\mathrm{bulk}}^{\mathrm{tot}}$ | Peak Sensitivity $\Sigma_{\mathrm{bulk}}^{\max}$ | Sharpness |
| :--- | :--- | :---: | :---: | :--- |
| General measurement-dependent (Class I) | Arbitrary biased | $\ge \frac{1}{2}(S-2)$ | $\ge \frac{1}{8}(S-2)$ | Asymptotically sharp ($S \downarrow 2$) for $\Sigma_{\mathrm{bulk}}^{\mathrm{tot}}$ |
| General measurement-dependent (Class I) | Unbiased | $\ge \frac{2}{3}(S-2)$ | $\ge \frac{1}{6}(S-2)$ | Exact & simultaneous for all $S \in [2,4]$ |
| Factorized two-boundary Gibbs (Class II) | Unbiased | $\ge S - 2$ | $\ge \frac{1}{4}(S-2)$ | Exact & simultaneous for all $S \in [2,4]$ |

## License
Released under the MIT License (anonymous academic preprint repository).
