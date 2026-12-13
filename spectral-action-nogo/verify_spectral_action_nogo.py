#!/usr/bin/env python3
r"""
Standalone Verification Suite for:
"Dual Sum-Rule Obstructions and Exact Complete-Bernstein Phase Structure
 of the 4D Barvinsky-Vilkovisky Dirac Spectral Action"
========================================================================
Strict execution: `python3 -B -W error verify_spectral_action_nogo.py`

Verifies Theorems 1-4, explicit counterexamples, and critical boundary curves:
  Test 1 (Theorem 1 — Universal Spin-2 Mellin Sum Rule & BV Anchors):
    - 4-panel scale-adaptive Mellin check int_0^infty z^{-3/2} Pi_2(z) dz = 0
      (with Mellin relative error included in the aggregate residual, and
       analytic tail-truncation accounting for slow p=2 decay) on:
      (a) exp(-u), (b) signed (2-u)exp(-u) (primitives cross-checked directly
      against Eq. (2.4)), (c) Stieltjes (1+u)^{-2}, (d) compact non-Laplace
      (1-u)^2 1_{u<=1} (exact kink-split).
    - Multi-spin BV identities (s=0, 1/2, 1), unique Dirac (0,0) f(xi)
      cancellation, K_2 + 2 K_0 = 18(1-f), S^2 x S^2 a_4 = -1/45 Richardson
      check, computed large-xi Vassilevich Eq. (19) limit (-3/2), and explicit
      positive Euclidean spin-2 zero z_* > 0 at p = 5/2.

  Test 2 (Theorem 2 — Gauge Log-Integral, Strict CBF No-Go, Counterexamples & Cuts):
    - Universal int_0^infty (Pi_A(z)/z) dz = 6 f_2 / f_0 on exponential,
      Gaussian, compact (1-u)^2 1_{u<=1} (exact kink-split), signed
      3(1+u)^{-1.4} - (1+u)^{-1.2} (signed f_2 = 2.5), and Stieltjes p = 3/2.
    - Counterexample A: smooth positive trace-class f(u) = (1+u)^{-5/2} gives
      exact Pi_A(z) = z/(1+z/4)^2, Im Pi_A(-s+i0^+) = 0 on all s > 4 (zero
      open-cut continuum), 1/Pi_A = 1/z + 1/2 + z/16 (positive pole modulo
      polynomial contacts), complex-conjugate poles z = -4 +/- 4i/sqrt(c)
      under any local +c z counterterm, while spin-2 fails via Theorem 1.
    - Counterexample B: signed f(u) = 3(1+u)^{-1.4} - (1+u)^{-1.2} satisfies
      the integrable zero-sum rule int_4^infty (Im Pi_A / t) dt = 0 yet has
      Im Pi_A(-s+i0^+) > 0 at large s (sign-changing cut, not high-s negative).
    - Stieltjes p in (1, 2): unsubtracted Cauchy & zero-sum rule for p in
      {1.25, 1.40}; exact p = 3/2 closed form, Pi_2 + 2 Pi_A = 12z/(z+4),
      and ordinary cut integral = -6 pi canceled by +24 pi delta(s-4);
      open-cut negativity for p in {1.65, 1.75} verified via independent
      complex alpha-contour deformation.

  Test 3 (Theorem 3 — Spin-2 CBF Window, Contact Term, p->2 Limit, Scaling & UV):
    - Spin-2 CBF Stieltjes representation for p in {1.15, 1.25, 1.40, 1.50}.
    - Explicit KL representation G_2(z) = c_inf(p) + 1/z + int rho_2/(z+s) ds
      including the exact constant contact term c_inf(3/2) = 1/12.
    - Smooth removable p -> 2 limit of Eqs. (5.1)-(5.2).
    - Exact massive-fermion scaling Pi_J^b(z) = b Pi_J(z/b) for J = 2, 0, A.
    - Exact 3D Fourier coefficient for the spin-2 UV potential contribution.

  Test 4 (Theorem 4 — Spin-0 Analytic CBF, Exact I/J Identity & Critical Curves):
    - Exact algebraic reduction J(z) = [1 + (2-p)(2+z/2)I(z)]/(5-2p) and
      Pi_{0,c}(z) = [(3pz+30)/(5-2p) + c_nm z^2]I(z) - 30/(5-2p).
    - Pure analytic F(z) = (z+10/p)Pi_0(z)/z CBF check & tricritical point
      p_tri = 15*sqrt(2) - 20.
    - Critical boundary c_nm = c_nm^*(p): Pi_{0,c^*}(-20/p+i0^+) = -30/(5-2p)
      != 0, rho_0(20/p) = 0 (no embedded pole), superconvergence = 1/2.
    - Branch-edge boundary c_nm = c_edge(p) and bare p = 5/4: Pi_{0,c}(-4) = 0
      and algebraic branch-point scaling delta^{3/2 - p} (no isolated atom).
    - Interior Phase I (no scalaron) and Phase II (scalaron + continuum) checks
      with asserted bisection brackets and exact sum rule Z_0 + int rho_0 = 1/2.
"""

import json
import math
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq

UG256, WG256 = leggauss(256)
U256 = 0.5 * (UG256 + 1.0)
W256 = 0.5 * WG256
A256 = U256 * (1.0 - U256)

UG128, WG128 = leggauss(128)


def beta_fn(x, y):
    return math.gamma(x) * math.gamma(y) / math.gamma(x + y)


def Cp_fn(s, p):
    v = math.sqrt(1.0 - 4.0 / s)
    return (
        0.5
        * math.sin(math.pi * (p - 1.0))
        * beta_fn(0.5, 2.0 - p)
        * (0.25 ** (1.0 - p))
        * (v ** (3.0 - 2.0 * p))
        * (s ** (1.0 - p))
    )


def Im_PiA_closed(s, p):
    return (6.0 * s / (p - 1.0)) * Cp_fn(s, p) * (((1.0 - p) * s + 2.0) / (s * (s - 4.0)))


def PiA_cut_exact_contour(s, p):
    """Evaluate Pi_A(-s + i0^+) = 6(-s) int_0^1 A (1 - A s + i0^+)^{-p} da
    by deforming alpha in [0, 1/2] into the lower half-plane (avoiding a_m)."""
    h = -1.2
    t1 = 0.05 * U256
    dt1 = 0.05 * W256
    t2 = 0.05 + 0.45 * U256
    dt2 = 0.45 * W256
    t = np.concatenate([t1, t2])
    dt = np.concatenate([dt1, dt2])
    al = t + 1j * h * t * (0.5 - t)
    dal = 1.0 + 1j * h * (0.5 - 2.0 * t)
    A_al = al * (1.0 - al)
    u_al = 1.0 - s * A_al  # strictly in upper half-plane along the deformed arc
    val = 2.0 * np.sum(dt * dal * 6.0 * (-s) * A_al * (u_al ** (-p)))
    return complex(val)


# =============================================================================
# TEST 1: Universal Spin-2 Mellin Sum-Rule No-Go & Multi-Spin BV Anchors
# =============================================================================
def test_1_universal_mellin_nogo_and_bv_anchors():
    # 1A. High-precision 4-panel Mellin quadrature on x = ln(z) in [-70, 82].
    #     Omitted tail for p=2 (Pi_2 ~ -6 ln z at high z, Pi_2 ~ z at low z):
    #       high tail: int_{82}^infty 6 x e^{-x/2} dx = 12 (82 + 2) e^{-41} ~= 1.58e-15
    #       low tail:  int_{-infty}^{-70} e^{x/2} dx = 2 e^{-35} ~= 1.26e-15
    ln4 = math.log(4.0)
    x_p1 = -70.0 + 60.0 * U256
    dx_p1 = 60.0 * W256
    x_p2 = -10.0 + (ln4 + 10.0) * U256
    dx_p2 = (ln4 + 10.0) * W256
    x_p3 = ln4 + (18.0 - ln4) * (U256 ** 2)
    dx_p3 = 2.0 * (18.0 - ln4) * U256 * W256
    x_p4 = 18.0 + 64.0 * U256
    dx_p4 = 64.0 * W256
    xs = np.concatenate([x_p1, x_p2, x_p3, x_p4])
    dxs = np.concatenate([dx_p1, dx_p2, dx_p3, dx_p4])
    zs = np.exp(xs)
    wt_m = np.exp(-0.5 * xs) * dxs  # z^{-3/2} dz = e^{-x/2} dx

    def eval_pi2_at_z(z, F1_fn, intF1_fn):
        if z <= 80.0:
            al = 0.5 * U256
            wa = W256
            A_v = al * (1.0 - al)
            return float(np.sum(wa * (3.0 * z * F1_fn(A_v * z) - 12.0 * intF1_fn(A_v * z))))
        a1 = 40.0 / z
        al1 = a1 * (U256 ** 3)
        wa1 = 2.0 * a1 * 3.0 * (U256 ** 2) * W256
        t_lo, t_hi = math.log(a1), math.log(0.5)
        t_v = t_lo + (t_hi - t_lo) * U256
        al2 = np.exp(t_v)
        wa2 = 2.0 * al2 * (t_hi - t_lo) * W256
        al = np.concatenate([al1, al2])
        wa = np.concatenate([wa1, wa2])
        A_v = al * (1.0 - al)
        return float(np.sum(wa * (3.0 * z * F1_fn(A_v * z) - 12.0 * intF1_fn(A_v * z))))

    def eval_compact_pi2(z):
        # f(u) = (1 - u)^2 1_{u <= 1}: F_1(x) = (1-x)^3/3 (x<=1), int_0^x F_1 = (1-(1-min(x,1))^4)/12
        if z <= 4.0:
            x = A256 * z
            F1 = ((1.0 - x) ** 3) / 3.0
            iF1 = x * (4.0 - 6.0 * x + 4.0 * (x * x) - (x ** 3)) / 12.0
            return float(np.sum(W256 * (3.0 * z * F1 - 12.0 * iF1)))
        a_star = 2.0 / (z * (1.0 + math.sqrt(1.0 - 4.0 / z)))
        al1 = a_star * U256
        w1 = 2.0 * a_star * W256
        x1 = al1 * (1.0 - al1) * z
        F1 = ((1.0 - x1) ** 3) / 3.0
        iF1 = x1 * (4.0 - 6.0 * x1 + 4.0 * (x1 * x1) - (x1 ** 3)) / 12.0
        part1 = float(np.sum(w1 * (3.0 * z * F1 - 12.0 * iF1)))
        part2 = 2.0 * (0.5 - a_star) * (-1.0)
        return part1 + part2

    # Independently verify signed cutoff f(u) = (2 - u) e^{-u} primitives and Eq. (2.4) consistency:
    #   F_1(x) = int_x^infty (2 - u) e^{-u} du = (1 - x) e^{-x},  f_2 = F_1(0) = 1
    #   int_0^y F_1(u) du = y e^{-y}
    #   From Eq. (2.4): for f_lam(u) = e^{-lam u}, Pi2_lam(z) = K_2(lam z) / lam^2;
    #   since (2 - u)e^{-u} = 2 e^{-u} + d/dlam[e^{-lam u}]|_{lam=1},
    #   Pi2(z) = 2 K_2(z) + (-2 K_2(z) + z K_2'(z)) = z K_2'(z).
    def pi2_signed_via_eq14(z):
        f0 = float(np.sum(W256 * np.exp(-A256 * z)))
        df0 = float(np.sum(W256 * (-A256) * np.exp(-A256 * z)))
        # K_2(xi) = 3 xi f(xi) + 12 (f(xi) - 1) => K_2'(xi) = 3 f(xi) + (3 xi + 12) f'(xi)
        return z * (3.0 * f0 + (3.0 * z + 12.0) * df0)

    signed_eq14_err = max(
        abs(eval_pi2_at_z(z_t, lambda x: (1.0 - x) * np.exp(-x), lambda x: x * np.exp(-x)) - pi2_signed_via_eq14(z_t))
        / max(1.0, abs(pi2_signed_via_eq14(z_t)))
        for z_t in [0.3, 2.5, 12.0]
    )
    assert signed_eq14_err < 1e-13

    mellin_checks = {}
    max_mellin_rel = 0.0
    for name, F1_fn, iF1_fn in [
        ("exp_minus_u", lambda x: np.exp(-x), lambda x: -np.expm1(-x)),
        ("signed_2_minus_u_exp", lambda x: (1.0 - x) * np.exp(-x), lambda x: x * np.exp(-x)),
        ("Stieltjes_p2", lambda x: 1.0 / (1.0 + x), lambda x: np.log1p(x)),
    ]:
        vals = np.array([eval_pi2_at_z(float(z), F1_fn, iF1_fn) for z in zs])
        tot = float(np.sum(wt_m * vals))
        pos = float(np.sum(wt_m * np.maximum(vals, 0.0)))
        neg = float(np.sum(wt_m * np.minimum(vals, 0.0)))
        assert pos > 0.1 and neg < -0.1
        rel = abs(tot) / pos
        max_mellin_rel = max(max_mellin_rel, rel)
        mellin_checks[name] = {"mellin_int": tot, "pos_part": round(pos, 6), "rel_err_vs_zero": rel}

    vals_c = np.array([eval_compact_pi2(float(z)) for z in zs])
    tot_c = float(np.sum(wt_m * vals_c))
    pos_c = float(np.sum(wt_m * np.maximum(vals_c, 0.0)))
    neg_c = float(np.sum(wt_m * np.minimum(vals_c, 0.0)))
    assert pos_c > 0.1 and neg_c < -0.1
    rel_c = abs(tot_c) / pos_c
    max_mellin_rel = max(max_mellin_rel, rel_c)
    mellin_checks["compact_nonLaplace_1mu_sq"] = {"mellin_int": tot_c, "pos_part": round(pos_c, 6), "rel_err_vs_zero": rel_c}

    p2_high_tail_est = 12.0 * (82.0 + 2.0) * math.exp(-41.0)
    p2_low_tail_est = 2.0 * math.exp(-35.0)
    assert max_mellin_rel < 1e-13

    # Verify positive Euclidean spin-2 zero z_* > 0 for exp(-u) and for the gauge counterexample p = 5/2:
    def pi2_exp_fn(z):
        f0 = float(np.sum(W256 * np.exp(-A256 * z)))
        return 3.0 * z * f0 + 12.0 * (f0 - 1.0)

    def pi2_p25_fn(z):
        # f(u) = (1+u)^{-5/2}: f_2 = 2/3, F_1(x) = (2/3)(1+x)^{-3/2}, int_0^y F_1 = (4/3)(1 - (1+y)^{-1/2})
        # Normalized by f_2 = 2/3: 3 z (1+Az)^{-3/2} - 24 (1 - (1+Az)^{-1/2})
        u = 1.0 + A256 * z
        return float(np.sum(W256 * (3.0 * z * (u ** (-1.5)) - 24.0 * (1.0 - (u ** (-0.5))))))

    assert pi2_exp_fn(1.0) > 0.0 and pi2_exp_fn(10.0) < 0.0
    z_star_exp = brentq(pi2_exp_fn, 1.0, 10.0, xtol=1e-14, rtol=1e-14)
    assert pi2_p25_fn(1.0) > 0.0 and pi2_p25_fn(30.0) < 0.0
    z_star_p25 = brentq(pi2_p25_fn, 1.0, 30.0, xtol=1e-14, rtol=1e-14)

    # 1B. Multi-spin BV identities (s = 0, 1/2, 1), K_2 + 2 K_0 = 18(1-f),
    #     computed high-xi Vassilevich Eq. (19) limit, and S^2 x S^2 a_4 = -1/45:
    bv_err = 0.0
    for xi in [0.5, 5.0, 50.0]:
        fv = float(np.sum(W256 * np.exp(-A256 * xi)))
        fric = 1.0 / (6.0 * xi) + (fv - 1.0) / (xi * xi)
        fr = fv / 32.0 + fv / (8.0 * xi) - 7.0 / (48.0 * xi) - (fv - 1.0) / (8.0 * xi * xi)
        fru = -fv / 4.0 - (fv - 1.0) / (2.0 * xi)
        fu = fv / 2.0
        fom = -(fv - 1.0) / (2.0 * xi)
        hC0, hC0_s = 0.5 * fric, 1.0 / (12.0 * xi) + 0.5 * (fv - 1.0) / (xi * xi)
        hR0, hR0_s = fric / 3.0 + fr + fru / 6.0 + fu / 36.0, fv / 288.0 + (fv - 1.0) / (24.0 * xi) + 5.0 / (144.0 * xi) + (5.0 / 24.0) * (fv - 1.0) / (xi * xi)
        hC12, hC12_s = 2.0 * fric - fom, 1.0 / (3.0 * xi) + 0.5 * (fv - 1.0) / xi + 2.0 * (fv - 1.0) / (xi * xi)
        hR12, hR12_s = (4.0 / 3.0) * fric + 4.0 * fr + fru + fu / 4.0 - fom / 6.0, 5.0 / (36.0 * xi) + (fv - 1.0) / (12.0 * xi) + (5.0 / 6.0) * (fv - 1.0) / (xi * xi)
        hC1, hC1_s = fric + 0.5 * fu - 2.0 * fom, 0.25 * fv + (fv - 1.0) / xi + 1.0 / (6.0 * xi) + (fv - 1.0) / (xi * xi)
        hR1, hR1_s = (2.0 / 3.0) * fric + 2.0 * fr + fru + fu / 3.0 - fom / 3.0, -fv / 48.0 - (fv - 1.0) / (12.0 * xi) + 5.0 / (72.0 * xi) + (5.0 / 12.0) * (fv - 1.0) / (xi * xi)
        K2 = xi * (1.0 + 6.0 * xi * hC12)
        K0 = xi * (1.0 - 18.0 * xi * hR12)
        bv_err = max(
            bv_err,
            abs(hC0 - hC0_s),
            abs(hR0 - hR0_s),
            abs(hC12 - hC12_s),
            abs(hR12 - hR12_s),
            abs(hC1 - hC1_s),
            abs(hR1 - hR1_s),
            abs((K2 + 2.0 * K0) - 18.0 * (1.0 - fv)) / 18.0,
        )

    # Computed Vassilevich (2015) Eq. (19) check via large-xi BV master function:
    # f(xi) = int_0^1 e^{-A xi} da ~ 2/xi + 4/xi^2 + ..., so K_2(xi) = 3 xi f(xi) + 12(f(xi) - 1) -> -6;
    # dividing by 12 and adding volume term (-1) gives -3/2!
    xi_uv = 1.0e6
    a_cut = 40.0 / xi_uv
    al_uv = a_cut * (U256 ** 2)
    wa_uv = 2.0 * a_cut * 2.0 * U256 * W256
    f_uv = float(np.sum(wa_uv * np.exp(-al_uv * (1.0 - al_uv) * xi_uv)))
    K2_uv = 3.0 * xi_uv * f_uv + 12.0 * (f_uv - 1.0)
    vassilevich_uv_val = -1.0 + K2_uv / 12.0
    vassilevich_uv_err = abs(vassilevich_uv_val - (-1.5))  # O(1/xi_uv) ~ 2.4e-5
    assert vassilevich_uv_err < 1e-4

    # S^2 x S^2 Dirac heat kernel a_4 = -1/45 (3-point Richardson check):
    ms = np.arange(0, 6000, dtype=float)

    def a4_s2xs2(s):
        t = float(np.sum(4.0 * (ms + 1.0) * np.exp(-s * (ms + 1.0) ** 2)))
        return ((s * t) ** 2 - 4.0 + (4.0 / 3.0) * s) / (s * s)

    y1, y2, y3 = a4_s2xs2(1e-2), a4_s2xs2(5e-3), a4_s2xs2(2.5e-3)
    s2xs2_err = abs((4.0 * (2.0 * y3 - y2) - (2.0 * y2 - y1)) / 3.0 - (-1.0 / 45.0))

    max_exact = max(max_mellin_rel, signed_eq14_err, bv_err, s2xs2_err)
    assert max_exact < 1e-10
    return {
        "status": "PASS",
        "universal_Mellin_sum_rule_checks": mellin_checks,
        "Mellin_max_rel_err": max_mellin_rel,
        "p2_omitted_Mellin_tail_analytic_est": [p2_high_tail_est, p2_low_tail_est],
        "signed_2_minus_u_Eq14_cross_check_err": signed_eq14_err,
        "spin2_Euclidean_zeros_z_star": {
            "exp_minus_u": round(z_star_exp, 6),
            "Stieltjes_p2.5_gauge_counterexample": round(z_star_p25, 6),
        },
        "BV_multi_spin_and_linear_identity_err": bv_err,
        "Vassilevich_Eq19_large_xi_1e6_val_and_O1_xi_diff": [round(vassilevich_uv_val, 8), vassilevich_uv_err],
        "S2xS2_a4_Richardson_err": s2xs2_err,
        "max_residual": float(max_exact),
    }


# =============================================================================
# TEST 2: Gauge Log-Integral, Counterexamples A & B, & p in (1, 2) Cuts
# =============================================================================
def test_2_universal_gauge_log_integral_counterexamples_and_cuts():
    # 2A. Universal identity int_0^infty (Pi_A(z)/z) dz = 6 f_2 / f_0
    #     Tested on: exp, Gaussian, TRUE compact (1-u)^2 1_{u<=1} (kink-split),
    #     signed 3(1+u)^{-1.4} - (1+u)^{-1.2} (signed f_2 = 2.5), and Stieltjes p=3/2.
    def eval_piA_adapt(z, f_fn, f0):
        if z <= 80.0:
            al = 0.5 * U256
            wa = W256
            A_v = al * (1.0 - al)
            return float(np.sum(wa * 6.0 * z * A_v * f_fn(A_v * z) / f0))
        a1 = 40.0 / z
        al1 = a1 * (U256 ** 3)
        wa1 = 2.0 * a1 * 3.0 * (U256 ** 2) * W256
        t_lo, t_hi = math.log(a1), math.log(0.5)
        t_v = t_lo + (t_hi - t_lo) * U256
        al2 = np.exp(t_v)
        wa2 = 2.0 * al2 * (t_hi - t_lo) * W256
        al = np.concatenate([al1, al2])
        wa = np.concatenate([wa1, wa2])
        A_v = al * (1.0 - al)
        return float(np.sum(wa * 6.0 * z * A_v * f_fn(A_v * z) / f0))

    x_lo = -40.0 + 40.0 * U256
    dx_lo = 40.0 * W256
    x_mid = 80.0 * U256
    dx_mid = 80.0 * W256
    x_hi = 80.0 + 120.0 * U256
    dx_hi = 120.0 * W256
    xs = np.concatenate([x_lo, x_mid, x_hi])
    dxs = np.concatenate([dx_lo, dx_mid, dx_hi])
    zs = np.exp(xs)

    gauge_int_checks = {}
    max_g_err = 0.0
    for name, f_fn, f2_signed in [
        ("exp_minus_u", lambda u: np.exp(-u), 1.0),
        ("Gaussian_exp_minus_u_sq", lambda u: np.exp(-(u * u)), 0.5 * math.sqrt(math.pi)),
        ("signed_3p1.4_minus_p1.2", lambda u: 3.0 * ((1.0 + u) ** (-1.4)) - ((1.0 + u) ** (-1.2)), 3.0 / 0.4 - 1.0 / 0.2),
        ("Stieltjes_p1.5", lambda u: (1.0 + u) ** (-1.5), 2.0),
    ]:
        f0 = float(f_fn(0.0))
        piA = np.array([eval_piA_adapt(float(z), f_fn, f0) for z in zs])
        num = float(np.sum(dxs * piA))
        ex = 6.0 * f2_signed / f0
        rel = abs(num - ex) / abs(ex)
        max_g_err = max(max_g_err, rel)
        gauge_int_checks[name] = {"num": round(num, 12), "exact_6f2_over_f0": round(ex, 12), "rel_err": rel}

    # True compactly supported cutoff f(u) = (1 - u)^2 1_{u <= 1}: f_0 = 1, f_2 = 1/3 -> 6 f_2 / f_0 = 2.0
    # Split log-z at ln(4) with quadratic clustering at ln(4)^+ and exact alpha kink split at a_star!
    ln4 = math.log(4.0)
    xc1 = -35.0 + (ln4 + 35.0) * U256
    dxc1 = (ln4 + 35.0) * W256
    xc2 = ln4 + (35.0 - ln4) * (U256 ** 2)
    dxc2 = 2.0 * (35.0 - ln4) * U256 * W256
    xsc = np.concatenate([xc1, xc2])
    dxsc = np.concatenate([dxc1, dxc2])

    def piA_compact(z):
        if z <= 4.0:
            x = A256 * z
            return float(np.sum(W256 * 6.0 * z * A256 * ((1.0 - x) ** 2)))
        a_star = 2.0 / (z * (1.0 + math.sqrt(1.0 - 4.0 / z)))
        al1 = a_star * U256
        w1 = 2.0 * a_star * W256
        A1 = al1 * (1.0 - al1)
        return float(np.sum(w1 * 6.0 * z * A1 * ((1.0 - A1 * z) ** 2)))

    num_comp = float(np.sum(dxsc * np.array([piA_compact(math.exp(float(x))) for x in xsc])))
    rel_comp = abs(num_comp - 2.0) / 2.0
    max_g_err = max(max_g_err, rel_comp)
    gauge_int_checks["compact_1_minus_u_sq"] = {"num": round(num_comp, 12), "exact_6f2_over_f0": 2.0, "rel_err": rel_comp}
    assert max_g_err < 1e-12

    # 2B. Counterexample A: smooth positive trace-class f(u) = (1 + u)^{-5/2}
    #     Exact Pi_A(z) = z / (1 + z/4)^2, Im Pi_A(-s + i0^+) === 0 on all s > 4!
    #     1/Pi_A(z) = 1/z + 1/2 + z/16; adding +c z gives complex poles z = -4 +/- 4i/sqrt(c).
    ceA_err = 0.0
    for z_t in [0.5, 4.0, 25.0, -2.0 + 3.0j, 10.0 + 7.0j]:
        piA_num = complex(np.sum(W256 * 6.0 * z_t * A256 * ((1.0 + A256 * z_t) ** (-2.5))))
        piA_ex = z_t / ((1.0 + 0.25 * z_t) ** 2)
        ceA_err = max(ceA_err, abs(piA_num - piA_ex) / abs(piA_ex))
        inv_err = abs(1.0 / piA_ex - (1.0 / z_t + 0.5 + z_t / 16.0)) / abs(1.0 / piA_ex)
        ceA_err = max(ceA_err, inv_err)
    ceA_im_max = 0.0
    for s_val in [4.5, 10.0, 50.0]:
        val_con = PiA_cut_exact_contour(s_val, 2.5)
        ex_real = -s_val / ((1.0 - 0.25 * s_val) ** 2)
        ceA_im_max = max(ceA_im_max, abs(val_con.imag) / abs(ex_real))
        ceA_err = max(ceA_err, abs(val_con - ex_real) / abs(ex_real))
    # Check complex-conjugate poles when adding local YM counterterm +c z:
    for c_ym in [0.5, 2.0]:
        z_pole = -4.0 + 4.0j / math.sqrt(c_ym)
        piA_c_at_pole = z_pole / ((1.0 + 0.25 * z_pole) ** 2) + c_ym * z_pole
        ceA_err = max(ceA_err, abs(piA_c_at_pole))
    assert ceA_err < 1e-13

    # 2C. Counterexample B: signed f(u) = 3(1+u)^{-1.4} - (1+u)^{-1.2} (f_0 = 2, signed f_2 = 2.5)
    #     Integrable cut obeys zero-sum rule, yet Im Pi_A(-s + i0^+) > 0 at large s!
    x_p1 = 4.0 * (U256 ** 10)
    dx_p1 = 40.0 * (U256 ** 9) * W256
    x_p2 = 4.0 + 80.0 * U256
    dx_p2 = 80.0 * W256
    xh = np.concatenate([x_p1, x_p2])
    dxh = np.concatenate([dx_p1, dx_p2])
    yh = np.tanh(xh)
    log_t = math.log(4.0) + 2.0 * (xh + np.log(0.5 * (1.0 + np.exp(-2.0 * xh))))
    ts = np.exp(log_t)
    dt_jac = 2.0 * ts * yh * dxh

    def Im_PiA_grid(p):
        return np.array([
            (6.0 * t / (p - 1.0))
            * (0.5 * math.sin(math.pi * (p - 1.0)) * beta_fn(0.5, 2.0 - p) * (0.25 ** (1.0 - p)) * (yv ** (3.0 - 2.0 * p)) * (t ** (1.0 - p)))
            * (((1.0 - p) * t + 2.0) / (t * t * yv * yv))
            for t, yv in zip(ts, yh)
        ])

    im_ceB_ts = 0.5 * (3.0 * Im_PiA_grid(1.4) - Im_PiA_grid(1.2))
    ceB_zero_sum_err = abs(float(np.sum(dt_jac * im_ceB_ts / ts)))
    im_ceB_s10 = 0.5 * (3.0 * Im_PiA_closed(10.0, 1.4) - Im_PiA_closed(10.0, 1.2))
    im_ceB_s1e6 = 0.5 * (3.0 * Im_PiA_closed(1.0e6, 1.4) - Im_PiA_closed(1.0e6, 1.2))
    assert ceB_zero_sum_err < 1e-12 and im_ceB_s10 < 0.0 and im_ceB_s1e6 > 0.0

    # 2D. Stieltjes p in (1, 3/2): Cauchy + zero-sum rule + sign flip at s_A = 2/(p-1)
    cut_sign_checks = {}
    cauchy_A_err = 0.0
    for p in [1.25, 1.40]:
        s_A = 2.0 / (p - 1.0)
        imA_ts = Im_PiA_grid(p)
        for z_t in [0.5, 5.0, 20.0 + 10.0j, -2.0 + 3.0j]:
            piA_cauchy = -complex(np.sum(dt_jac * (imA_ts / math.pi) / (z_t + ts)))
            piA_direct = complex(np.sum(W256 * 6.0 * z_t * A256 * ((1.0 + A256 * z_t) ** (-p))))
            cauchy_A_err = max(cauchy_A_err, abs(piA_cauchy - piA_direct) / abs(piA_direct))
        sr_A = abs(float(np.sum(dt_jac * imA_ts / ts)))
        cauchy_A_err = max(cauchy_A_err, sr_A)
        im_lo = Im_PiA_closed(s_A - 0.5, p)
        im_hi = Im_PiA_closed(s_A + 1.0, p)
        assert im_lo > 0.0 and im_hi < 0.0
        cut_sign_checks[f"p={p}"] = {
            "exact_sign_zero_s_A": round(s_A, 6),
            "Im_PiA_below_sA": round(im_lo, 6),
            "Im_PiA_above_sA": round(im_hi, 6),
            "zero_sum_rule_err": sr_A,
        }

    # 2E. Critical endpoint p = 3/2: closed form, Pi_2 + 2 Pi_A = 12z/(z+4),
    #     AND ordinary cut integral = -6 pi (canceled to 0 only by +24 pi delta(s-4) from -24/(z+4)!):
    p15_A_err = 0.0
    for z_t in [1.0, 10.0, 100.0]:
        ex_A = (12.0 / math.sqrt(z_t)) * math.asin(math.sqrt(z_t / (z_t + 4.0))) - 24.0 / (z_t + 4.0)
        num_A = float(np.sum(W256 * 6.0 * z_t * A256 * ((1.0 + A256 * z_t) ** (-1.5))))
        ex_2 = 12.0 - (24.0 / math.sqrt(z_t)) * math.asin(math.sqrt(z_t / (z_t + 4.0)))
        p15_A_err = max(p15_A_err, abs(num_A - ex_A), abs((ex_2 + 2.0 * ex_A) - 12.0 * z_t / (z_t + 4.0)))
    # At p = 3/2: C_{3/2}(t) = pi / sqrt(t), so Eq. (4.4) gives Im Pi_A(-t+i0^+) = -6 pi / sqrt(t).
    # Ordinary open-cut integral: int_4^infty (-6 pi / t^{3/2}) dt = -6 pi (using t = 4 / sin^2(phi),
    # dt/t = 2 cot(phi) dphi), canceled to 0 only when adding +24 pi delta(t - 4) / 4 = +6 pi from -24/(z+4).
    phi_v = 0.5 * math.pi * U256
    w_phi = 0.5 * math.pi * W256
    t_phi = 4.0 / (np.sin(phi_v) ** 2)
    imA_p15_closed_check = max(abs(Im_PiA_closed(s_v, 1.5) - (-6.0 * math.pi / math.sqrt(s_v))) for s_v in [4.5, 10.0, 50.0])
    # Integrate numerically on t = 4 / sin^2(phi): dt/t = 2 cos(phi)/sin(phi) dphi
    p15_open_cut_int = float(np.sum(w_phi * (2.0 * np.cos(phi_v) / np.sin(phi_v)) * np.array([Im_PiA_closed(float(tv), 1.5) for tv in t_phi])))
    p15_open_cut_err = abs(p15_open_cut_int - (-6.0 * math.pi))
    p15_atom_contrib = 24.0 * math.pi / 4.0  # int (+24 pi delta(t-4) / t) dt = +6 pi!
    p15_total_with_atom = p15_open_cut_int + p15_atom_contrib
    assert p15_open_cut_err < 1e-13 and abs(p15_total_with_atom) < 1e-13 and imA_p15_closed_check < 1e-14

    cut_sign_checks["p=1.5"] = {
        "exact_sign_zero_s_A": 4.0,
        "Im_PiA_open_cut_formula_err": imA_p15_closed_check,
        "ordinary_open_cut_integral_vs_minus_6pi": [round(p15_open_cut_int, 10), round(-6.0 * math.pi, 10)],
        "total_including_threshold_atom_24pi_delta": p15_total_with_atom,
        "p1.5_closed_form_and_Pi2_plus_2PiA_err": p15_A_err,
    }

    # 2F. Open-cut negativity for p in (3/2, 2) via independent complex alpha-contour deformation
    #     (threshold (s-4)^{1/2-p} is non-integrable, so ordinary zero-sum rule does NOT apply):
    pgt32_checks = {}
    max_pgt32_err = 0.0
    for p in [1.65, 1.75]:
        s_A = 2.0 / (p - 1.0)
        assert s_A < 4.0
        samples = {}
        for s_val in [4.5, 10.0, 50.0]:
            im_ex = Im_PiA_closed(s_val, p)
            im_con = PiA_cut_exact_contour(s_val, p).imag
            rel = abs(im_ex - im_con) / abs(im_ex)
            max_pgt32_err = max(max_pgt32_err, rel)
            assert im_ex < 0.0 and im_con < 0.0
            samples[f"s={s_val}"] = {"Im_PiA_exact": round(im_ex, 8), "contour_rel_err": rel}
        pgt32_checks[f"p={p}"] = {"s_A_below_4": round(s_A, 6), "all_open_cut_s_gt_4_negative": True, "samples": samples}

    max_res = max(max_g_err, ceA_err, ceB_zero_sum_err, cauchy_A_err, p15_A_err, p15_open_cut_err, imA_p15_closed_check, max_pgt32_err)
    assert max_res < 1e-12
    return {
        "status": "PASS",
        "universal_gauge_log_integral_checks": gauge_int_checks,
        "counterexample_A_p2.5_zero_open_cut": {
            "exact_PiA_and_contact_and_complex_poles_err": ceA_err,
            "max_Im_PiA_on_open_cut": ceA_im_max,
        },
        "counterexample_B_signed_positive_high_s": {
            "zero_sum_rule_err": ceB_zero_sum_err,
            "Im_PiA_at_s10_negative": round(im_ceB_s10, 8),
            "Im_PiA_at_s1e6_positive": round(im_ceB_s1e6, 8),
        },
        "gauge_cut_sign_flip_checks": cut_sign_checks,
        "gauge_open_cut_p_in_3half_to_2_contour_checks": pgt32_checks,
        "max_residual": float(max_res),
    }


# =============================================================================
# Helpers for Tests 3 & 4
# =============================================================================
def Pi_Dirac_complex(z, p, c_nm=0.0):
    u = 1.0 + A256 * z
    t1 = z * (u ** (1.0 - p))
    t2 = np.expm1((2.0 - p) * np.log(u)) / (p - 2.0)
    pi2 = np.sum(W256 * (3.0 * t1 + 12.0 * t2))
    pi0 = np.sum(W256 * (-1.5 * t1 - 15.0 * t2 + c_nm * z * t1))
    return complex(pi2), complex(pi0)


def exact_cut_Im_Pi(s, p, c_nm=0.0, v_exact=None):
    v = math.sqrt(1.0 - 4.0 / s) if v_exact is None else v_exact
    Cp = 0.5 * math.sin(math.pi * (p - 1.0)) * beta_fn(0.5, 2.0 - p) * (0.25 ** (1.0 - p)) * (v ** (3.0 - 2.0 * p)) * (s ** (1.0 - p))
    im2 = 3.0 * Cp * s * ((3.0 - 2.0 * p) + 8.0 / s) / (5.0 - 2.0 * p)
    im0 = Cp * (3.0 * (p * s - 10.0) / (5.0 - 2.0 * p) - c_nm * (s * s))
    return im2, im0


def exact_cut_Pi_singularity_split(s, p, c_nm=0.0, v_exact=None):
    v = math.sqrt(1.0 - 4.0 / s) if v_exact is None else v_exact
    a_m = 2.0 / (s * (1.0 + v))
    a_p = 0.5 * (1.0 + v)
    t_01 = 0.5 * (UG128 + 1.0)
    wt_01 = 0.5 * WG128
    r_pow = 6.0
    x_out = t_01 ** r_pow
    jac_out = r_pow * (t_01 ** (r_pow - 1.0))
    al_out = a_m * (1.0 - x_out)
    u_out = s * (a_m * x_out) * (a_p - al_out)
    w_out = 2.0 * a_m * wt_01 * jac_out

    re_t1_out = float(np.sum(w_out * (-s) * (u_out ** (1.0 - p))))
    re_t2_out = float(np.sum(w_out * ((u_out ** (2.0 - p)) - 1.0) / (p - 2.0)))
    re_zt1_out = float(np.sum(w_out * (s * s) * (u_out ** (1.0 - p))))

    half_v = 0.5 * v
    u_in = s * (half_v * x_out) * (v - half_v * x_out)
    w_in = 2.0 * half_v * wt_01 * jac_out
    ph1 = np.exp(1j * math.pi * (1.0 - p))
    ph2 = np.exp(1j * math.pi * (2.0 - p))

    c_t1_in = complex(np.sum(w_in * (-s) * (u_in ** (1.0 - p))) * ph1)
    c_t2_in = complex(np.sum(w_in * (((u_in ** (2.0 - p)) * ph2) - 1.0) / (p - 2.0)))
    c_zt1_in = complex(np.sum(w_in * (s * s) * (u_in ** (1.0 - p))) * ph1)

    T1 = re_t1_out + c_t1_in
    T2 = re_t2_out + c_t2_in
    ZT1 = re_zt1_out + c_zt1_in
    return 3.0 * T1 + 12.0 * T2, -1.5 * T1 - 15.0 * T2 + c_nm * ZT1


# =============================================================================
# TEST 3: Spin-2 CBF Window, Contact Term, p->2 Limit, Scaling & Spin-2 UV
# =============================================================================
def test_3_spin2_cbf_contact_limit_scaling_and_uv():
    # 3A. Exact CBF Stieltjes integral for Pi_2^Dirac across p in {1.15, 1.25, 1.40, 1.50}:
    x_p1 = 4.0 * (U256 ** 2)
    dx_p1 = 8.0 * U256 * W256
    x_p2 = 4.0 + 146.0 * U256
    dx_p2 = 146.0 * W256
    xh = np.concatenate([x_p1, x_p2])
    dxh = np.concatenate([dx_p1, dx_p2])
    yh = np.tanh(xh)
    log_t = math.log(4.0) + 2.0 * (xh + np.log(0.5 * (1.0 + np.exp(-2.0 * xh))))
    ts = np.exp(log_t)
    dt_over_t = 2.0 * yh * dxh

    stieltjes_err = 0.0
    test_zs = [0.5, 5.0, 50.0, -2.0 + 3.0j, -10.0 + 5.0j, 20.0 + 15.0j]
    for p in [1.15, 1.25, 1.40, 1.50]:
        im2_ts = np.array([exact_cut_Im_Pi(float(t), p, 0.0, v_exact=float(yv))[0] for t, yv in zip(ts, yh)])
        assert float(np.min(im2_ts)) > 0.0
        for z in test_zs:
            pc = complex(np.sum((z / (z + ts)) * (im2_ts / math.pi) * dt_over_t))
            pd, _ = Pi_Dirac_complex(z, p, 0.0)
            stieltjes_err = max(stieltjes_err, abs(pc - pd) / abs(pd))

    # 3B. Exact closed form and explicit contact term c_inf(3/2) = 1/12 in G_2(z) = 1/Pi_2(z):
    #     At p = 3/2: Pi_2(z) = 12 - (24/sqrt(z)) arcsin(sqrt(z/(z+4))) -> +12 as z -> +infty.
    #     For z = -s + i0^+ (s > 4): Pi_2(-s+i0^+) = 12 - (24/sqrt(s)) arccosh(sqrt(s/(s-4))) + i * 12 pi / sqrt(s)
    #     So G_2(z) = 1/12 + 1/z + int_4^infty rho_2(s)/(z+s) ds with rho_2(s) = Im Pi_2 / (pi |Pi_2|^2)!
    p15_err = max(
        abs(Pi_Dirac_complex(z, 1.5, 0.0)[0].real - (12.0 - (24.0 / math.sqrt(z)) * math.asin(math.sqrt(z / (z + 4.0)))))
        for z in [1.0, 10.0, 100.0]
    )
    # Check G_2(z) = 1/12 + 1/z + int_4^infty rho_2(s)/(z+s) ds at p = 3/2 on s = 4 cosh^2(x):
    # Note: sqrt(s/(s-4)) = coth(x), so arccosh(sqrt(s/(s-4))) = ln(coth(x/2)) = -ln(tanh(x/2))!
    # Smooth everywhere with log-clustering near x=0 (s=4) and exponential decay as x -> infty:
    xp_1 = 4.0 * (U256 ** 3)
    dxp_1 = 12.0 * (U256 ** 2) * W256
    xp_2 = 4.0 + 36.0 * U256
    dxp_2 = 36.0 * W256
    xp = np.concatenate([xp_1, xp_2])
    dxp = np.concatenate([dxp_1, dxp_2])
    s_p15 = 4.0 * (np.cosh(xp) ** 2)
    ds_p15 = 8.0 * np.cosh(xp) * np.sinh(xp) * dxp
    acosh_val = -np.log(np.tanh(0.5 * xp))
    pi2_cut_p15 = 12.0 - (24.0 / np.sqrt(s_p15)) * acosh_val + 1j * (12.0 * math.pi / np.sqrt(s_p15))
    rho2_p15 = pi2_cut_p15.imag / (math.pi * (np.abs(pi2_cut_p15) ** 2))
    assert float(np.min(rho2_p15)) > 0.0
    g2_p15_contact_err = 0.0
    for z_t in [0.5, 5.0, 50.0, -2.0 + 3.0j]:
        g2_kl = 1.0 / 12.0 + 1.0 / z_t + complex(np.sum(ds_p15 * rho2_p15 / (z_t + s_p15)))
        g2_dir = 1.0 / (12.0 - (24.0 / np.sqrt(z_t)) * np.arcsin(np.sqrt(z_t / (z_t + 4.0))))
        g2_p15_contact_err = max(g2_p15_contact_err, abs(g2_kl - g2_dir) / abs(g2_dir))
    assert g2_p15_contact_err < 1e-12

    # 3C. Smooth removable p -> 2 limit of Eqs. (5.1)-(5.2):
    #     At p = 2: ((1+Az)^{2-p} - 1)/(p-2) -> -ln(1 + Az)!
    p2_limit_err = 0.0
    eps_p = 1e-7
    for z_t in [1.0, 10.0 + 3.0j]:
        pi2_exact_p2 = complex(np.sum(W256 * (3.0 * z_t / (1.0 + A256 * z_t) - 12.0 * np.log(1.0 + A256 * z_t))))
        pi0_exact_p2 = complex(np.sum(W256 * (-1.5 * z_t / (1.0 + A256 * z_t) + 15.0 * np.log(1.0 + A256 * z_t))))
        pi2_avg = 0.5 * (Pi_Dirac_complex(z_t, 2.0 - eps_p)[0] + Pi_Dirac_complex(z_t, 2.0 + eps_p)[0])
        pi0_avg = 0.5 * (Pi_Dirac_complex(z_t, 2.0 - eps_p)[1] + Pi_Dirac_complex(z_t, 2.0 + eps_p)[1])
        p2_limit_err = max(p2_limit_err, abs(pi2_avg - pi2_exact_p2) / abs(pi2_exact_p2), abs(pi0_avg - pi0_exact_p2) / abs(pi0_exact_p2))
    assert p2_limit_err < 1e-11

    # 3D. Exact massive-fermion scaling Pi_J^b(z) = b * Pi_J(z/b) for J = 2, 0, A:
    b_val = 2.75
    massive_err = 0.0
    for p in [1.25, 1.40]:
        for z in [1.0, 10.0 + 4.0j]:
            u_b = b_val + A256 * z
            t1_b = z * (u_b ** (1.0 - p)) * (b_val ** (p - 1.0))
            t2_b = ((u_b ** (2.0 - p)) - (b_val ** (2.0 - p))) * (b_val ** (p - 1.0)) / (p - 2.0)
            pi2_b_dir = complex(np.sum(W256 * (3.0 * t1_b + 12.0 * t2_b)))
            pi0_b_dir = complex(np.sum(W256 * (-1.5 * t1_b - 15.0 * t2_b)))
            piA_b_dir = complex(np.sum(W256 * 6.0 * z * A256 * (u_b ** (-p)) * (b_val ** p)))
            pi2_sc, pi0_sc = Pi_Dirac_complex(z / b_val, p, 0.0)
            piA_sc = complex(np.sum(W256 * 6.0 * (z / b_val) * A256 * ((1.0 + A256 * (z / b_val)) ** (-p))))
            massive_err = max(
                massive_err,
                abs(pi2_b_dir - b_val * pi2_sc) / abs(pi2_b_dir),
                abs(pi0_b_dir - b_val * pi0_sc) / abs(pi0_b_dir),
                abs(piA_b_dir - b_val * piA_sc) / abs(piA_b_dir),
            )

    # 3E. Exact 3D Fourier coefficient for the SPIN-2 UV potential contribution V_UV^{(2)}(r) ~ -r^{-(2p-1)}:
    #     int d^3k/(2pi)^3 e^{ik.r} / k^{2a} = Gamma(3/2 - a) / (4^a pi^{3/2} Gamma(a)) * r^{2a - 3}
    #     Here a = 2 - p (so 2a - 3 = 1 - 2p -> r^{-(2p-1)}). Verify via exact radial sine integral:
    uv_coeff_err = 0.0
    r_test = 1.0
    for p in [1.15, 1.25, 1.40]:
        a_exp = 2.0 - p
        ex_c = math.gamma(p - 0.5) / ((4.0 ** a_exp) * (math.pi ** 1.5) * math.gamma(a_exp))
        # Analytic identity: (1/(2 pi^2 r)) int_0^infty k^{1-2a} sin(kr) dk
        # = (1/(2 pi^2)) Gamma(2 - 2a) sin(pi (1 - a)) = Gamma(2p - 2) sin(pi(p-1)) / (2 pi^2)
        sine_c = math.gamma(2.0 * p - 2.0) * math.sin(math.pi * (p - 1.0)) / (2.0 * math.pi * math.pi)
        uv_coeff_err = max(uv_coeff_err, abs(ex_c - sine_c) / ex_c)
        # Also verify UV asymptotics of Pi_2(z) ~ A_p z^{2-p} directly at z = 1e8:
        A_p = (3.0 * (3.0 - 2.0 * p) / (5.0 - 2.0 * p)) * beta_fn(2.0 - p, 2.0 - p)
        z_big = 1.0e8
        a_cut = 1.0e-3
        al1 = a_cut * (U256 ** 4)
        wa1 = 2.0 * a_cut * 4.0 * (U256 ** 3) * W256
        al2 = a_cut + (0.5 - a_cut) * U256
        wa2 = 2.0 * (0.5 - a_cut) * W256
        al_u = np.concatenate([al1, al2])
        wa_u = np.concatenate([wa1, wa2])
        A_u = al_u * (1.0 - al_u)
        u_big = 1.0 + A_u * z_big
        pi2_big = float(np.sum(wa_u * (3.0 * z_big * (u_big ** (1.0 - p)) + 12.0 * ((u_big ** (2.0 - p)) - 1.0) / (p - 2.0))))
        ratio_uv = pi2_big / (A_p * (z_big ** (2.0 - p)))
        assert abs(ratio_uv - 1.0) < 1e-3

    max_res = max(stieltjes_err, p15_err, g2_p15_contact_err, p2_limit_err, massive_err, uv_coeff_err)
    assert max_res < 1e-11
    return {
        "status": "PASS",
        "spin2_CBF_Stieltjes_max_rel_err": stieltjes_err,
        "p1.5_closed_form_err": p15_err,
        "p1.5_G2_with_contact_1_over_12_KL_err": g2_p15_contact_err,
        "removable_p_to_2_limit_err": p2_limit_err,
        "massive_fermion_scaling_max_rel_err": massive_err,
        "spin2_UV_potential_Fourier_coeff_err": uv_coeff_err,
        "max_residual": float(max_res),
    }


# =============================================================================
# TEST 4: Spin-0 Analytic CBF, Exact I/J Identity, Critical Curves & Phases
# =============================================================================
def test_4_analytic_spin0_cbf_boundaries_and_both_phases():
    # 4A. Verify exact algebraic reduction:
    #       I(z) = int_0^1 (1 + A z)^{1-p} da,  J(z) = int_0^1 (1 + A z)^{2-p} da
    #       J(z) = [1 + (2 - p)(2 + z/2) I(z)] / (5 - 2p)
    #       Pi_{0,c}(z) = [(3 p z + 30)/(5 - 2p) + c_nm z^2] I(z) - 30 / (5 - 2p)
    ij_err = 0.0
    for p in [1.15, 1.25, 1.40]:
        c_t = 0.12
        for z_t in [0.5, 5.0, -2.0 + 3.0j, 10.0 + 7.0j]:
            I_z = complex(np.sum(W256 * ((1.0 + A256 * z_t) ** (1.0 - p))))
            J_z = complex(np.sum(W256 * ((1.0 + A256 * z_t) ** (2.0 - p))))
            J_id = (1.0 + (2.0 - p) * (2.0 + 0.5 * z_t) * I_z) / (5.0 - 2.0 * p)
            pi0_id = ((3.0 * p * z_t + 30.0) / (5.0 - 2.0 * p) + c_t * z_t * z_t) * I_z - 30.0 / (5.0 - 2.0 * p)
            _, pi0_dir = Pi_Dirac_complex(z_t, p, c_t)
            ij_err = max(ij_err, abs(J_z - J_id) / abs(J_z), abs(pi0_id - pi0_dir) / abs(pi0_dir))
    assert ij_err < 1e-13

    # 4B. Pure analytic CBF check of F(z) = (z + 10/p) Pi_0^Dirac(z) / z:
    x_p1 = 4.0 * (U256 ** 2)
    dx_p1 = 8.0 * U256 * W256
    x_p2 = 4.0 + 146.0 * U256
    dx_p2 = 146.0 * W256
    xh = np.concatenate([x_p1, x_p2])
    dxh = np.concatenate([dx_p1, dx_p2])
    yh = np.tanh(xh)
    log_t = math.log(4.0) + 2.0 * (xh + np.log(0.5 * (1.0 + np.exp(-2.0 * xh))))
    ts = np.exp(log_t)
    dt_over_t = 2.0 * yh * dxh

    F_cbf_err = 0.0
    for p in [1.15, 1.25, 1.40]:
        s0 = 10.0 / p
        imF_ts = np.array([(s0 - float(t)) * (-exact_cut_Im_Pi(float(t), p, 0.0, v_exact=float(yv))[1] / float(t)) for t, yv in zip(ts, yh)])
        assert float(np.min(imF_ts)) >= -1e-15
        for z in [0.5, 5.0, -2.0 + 3.0j, 15.0 + 8.0j]:
            F_cbf = s0 + complex(np.sum((z / (z + ts)) * (imF_ts / math.pi) * dt_over_t))
            _, pi0_d = Pi_Dirac_complex(z, p, 0.0)
            F_dir = (z + s0) * pi0_d / z
            F_cbf_err = max(F_cbf_err, abs(F_cbf - F_dir) / abs(F_dir))

    # 4C. Exact tricritical point p_tri = 15*sqrt(2) - 20:
    p_tri = 15.0 * math.sqrt(2.0) - 20.0
    c_star_tri = 3.0 * (p_tri ** 2) / (40.0 * (5.0 - 2.0 * p_tri))
    c_edge_tri = 3.0 * (5.0 - 4.0 * p_tri) / (4.0 * (5.0 - 2.0 * p_tri))
    tri_err = abs(c_star_tri - c_edge_tri)

    # 4D. Critical curve c_nm = c_nm^*(p): at s = 20/p, bracket vanishes so
    #     Pi_{0,c^*}(-20/p + i0^+) = -30/(5-2p) != 0 and rho_0(20/p) = 0 (NO embedded atom!):
    crit_cstar_checks = {}
    crit_cstar_err = 0.0
    # 3-panel cut grid for KL superconvergence checks (dense on [0, 2] & [2, 20], tail to x=70):
    xk1 = 2.0 * (U256 ** 3)
    dxk1 = 6.0 * (U256 ** 2) * W256
    xk2 = 2.0 + 18.0 * U256
    dxk2 = 18.0 * W256
    xk3 = 20.0 + 50.0 * U256
    dxk3 = 50.0 * W256
    xk = np.concatenate([xk1, xk2, xk3])
    dxk = np.concatenate([dxk1, dxk2, dxk3])
    yk = np.tanh(xk)
    log_s = math.log(4.0) + 2.0 * (xk + np.log(0.5 * (1.0 + np.exp(-2.0 * xk))))
    ss = np.exp(log_s)
    ds_jac = 2.0 * ss * yk * dxk

    for p in [1.15, 1.30]:
        c_star = 3.0 * (p * p) / (40.0 * (5.0 - 2.0 * p))
        c_edge = 3.0 * (5.0 - 4.0 * p) / (4.0 * (5.0 - 2.0 * p))
        s_zero = 20.0 / p
        _, pi0_at_sz = exact_cut_Pi_singularity_split(s_zero, p, c_star)
        exact_val_sz = -30.0 / (5.0 - 2.0 * p)
        err_sz = abs(pi0_at_sz - exact_val_sz) / abs(exact_val_sz)
        rho_at_sz = -pi0_at_sz.imag / (2.0 * math.pi * (abs(pi0_at_sz) ** 2))
        crit_cstar_err = max(crit_cstar_err, err_sz, abs(rho_at_sz))
        assert abs(pi0_at_sz.real - exact_val_sz) < 1e-12 and abs(rho_at_sz) < 1e-13

        # Also verify superconvergence on the critical curve c = c_star:
        if c_star > c_edge:
            lo, hi = -3.9999999, -1e-4
            v_lo = Pi_Dirac_complex(lo, p, c_star)[1].real
            v_hi = Pi_Dirac_complex(hi, p, c_star)[1].real
            assert v_lo * v_hi < 0.0
            z0 = brentq(lambda x: Pi_Dirac_complex(x, p, c_star)[1].real, lo, hi, xtol=1e-14, rtol=1e-14)
            u_z0 = 1.0 + A256 * z0
            dt1 = (u_z0 ** (1.0 - p)) + z0 * (1.0 - p) * A256 * (u_z0 ** (-p))
            dt2 = -A256 * (u_z0 ** (1.0 - p))
            dzt1 = 2.0 * z0 * (u_z0 ** (1.0 - p)) + (z0 * z0) * (1.0 - p) * A256 * (u_z0 ** (-p))
            Z0_c = -1.0 / (2.0 * float(np.sum(W256 * (-1.5 * dt1 - 15.0 * dt2 + c_star * dzt1))))
        else:
            Z0_c = 0.0
        rho0_c = np.zeros_like(ss)
        for idx, sv in enumerate(ss):
            _, p0_s = exact_cut_Pi_singularity_split(float(sv), p, c_star, v_exact=float(yk[idx]))
            assert p0_s.imag <= 1e-14
            rho0_c[idx] = max(0.0, -p0_s.imag) / (2.0 * math.pi * (abs(p0_s) ** 2))
        sr_c_err = abs((Z0_c + float(np.sum(ds_jac * rho0_c))) - 0.5)
        crit_cstar_err = max(crit_cstar_err, sr_c_err)
        crit_cstar_checks[f"p={p}"] = {
            "s_zero_20_over_p": round(s_zero, 6),
            "Pi0_at_s_zero": round(pi0_at_sz.real, 8),
            "exact_minus_30_over_5m2p": round(exact_val_sz, 8),
            "rho0_at_s_zero": abs(rho_at_sz),
            "superconvergence_err_on_c_star": sr_c_err,
        }
    assert crit_cstar_err < 1e-11

    # 4E. Branch-edge boundary c_nm = c_edge(p) (and bare p = 5/4, c_nm = 0):
    #     Pi_{0,c}(-4) = 0 and Pi_{0,c}(-4 + delta) ~ C * delta^{3/2 - p} (branch-point zero, no isolated atom!)
    edge_checks = {}
    for label, p, c_use in [
        ("bare_p1.25_c0", 1.25, 0.0),
        ("edge_p1.15_c_edge", 1.15, 3.0 * (5.0 - 4.0 * 1.15) / (4.0 * (5.0 - 2.0 * 1.15))),
    ]:
        pi0_m4_exact = (12.0 * (4.0 * p - 5.0) / (5.0 - 2.0 * p) + 16.0 * c_use) / (3.0 - 2.0 * p)
        assert abs(pi0_m4_exact) < 1e-14
        # Evaluate Pi_{0,c}(-4 + delta) at delta = 1e-6, 1e-7 using exact I(-4 + delta)
        # Note: for u = 1 + A(-4 + delta) = (1-2a)^2 + A delta, cluster alpha near 1/2: a = 0.5 - 0.5 * t^4
        t_v = U256
        s_a = 0.5 * (t_v ** 4)
        ds_a = 2.0 * (t_v ** 3) * W256
        al_e = 0.5 - s_a
        A_e = al_e * (1.0 - al_e)
        vals_d = []
        for delta in [1e-6, 1e-7]:
            z_e = -4.0 + delta
            u_e = 4.0 * (s_a ** 2) + A_e * delta
            I_e = float(np.sum(2.0 * ds_a * (u_e ** (1.0 - p))))
            pi0_e = ((3.0 * p * z_e + 30.0) / (5.0 - 2.0 * p) + c_use * z_e * z_e) * I_e - 30.0 / (5.0 - 2.0 * p)
            vals_d.append(abs(pi0_e))
        obs_exp = math.log(vals_d[0] / vals_d[1]) / math.log(10.0)
        ex_exp = 1.5 - p
        assert abs(obs_exp - ex_exp) < 5e-3
        edge_checks[label] = {
            "Pi0_at_minus4": abs(pi0_m4_exact),
            "observed_scaling_exponent_near_minus4": round(obs_exp, 6),
            "exact_exponent_3half_minus_p": round(ex_exp, 6),
        }

    # 4F. Interior Phase I (no-scalaron) and Phase II (scalaron + continuum) checks with bracket assertions:
    phase_cases = [
        ("Phase_I_NoScalaron_p1.10", 1.10, 0.08, False),
        ("Phase_II_Scalaron_p1.25", 1.25, 1.5 * 3.0 * (1.25 ** 2) / (40.0 * (5.0 - 2.5)), True),
        ("Phase_II_Scalaron_p1.40", 1.40, 1.5 * 3.0 * (1.40 ** 2) / (40.0 * (5.0 - 2.8)), True),
    ]
    phase_results = {}
    kl_err = 0.0
    for label, p, c_use, expect_scalaron in phase_cases:
        c_star = 3.0 * (p * p) / (40.0 * (5.0 - 2.0 * p))
        c_edge = 3.0 * (5.0 - 4.0 * p) / (4.0 * (5.0 - 2.0 * p))
        assert c_use > c_star
        assert (c_use > c_edge) == expect_scalaron

        imH_ts = np.array([-exact_cut_Im_Pi(float(t), p, c_use, v_exact=float(yv))[1] / float(t) for t, yv in zip(ts, yh)])
        assert float(np.min(imH_ts)) > 0.0
        H_cbf_err = max(
            abs((1.0 + complex(np.sum((z / (z + ts)) * (imH_ts / math.pi) * dt_over_t))) - Pi_Dirac_complex(z, p, c_use)[1] / z)
            / abs(Pi_Dirac_complex(z, p, c_use)[1] / z)
            for z in [0.5, 10.0, -2.0 + 3.0j]
        )

        if expect_scalaron:
            lo, hi = -3.9999999, -1e-4
            v_lo = Pi_Dirac_complex(lo, p, c_use)[1].real
            v_hi = Pi_Dirac_complex(hi, p, c_use)[1].real
            assert v_lo > 0.0 and v_hi < 0.0  # explicit bracket assertion!
            z0 = brentq(lambda x: Pi_Dirac_complex(x, p, c_use)[1].real, lo, hi, xtol=1e-14, rtol=1e-14)
            m0_sq = -z0
            u_z0 = 1.0 + A256 * z0
            dt1 = (u_z0 ** (1.0 - p)) + z0 * (1.0 - p) * A256 * (u_z0 ** (-p))
            dt2 = -A256 * (u_z0 ** (1.0 - p))
            dzt1 = 2.0 * z0 * (u_z0 ** (1.0 - p)) + (z0 * z0) * (1.0 - p) * A256 * (u_z0 ** (-p))
            slope_ex = float(np.sum(W256 * (-1.5 * dt1 - 15.0 * dt2 + c_use * dzt1)))
            Z0 = -1.0 / (2.0 * slope_ex)
            assert Z0 > 0.0
        else:
            pi0_m4 = (12.0 * (4.0 * p - 5.0) / (5.0 - 2.0 * p) + 16.0 * c_use) / (3.0 - 2.0 * p)
            assert pi0_m4 < 0.0
            m0_sq, Z0 = None, 0.0

        rho0 = np.zeros_like(ss)
        for idx, sv in enumerate(ss):
            _, pi0_s = exact_cut_Pi_singularity_split(float(sv), p, c_use, v_exact=float(yk[idx]))
            assert pi0_s.imag < 0.0
            rho0[idx] = -pi0_s.imag / (2.0 * math.pi * (abs(pi0_s) ** 2))
        int_rho0 = float(np.sum(ds_jac * rho0))
        sr_err = abs((Z0 + int_rho0) - 0.5)

        recon_err = 0.0
        for zt in [0.5, 5.0, -2.0 + 3.0j, 10.0 + 8.0j]:
            G0_kl = -1.0 / (2.0 * zt) + (Z0 / (zt + m0_sq) if expect_scalaron else 0.0) + complex(np.sum(ds_jac * rho0 / (zt + ss)))
            G0_dir = -1.0 / (2.0 * Pi_Dirac_complex(zt, p, c_use)[1])
            recon_err = max(recon_err, abs(G0_kl - G0_dir) / abs(G0_dir))

        kl_err = max(kl_err, H_cbf_err, sr_err, recon_err)
        phase_results[label] = {
            "p": p,
            "c_nm_star": round(c_star, 6),
            "c_edge": round(c_edge, 6),
            "c_used": round(c_use, 6),
            "H_c_CBF_rel_err": H_cbf_err,
            "scalaron_m0_sq": None if m0_sq is None else round(m0_sq, 6),
            "Z0": round(Z0, 8),
            "int_rho0": round(int_rho0, 8),
            "sum_rule_err_vs_0.5": sr_err,
            "KL_recon_err": recon_err,
        }

    max_res = max(ij_err, F_cbf_err, tri_err, crit_cstar_err, kl_err)
    assert max_res < 1e-11
    return {
        "status": "PASS",
        "exact_IJ_and_Pi0c_identity_err": ij_err,
        "pure_analytic_F_CBF_max_rel_err": F_cbf_err,
        "exact_tricritical_point_p_tri": round(p_tri, 10),
        "tricritical_cstar_eq_cedge_err": tri_err,
        "critical_curve_c_star_checks": crit_cstar_checks,
        "branch_edge_c_edge_scaling_checks": edge_checks,
        "simultaneous_KL_positive_phases": phase_results,
        "max_residual": float(max_res),
    }


def main():
    t1 = test_1_universal_mellin_nogo_and_bv_anchors()
    t2 = test_2_universal_gauge_log_integral_counterexamples_and_cuts()
    t3 = test_3_spin2_cbf_contact_limit_scaling_and_uv()
    t4 = test_4_analytic_spin0_cbf_boundaries_and_both_phases()

    out = {
        "suite": "4D Dirac Spectral-Action Dual Sum-Rule Obstructions & CBF Phase Structure — Verification Suite",
        "Test_1_UniversalMellinNoGo_and_BVAnchors": t1,
        "Test_2_GaugeLogIntegral_Counterexamples_and_Cuts": t2,
        "Test_3_Spin2CBF_ContactTerm_Scaling_and_UV": t3,
        "Test_4_AnalyticSpin0CBF_CriticalCurves_and_Phases": t4,
    }
    max_res = max(v["max_residual"] for v in (t1, t2, t3, t4))
    print(json.dumps(out, indent=2))
    print(f"\nALL 4 SUITES PASSED (0 warnings, max_residual = {max_res:.3e})")


if __name__ == "__main__":
    main()
