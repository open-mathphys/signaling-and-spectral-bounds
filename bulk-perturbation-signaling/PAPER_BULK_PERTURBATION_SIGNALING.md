# Quantitative No-Signaling Instability of Measurement-Dependent and Two-Boundary Gibbs Hidden-Variable Models

## Abstract

Bell-inequality violations ($S > 2$) under strict relativistic no-signaling can be reproduced by classical positive-measure hidden-variable models that relax measurement independence—most notably retrocausal, all-at-once, or two-boundary elliptic/Gibbs action models. While qualitative causal-discovery theorems establish that such explanations require fine-tuning to hide signaling, we derive a sharp three-tier hierarchy of **exact, quantitative first-order bulk-perturbation signaling lower bounds** for arbitrary continuous or discrete response spaces $(\Lambda, \mathcal{F}, \nu)$ in the $(2,2,2)$ CHSH scenario. Defining $\Sigma_{\mathrm{bulk}}^{\mathrm{tot}} = \Sigma_A(0)+\Sigma_A(1)+\Sigma_B(0)+\Sigma_B(1)$ as the sum of the four separate worst-case first-order marginal signaling rates, each maximized independently over bounded $L^\infty$ perturbations $\delta S_0(\lambda)$ ($\|\eta\|_\infty \le 1$) of the shared bulk prior/action (with all detector couplings fixed), we prove:

1. **General measurement-dependent models (arbitrary biased marginals):** $\Sigma_{\mathrm{bulk}}^{\mathrm{tot}} \ge \frac{1}{2}(S-2)$ (proved analytically via layer-cake decomposition on the setting 4-cycle and Fine's theorem, with asymptotically tight slope $\frac{1}{2}$ as $S \downarrow 2$).
2. **General measurement-dependent models (unbiased marginals):** $\Sigma_{\mathrm{bulk}}^{\mathrm{tot}} \ge \frac{2}{3}(S-2)$ and $\Sigma_{\mathrm{bulk}}^{\max} \ge \frac{1}{6}(S-2)$ (exact and sharp for every $S \in [2,4]$).
3. **Factorized two-boundary Gibbs models (unbiased marginals):** Because factorized Boltzmann weights $p_0(\lambda) f_A(x,a,\lambda) f_B(y,b,\lambda)/Z_{ab}$ obey a $\lambda$-independent cross-product identity $Z_{00}Z_{11}\mu_{00}\mu_{11} = Z_{01}Z_{10}\mu_{01}\mu_{10}$, the general linear-programming optimum is strictly unattainable; we prove the strictly stronger exact bounds
   $$\Sigma_{\mathrm{bulk}}^{\mathrm{tot}} \ge S - 2, \qquad \Sigma_{\mathrm{bulk}}^{\max} \ge \frac{S - 2}{4},$$
   and exhibit an explicit rank-1 factorized Gibbs witness ($Z_{ab}\equiv 1$) saturating **both** inequalities simultaneously for every $S \in [2,4]$.

In particular, demanding even first-order robustness of no-signaling against bounded bulk perturbations ($\Sigma_{\mathrm{bulk}}^{\mathrm{tot}} = 0$) enforces $|S| \le 2$ across all three classes. We illustrate these theorems on two explicitly solvable classical positive-measure two-boundary Gibbs toy models (illustrative statistical ensembles, not sourced 4D Einstein gravitational dynamics)—a scalar Gaussian elliptic handle (overshooting Tsirelson's bound toward $\sup S = 3$) and an $O(3)$ vector handle (reaching $S \to 4$ in the locked-throat limit $K, h \to \infty$, while saturating at $4\tanh(K/\sqrt{2})$ at fixed finite $K$)—and contrast their $O(\epsilon)$ bulk-perturbation and outcome-filter signaling against the all-orders no-signaling stability of quantum mechanics under arbitrary setting-independent non-unital bulk CPTP channels and local biased complete POVMs. All finite-dimensional algebraic identities, 81-corner pointwise checks, saturating witnesses, 81-strategy linear programs, and numerical quadrature / complex-step checks on the two toy models are verified by the companion script `verify_bulk_perturbation_signaling.py`.

---

## 1. Overview and Summary of Results

**Question.** Suppose a classical positive-measure hidden-variable model reproduces a no-signaling Bell–CHSH violation ($S > 2$) by allowing the latent distribution $\mu_{ab}(\lambda)$ to depend on the measurement settings $(a,b)$—for instance, through a two-boundary Gibbs partition function $Z_{ab}$ with a discrete symmetry that cancels marginal signaling at the symmetric point. Holding all detector couplings fixed, *what is the exact minimum (over all models reproducing $S$) of the worst-case first-order marginal signaling rates induced by bounded $L^\infty$ perturbations of the shared bulk prior/action alone?*

**Main results.** Across arbitrary measurable latent spaces $(\Lambda,\mathcal{F},\nu)$ and stochastic local response kernels, we establish a sharp three-tier hierarchy separating general measurement-dependent models (Class I) from factorized two-boundary Gibbs models (Class II):

| Model Class | Marginals | Total Bulk Sensitivity $\Sigma_{\mathrm{bulk}}^{\mathrm{tot}}$ | Peak Sensitivity $\Sigma_{\mathrm{bulk}}^{\max}$ | Sharpness |
| :--- | :--- | :---: | :---: | :--- |
| General measurement-dependent (Class I) | Arbitrary biased | $\ge \frac{1}{2}(S-2)$ | $\ge \frac{1}{8}(S-2)$ | Asymptotically sharp ($S \downarrow 2$) for $\Sigma_{\mathrm{bulk}}^{\mathrm{tot}}$ |
| General measurement-dependent (Class I) | Unbiased | $\ge \frac{2}{3}(S-2)$ | $\ge \frac{1}{6}(S-2)$ | Exact & simultaneous for all $S \in [2,4]$ |
| Factorized two-boundary Gibbs (Class II) | Unbiased | $\ge S - 2$ | $\ge \frac{1}{4}(S-2)$ | Exact & simultaneous for all $S \in [2,4]$ |

**What this document contains:**
- **Section 2** defines Classes I and II, derives the common cross-product identity $Z_{00}Z_{11}\mu_{00}\mu_{11} = Z_{01}Z_{10}\mu_{01}\mu_{10}$ characterizing Class II, and derives the exact first-order Fréchet signaling derivatives $\Sigma_A(a), \Sigma_B(b)$.
- **Section 3** proves Theorems 1–3 analytically (via layer-cake decomposition + Fine's theorem for biased Class I, 81-corner piecewise-linear bounds for unbiased Class I, and cross-product-constrained corner bounds for Class II), constructs explicit saturating witnesses for all three tiers, and notes the zero-sensitivity no-go corollary ($\Sigma_{\mathrm{bulk}}^{\mathrm{tot}} = 0 \implies |S| \le 2$).
- **Section 4** tests these bounds on two explicitly solvable classical two-boundary Gibbs toy models (a scalar Gaussian handle and an $O(3)$ vector handle, neither claiming 4D Einstein gravitational dynamics) and contrasts their $O(\epsilon)$ bulk-perturbation and outcome-filter signaling against the all-orders no-signaling stability of quantum CPTP channels and complete POVMs.
- **Sections 5–6** position the bounds concisely against directly related prior work, state the symmetry-preserving scope caveat, and document the standalone verification script `verify_bulk_perturbation_signaling.py`.

---

## 2. Model Classes and Bulk-Perturbation Signaling Sensitivity

Consider a bipartite $(2,2,2)$ Bell–CHSH scenario [1, 2] with binary settings $a, b \in \{0,1\}$ and binary outcomes $x, y \in \{+1, -1\}$. Let $P(x, y \mid a, b)$ be a no-signaling probability table with marginals
$$P_A(x \mid a) = \sum_y P(x,y\mid a,b), \qquad P_B(y \mid b) = \sum_x P(x,y\mid a,b),$$
means $m_A(a) = \sum_x x P_A(x\mid a) \in [-1,1]$, $m_B(b) = \sum_y y P_B(y\mid b) \in [-1,1]$, correlators $E_{ab} = \sum_{x,y} xy P(x,y\mid a,b)$, and CHSH value
$$S = \sum_{a,b \in \{0,1\}} s_{ab}\, E_{ab}, \qquad (s_{00}, s_{01}, s_{10}, s_{11}) = (+1, +1, +1, -1).$$

Let $(\Lambda, \mathcal{F}, \nu)$ be an arbitrary measurable latent space (finite, countable, or continuous). We consider two nested classes of classical positive-measure models:

- **Class I (General measurement-dependent / contextual positive-measure HV models).** The model consists of a positive bulk weight $p_0(\lambda) > 0$, setting-dependent nonnegative reweighting factors $g_{ab}(\lambda) \ge 0$ with finite partition functions $Z_{ab} = \int_\Lambda p_0(\lambda) g_{ab}(\lambda)\,d\nu(\lambda) \in (0, \infty)$, and normalized local response kernels $q_A(x\mid a,\lambda), q_B(y\mid b,\lambda) \in [0,1]$ ($\sum_x q_A = \sum_y q_B = 1$) with local means $A_a(\lambda) = \sum_x x\,q_A(x\mid a,\lambda) \in [-1,1]$ and $B_b(\lambda) = \sum_y y\,q_B(y\mid b,\lambda) \in [-1,1]$. Setting $\mu_{ab}(\lambda) := p_0(\lambda) g_{ab}(\lambda) / Z_{ab} \ge 0$ ($\int_\Lambda \mu_{ab}\,d\nu = 1$),
  $$P_{p_0}(x, y \mid a, b) = \int_\Lambda \mu_{ab}(\lambda)\, q_A(x\mid a,\lambda)\, q_B(y\mid b,\lambda)\, d\nu(\lambda). \tag{1}$$

- **Class II (Factorized two-boundary Gibbs / retrocausal action models).** A strict subclass of Class I in which the joint Boltzmann weight factorizes across the two detector boundaries given the bulk configuration $\lambda$:
  $$P_{p_0}(x, y \mid a, b) = \frac{1}{Z_{ab}} \int_\Lambda p_0(\lambda)\, f_A(x, a, \lambda)\, f_B(y, b, \lambda)\, d\nu(\lambda), \qquad f_A, f_B \ge 0. \tag{2}$$
  Defining $F_A(a,\lambda) := \sum_x f_A(x,a,\lambda)$ and $F_B(b,\lambda) := \sum_y f_B(y,b,\lambda)$, Eq. (2) takes the form (1) with $g_{ab}(\lambda) = F_A(a,\lambda) F_B(b,\lambda)$ and $q_A(x\mid a,\lambda) = f_A(x,a,\lambda)/F_A(a,\lambda)$ (defined arbitrarily where $F_A = 0$, since $\mu_{ab} = 0$ there). Crucially, every Class II model satisfies the **common cross-product identity** for $\nu$-a.e. $\lambda \in \Lambda$ (valid identically including at zero-measure boundaries):
  $$Z_{00} Z_{11}\, \mu_{00}(\lambda)\, \mu_{11}(\lambda) \;=\; Z_{01} Z_{10}\, \mu_{01}(\lambda)\, \mu_{10}(\lambda). \tag{3}$$
  *(Connection to Bayesian setting-factorization [3]:* Choosing an artificial setting prior $p(a,b) \propto Z_{ab}$ converts Eq. (3) into conditional independence of settings given $\lambda$, $p(a,b\mid\lambda) = p(a\mid\lambda) p(b\mid\lambda)$, while rank-1 $Z_{ab}$ corresponds to unconditionally factorized setting priors.)

### First-Order Bulk-Perturbation Signaling Derivative

Perturb only the bulk action/prior via $p_0(\lambda) \mapsto p_\epsilon(\lambda) = p_0(\lambda)\, e^{\epsilon\,\eta(\lambda)}$ with a measurable bounded perturbation $\eta \in L^\infty(\Lambda, \nu)$, $\|\eta\|_\infty \le 1$, leaving all local detector couplings ($q_A, q_B, g_{ab}$ or $f_A, f_B$) untouched. Writing $P_A(+1\mid a,b;\epsilon) = \int_\Lambda \mu_{ab}^{(\epsilon)}(\lambda)\, q_A(+1\mid a,\lambda)\,d\nu(\lambda)$ and using $\left.\frac{d}{d\epsilon}\mu_{ab}^{(\epsilon)}(\lambda)\right|_{\epsilon=0} = \mu_{ab}(\lambda)\big(\eta(\lambda) - \int \mu_{ab}\eta\,d\nu\big)$, together with no-signaling at $\epsilon = 0$ ($P_A(+1\mid a,0) = P_A(+1\mid a,1) = \frac{1 + m_A(a)}{2}$), yields the exact Fréchet derivative:
$$\left.\frac{d}{d\epsilon}\Big(P_A(+1\mid a,0;\epsilon) - P_A(+1\mid a,1;\epsilon)\Big)\right|_{\epsilon=0} = \frac{1}{2}\int_\Lambda \eta(\lambda)\,\big(\mu_{a0}(\lambda) - \mu_{a1}(\lambda)\big)\big(A_a(\lambda) - m_A(a)\big)\,d\nu(\lambda), \tag{4}$$
and symmetrically for Bob's marginal:
$$\left.\frac{d}{d\epsilon}\Big(P_B(+1\mid 0,b;\epsilon) - P_B(+1\mid 1,b;\epsilon)\Big)\right|_{\epsilon=0} = \frac{1}{2}\int_\Lambda \eta(\lambda)\,\big(\mu_{0b}(\lambda) - \mu_{1b}(\lambda)\big)\big(B_b(\lambda) - m_B(b)\big)\,d\nu(\lambda). \tag{5}$$

Notice that within each setting $(a,b)$, the $\int \mu_{ab}\eta\,d\nu$ normalization term vanishes identically at $\epsilon = 0$ by centering, since $\int_\Lambda \mu_{ab} (A_a - m_A(a))\,d\nu = 0$. Taking the supremum over bounded bulk perturbations $\|\eta\|_{L^\infty(\Lambda)} \le 1$ separately for each marginal defines the **response-weighted bulk-perturbation signaling sensitivities**:
$$\Sigma_A(a) := \frac{1}{2}\int_\Lambda \big|\mu_{a0}(\lambda) - \mu_{a1}(\lambda)\big|\,\big|A_a(\lambda) - m_A(a)\big|\,d\nu(\lambda), \tag{6}$$
$$\Sigma_B(b) := \frac{1}{2}\int_\Lambda \big|\mu_{0b}(\lambda) - \mu_{1b}(\lambda)\big|\,\big|B_b(\lambda) - m_B(b)\big|\,d\nu(\lambda), \tag{7}$$
with total sensitivity (the sum of the four separate worst-case rates) and peak sensitivity
$$\Sigma_{\mathrm{bulk}}^{\mathrm{tot}} := \Sigma_A(0) + \Sigma_A(1) + \Sigma_B(0) + \Sigma_B(1), \qquad \Sigma_{\mathrm{bulk}}^{\max} := \max\big\{\Sigma_A(0), \Sigma_A(1), \Sigma_B(0), \Sigma_B(1)\big\}. \tag{8}$$

---

## 3. Main Theorems: Exact Three-Tier Hierarchy

### Theorem 1 (General Class I, Arbitrary Biased Marginals)
*For every Class I hidden-variable model (1) reproducing a no-signaling table $P$ with arbitrary marginals $m_A(a), m_B(b) \in [-1,1]$ and CHSH value $S \ge 2$,*
$$\Sigma_{\mathrm{bulk}}^{\mathrm{tot}} \;\ge\; \frac{1}{2}(S - 2), \qquad \Sigma_{\mathrm{bulk}}^{\max} \;\ge\; \frac{S - 2}{8}. \tag{9}$$
*The linear slope $\frac{1}{2}$ is sharp as $S \downarrow 2$.*

**Proof.** Assume $S > 2$ (otherwise trivial). First construct a local no-signaling baseline $Q \in \mathcal{L}$ sharing the exact marginals $(m_A, m_B)$, with $S(Q) = 2$ and signed per-edge correlators $r_{ab} := s_{ab} E_{ab}(Q) \ge s_{ab} m_A(a) m_B(b)$:
- Let $P_{\mathrm{prod}}$ be the independent product table with marginals $(m_A, m_B)$, satisfying $S(P_{\mathrm{prod}}) = \sum_{a,b} s_{ab} m_A(a) m_B(b) \le 2$.
- Let $P_{\max}$ be the no-signaling table with the same marginals $(m_A, m_B)$ that independently maximizes each signed correlator $s_{ab} E_{ab}$ subject to $P_{\max} \ge 0$, namely $s_{ab} E_{ab}(P_{\max}) = 1 - |m_A(a) - s_{ab} m_B(b)|$, which dominates $s_{ab} E_{ab}(P)$ and $s_{ab} m_A(a) m_B(b)$ separately for every $(a,b)$ (the latter because $1 - |m_A - s_{ab} m_B| - s_{ab} m_A m_B = (1 \mp m_A)(1 \pm s_{ab} m_B) \ge 0$). Thus $S(P_{\max}) \ge S(P) > 2$.
- Interpolate $Q_\tau = (1-\tau) P_{\mathrm{prod}} + \tau P_{\max}$ ($\tau \in [0,1]$) and pick the unique $\tau^* \in [0,1)$ with $S(Q_{\tau^*}) = 2$. Set $Q := Q_{\tau^*}$. By convexity, $r_{ab} = s_{ab} E_{ab}(Q) \ge s_{ab} m_A(a) m_B(b)$ for every $(a,b)$.
- To verify $Q \in \mathcal{L}$, check all remaining 7 CHSH facets $S'(Q) = \sum_{a,b} s'_{ab} E_{ab}(Q)$: if $s' = -s$, $S'(Q) = -2 \le 2$; if $s' \neq \pm s$, then $s'$ and $s$ agree on exactly 2 edges and disagree on 2 edges, so $S(Q) + S'(Q)$ is the sum of twice two correlators (hence $\le 4$), giving $S'(Q) \le 4 - S(Q) = 2$. By Fine's theorem [4], $Q$ admits a probability distribution $\mathcal{D}$ over deterministic local strategies $(A^*_0, A^*_1, B^*_0, B^*_1) \in \{\pm 1\}^4$ with $\mathbb{E}_{\mathcal{D}}[A^*_a] = m_A(a)$, $\mathbb{E}_{\mathcal{D}}[B^*_b] = m_B(b)$, and $\mathbb{E}_{\mathcal{D}}[s_{ab} A^*_a B^*_b] = r_{ab}$. Because $\mathbb{E}_{\mathcal{D}}[S(A^*, B^*)] = 2$ and every deterministic strategy has $S \le 2$, $\mathcal{D}$ is supported exclusively on strategies with $S(A^*, B^*) = 2$.

Now apply the layer-cake representation $\mu_{ab}(\lambda) = \int_0^\infty \mathbf{1}_{\{\mu_{ab}(\lambda) > t\}}\,dt$ at each fixed $\lambda \in \Lambda$. For any height $t > 0$, let $E_t(\lambda) = \{(a,b) : \mu_{ab}(\lambda) > t\}$ be the active subset of the 4-cycle of settings $(0,0)\text{--}(0,1)\text{--}(1,1)\text{--}(1,0)$. Note that a setting-pair edge of the 4-cycle—say $(a,0)\text{--}(a,1)$, sharing Alice's response $A_a$—is cut by $E_t$ (one vertex in $E_t$, one outside) precisely when $|\mathbf{1}_{(a,0)\in E_t} - \mathbf{1}_{(a,1)\in E_t}| = 1$, and integrating this indicator over $t \in (0,\infty)$ recovers $|\mu_{a0}(\lambda) - \mu_{a1}(\lambda)|$. Denote by $\partial E_t$ the multiset of responses ($A_0, A_1, B_0, B_1$) associated with edges of the 4-cycle cut by $E_t$. We claim that for every subset $E_t$ and every $(A, B) \in [-1,1]^4$,
$$\sum_{(a,b) \in E_t} s_{ab}\, A_a B_b \;\le\; \sum_{(a,b) \in E_t} r_{ab} + \sum_{R \in \partial E_t} |R - m_R|. \tag{10}$$

Check all five topological classes of $E_t$ on the 4-cycle:
1. *$|E_t| = 0$:* $0 = 0$.
2. *$|E_t| = 4$ (full 4-cycle):* $\partial E_t = \emptyset$, and pointwise $\sum_{a,b} s_{ab} A_a B_b \le 2 = \sum_{a,b} r_{ab}$.
3. *Connected path of length 2 or 3* (e.g., $E_t = \{(0,0),(0,1)\}$ with cut endpoints $\partial E_t = \{B_0, B_1\}$ and internal response $A_0$, or $E_t = \{(0,0),(0,1),(1,0)\}$ with $\partial E_t = \{A_1, B_1\}$ and internal responses $\{A_0, B_0\}$): replace each cut-endpoint response $R \in \partial E_t$ by its mean $m_R$. Each cut endpoint appears in exactly one active term multiplied by an internal response of magnitude $\le 1$, incurring a cost of at most $|R - m_R|$. Since no active edge joins the two cut endpoints directly, the resulting modified score is affine in each endpoint mean $m_R$ (with internal responses fixed), and thus equals $\mathbb{E}_{(A^*, B^*)\sim\mathcal{D}}[\text{active score with } R \mapsto R^*]$. For any deterministic $(A^*, B^*) \in \operatorname{supp}(\mathcal{D})$, replacing only its internal response(s) by the fixed $(A, B)$ leaves all complement edges $(a,b)\notin E_t$ unchanged and produces a point in $[-1,1]^4$ with total CHSH score $\le 2 = \sum_{(a,b)\in E_t} s_{ab} A^*_a B^*_b + \sum_{(a,b)\notin E_t} s_{ab} A^*_a B^*_b$. Canceling the unchanged complement sum and taking $\mathbb{E}_{\mathcal{D}}$ yields $\le \sum_{(a,b)\in E_t} r_{ab}$.
4. *Singleton ($|E_t| = 1$, say $\{(a,b)\}$):* $\partial E_t = \{A_a, B_b\}$. Telescoping gives $s_{ab} A_a B_b - s_{ab} m_A(a) m_B(b) = s_{ab}(A_a - m_A(a))B_b + s_{ab} m_A(a)(B_b - m_B(b)) \le |A_a - m_A(a)| + |B_b - m_B(b)|$, and $s_{ab} m_A(a) m_B(b) \le r_{ab}$ by construction.
5. *Disconnected opposite pair* ($\{(0,0),(1,1)\}$ or $\{(0,1),(1,0)\}$): disjoint union of two singletons; summing the singleton bounds yields (10).

Integrating Eq. (10) over $t \in (0,\infty)$ and $\lambda \in \Lambda$ (using $\int_\Lambda \int_0^\infty \sum_{(a,b)\in E_t} r_{ab}\,dt\,d\nu = \sum_{a,b} r_{ab} = 2$ and $\int_\Lambda \int_0^\infty \mathbf{1}_{\{R \in \partial E_t\}} |R - m_R|\,dt\,d\nu = 2\Sigma_R$) yields $S \le 2 + 2\Sigma_{\mathrm{bulk}}^{\mathrm{tot}}$, proving Eq. (9).

*Asymptotic sharpness:* On the biased edge $P_t = t\,P_{\mathrm{PR}} + (1-t)\,D_0$ ($m_A = m_B = 1-t$, $S = 2 + 2t$, $t \in (0, 2/3]$, where $P_{\mathrm{PR}}$ is the Popescu–Rohrlich box [5] and $D_0$ is the deterministic $(+1,+1,+1,+1)$ strategy), the explicit 3-latent Class I model with $q = t/2$ and $(A_0, A_1, B_0, B_1)$ given by $(-1, 1, -1, -1)$ with weights $(q,q,0,q)$, $(m, -1, -1, 1)$ with weights $(0,0,q,q)$, and $(1,1,1,1)$ with weights $(1-q, 1-q, 1-q, 1-2q)$ reproduces $P_t$ identically and achieves $\Sigma_{\mathrm{bulk}}^{\mathrm{tot}} = t + \frac{1}{2}t^2 = \frac{S-2}{2}\big(1 + \frac{S-2}{4}\big)$, so $\Sigma_{\mathrm{bulk}}^{\mathrm{tot}}/(S-2) \to \frac{1}{2}$ as $S \downarrow 2$. $\square$

---

### Theorem 2 (General Class I, Unbiased Marginals)
*For every Class I model (1) with unbiased marginals ($m_A(a) = m_B(b) = 0$) and CHSH value $S \in [2, 4]$,*
$$\Sigma_{\mathrm{bulk}}^{\mathrm{tot}} \;\ge\; \frac{2}{3}(S - 2), \qquad \Sigma_{\mathrm{bulk}}^{\max} \;\ge\; \frac{S - 2}{6}. \tag{11}$$
*Both inequalities are simultaneously exact and sharp for every $S \in [2,4]$.*

**Proof.** Define at fixed $\lambda$ the weighted local score $s(\mu, A, B) = \mu_{00} A_0 B_0 + \mu_{01} A_0 B_1 + \mu_{10} A_1 B_0 - \mu_{11} A_1 B_1$ and $D(\mu, A, B) = |\mu_{00}-\mu_{01}||A_0| + |\mu_{10}-\mu_{11}||A_1| + |\mu_{00}-\mu_{10}||B_0| + |\mu_{01}-\mu_{11}||B_1|$. We show that for all $\mu \in \mathbb{R}_{\ge 0}^4$ and $(A, B) \in [-1,1]^4$,
$$s(\mu, A, B) \;\le\; \frac{1}{2}(\mu_{00}+\mu_{01}+\mu_{10}+\mu_{11}) + \frac{3}{4} D(\mu, A, B). \tag{12}$$
Because the LHS is multi-affine in $(A_0, A_1, B_0, B_1)$ while the RHS is convex and piecewise-linear with kinks solely at $0$, the minimum of $\mathrm{RHS} - \mathrm{LHS}$ over $[-1,1]^4$ is attained on $\{-1, 0, +1\}^4$:
- *All 4 responses nonzero* ($|A_a|=|B_b|=1$): the four signs of $(A_0 B_0, A_0 B_1, A_1 B_0, -A_1 B_1)$ multiply to $-1$, so at least one term is negative. By symmetry, the worst case is $s = \mu_{00}+\mu_{01}+\mu_{10}-\mu_{11}$, giving $s - \frac{1}{2}\sum\mu = \frac{1}{2}(\mu_{00}+\mu_{01}+\mu_{10}-3\mu_{11})$. Summing $\mu_{01}-\mu_{11} \le |\mu_{01}-\mu_{11}|$, $\mu_{10}-\mu_{11} \le |\mu_{10}-\mu_{11}|$, and $\mu_{00}-\mu_{11} \le \frac{1}{2}(|\mu_{00}-\mu_{01}|+|\mu_{01}-\mu_{11}|+|\mu_{00}-\mu_{10}|+|\mu_{10}-\mu_{11}|)$ gives $\mu_{00}+\mu_{01}+\mu_{10}-3\mu_{11} \le \frac{3}{2} D$, hence Eq. (12).
- *Three responses nonzero* (say $B_1 = 0$): $s - \frac{1}{2}\sum\mu \le \frac{1}{2}(\mu_{00}+\mu_{10}-\mu_{01}-\mu_{11}) \le \frac{1}{2}(|\mu_{00}-\mu_{01}|+|\mu_{10}-\mu_{11}|) \le \frac{1}{2} D \le \frac{3}{4} D$.
- *Two adjacent responses nonzero* (say $A_0, B_0 \neq 0$): $s - \frac{1}{2}\sum\mu \le \frac{1}{2}(\mu_{00}-\mu_{01}-\mu_{10}-\mu_{11}) \le \frac{1}{4}(|\mu_{00}-\mu_{01}|+|\mu_{00}-\mu_{10}|) \le \frac{1}{4} D \le \frac{3}{4} D$.
- *Remaining cases:* $s = 0 \le \frac{1}{2}\sum\mu$.

Integrating Eq. (12) over $\Lambda$ (using $\int\mu_{ab}\,d\nu = 1$ and $\int D\,d\nu = 2\Sigma_{\mathrm{bulk}}^{\mathrm{tot}}$) yields $S \le 2 + \frac{3}{2}\Sigma_{\mathrm{bulk}}^{\mathrm{tot}}$, proving Eq. (11).

*Exact sharpness in Class I:* On the 8 deterministic strategies $\Lambda_{\mathrm{opt}}$ achieving $S = +2$, setting $\mu_{ab}(\lambda) = \frac{4+S}{48}$ on the 3 agreeing settings and $\frac{4-S}{16}$ on the single disagreeing setting reproduces the isotropic table $P_{\mathrm{iso}}(S)$ with $\Sigma_A(0)=\Sigma_A(1)=\Sigma_B(0)=\Sigma_B(1) = \frac{S-2}{6}$. $\square$

---

### Theorem 3 (Factorized Two-Boundary Gibbs Class II, Unbiased Marginals — Strictly Stronger Exact Bound)
*For every factorized two-boundary Gibbs model (2) (Class II) with unbiased marginals ($m_A = m_B = 0$) and CHSH value $S \in [2, 4]$,*
$$\Sigma_{\mathrm{bulk}}^{\mathrm{tot}} \;\ge\; S - 2, \qquad \Sigma_{\mathrm{bulk}}^{\max} \;\ge\; \frac{S - 2}{4}. \tag{13}$$
*Both inequalities are simultaneously exact and sharp for every $S \in [2,4]$.*

**Proof.** Every Class II model obeys the common cross-product identity (3): $Z_{00}Z_{11}\mu_{00}\mu_{11} = Z_{01}Z_{10}\mu_{01}\mu_{10}$ $\nu$-a.e. If $Z_{00}Z_{11} > Z_{01}Z_{10}$, relabeling Bob's settings $b' = 1 - b$ (so $b = 1 - b'$) and flipping Alice's outcome at $a = 1$ ($x' = (-1)^a x$, $y' = y$) yields $E'_{a,b'} = (-1)^a E_{a,1-b'}$ and $Z'_{a,b'} = Z_{a,1-b'}$, preserving the Class II factorization, unbiased marginals, $S = E_{00}+E_{01}+E_{10}-E_{11}$, and $\Sigma_{\mathrm{bulk}}^{\mathrm{tot}}$ while reversing the partition-function product inequality ($Z'_{00}Z'_{11} = Z_{01}Z_{10} < Z_{00}Z_{11} = Z'_{01}Z'_{10}$). Thus we may assume without loss of generality that $Z_{00}Z_{11} \le Z_{01}Z_{10}$, so
$$w_{00} w_{11} \;\ge\; w_{01} w_{10} \qquad \text{for } w_{ab} = \mu_{ab}(\lambda)\text{ at }\nu\text{-a.e. }\lambda. \tag{14}$$

Writing $(u, v, x, y) := (w_{00}, w_{11}, w_{01}, w_{10}) \in \mathbb{R}_{\ge 0}^4$ with $uv \ge xy$, we prove the pointwise inequality
$$s(w, A, B) \;\le\; u + v + \frac{1}{2} D(w, A, B) \qquad \forall\,(A,B) \in [-1,1]^4. \tag{15}$$
By multi-affinity vs. piecewise-linear convexity, it suffices to check all corners in $\{-1, 0, +1\}^4$:
1. *All 4 responses nonzero* ($|A_a|=|B_b|=1$): Let $m = \min(u,v,x,y)$ and $M = \max(u,v,x,y)$. Because at least one CHSH term is negative, $s \le (u+v+x+y) - 2m$. Along the 4-cycle, $D = |u-x|+|x-v|+|v-y|+|y-u| \ge 2(M-m)$, so $\frac{1}{2}D \ge M - m$. Hence Eq. (15) follows if $x + y \le M + m$:
   - If $m \in \{x, y\}$, this is immediate since the other off-diagonal entry is $\le M$.
   - If $m \in \{u, v\}$, then $x, y \in [m, M]$ and $xy \le uv \le mM$. If $m = 0$, $xy = 0$ implies $\min(x,y) = 0$ and $x + y \le M = M + m$. If $m > 0$, $(x-m)(y-m) \ge 0$ gives $m(x+y) \le xy + m^2 \le mM + m^2 = m(M+m)$, so $x + y \le M + m$.
2. *Exactly 3 responses nonzero* (1 inactive response leaves 2 adjacent active edges; by symmetry between the 4 edges, check $A_1 = 0$, leaving $s \le u + x$ and $D = |u-x|+|u-y|+|x-v|$): We need $x - v \le \frac{1}{2}(|u-x|+|u-y|+|x-v|)$. This is trivial if $x \le v$; if $x > v$, it reduces to $|u-x|+|u-y| \ge x - v$:
   - If $y \le v$, the triangle inequality gives $|u-x|+|u-y| \ge |x-y| = x - y \ge x - v$.
   - If $y > v$, then $x > v \ge 0$ and $y > v \ge 0$ with $uv \ge xy$ force $v > 0$ and $u \ge \frac{xy}{v} > \max(x, y)$. Thus $|u-x|+|u-y| = 2u - x - y \ge \frac{2xy}{v} - x - y = \frac{x(y-v)+y(x-v)}{v} > x - v$.
   All other single-inactive choices reduce identically by swapping $(u\leftrightarrow v)$ or $(x\leftrightarrow y)$.
3. *Two adjacent responses nonzero* (1 active edge): if diagonal ($u$ or $v$), $s \le u + v$ trivially; if off-diagonal ($x$ or $y$, say $s \le x$ with $D = |u-x|+|x-v|$), then $u+v+\frac{1}{2}(|u-x|+|x-v|) \ge x$ holds trivially when $x \le \max(u,v)$, and equals $x + \frac{u+v}{2} \ge x$ when $x > \max(u,v)$.
4. *Remaining cases:* $s = 0 \le u + v$.

Integrating Eq. (15) over $\Lambda$ gives $S \le \int(w_{00}+w_{11})\,d\nu + \frac{1}{2}\int D\,d\nu = 2 + \Sigma_{\mathrm{bulk}}^{\mathrm{tot}}$, proving Eq. (13).

*Exact simultaneous sharpness for every $S \in [2,4]$:* Set $\delta = \frac{S-2}{4} \in [0, \frac{1}{2}]$. Take 8 latent states $\lambda \in \{1,\dots,8\}$ with uniform prior $p_0(\lambda) = \frac{1}{8}$:
- States 1–2 ($A$-biased, $+$-type): $F_A = (1+2\delta, 1-2\delta)$, $F_B = (1,1)$, deterministic strategies $(A, B) = \pm((+1,+1),(+1,+1))$ (losing $(1,1)$ in their low row).
- States 3–4 ($A$-biased, $-$-type): $F_A = (1-2\delta, 1+2\delta)$, $F_B = (1,1)$, deterministic strategies $\pm((+1,-1),(-1,+1))$ (losing $(0,0)$ in their low row).
- States 5–8: the Alice$\leftrightarrow$Bob swapped copies of States 1–4 ($F_A = (1,1)$, $F_B = (1\pm 2\delta, 1\mp 2\delta)$).

Direct evaluation gives $Z_{ab} \equiv 1$, the rank-1 cross-product identity $Z_{00}Z_{11}\mu_{00}\mu_{11} = Z_{01}Z_{10}\mu_{01}\mu_{10}$ on every state (valid identically including at the PR endpoint $S = 4$, $\delta = \frac{1}{2}$, where the low rows vanish without any $0/0$ division), exact unbiased marginals $m_A = m_B = 0$, $S = 2 + 4\delta$, and $\Sigma_A(0)=\Sigma_A(1)=\Sigma_B(0)=\Sigma_B(1) = \delta = \frac{S-2}{4}$, hence $\Sigma_{\mathrm{bulk}}^{\mathrm{tot}} = S - 2$. (Applying the disjoint 16-copy CHSH symmetry twirl preserves $Z_{ab}\equiv 1$, the rank-1 cross-product identity, and exact saturation while reproducing the isotropic table $P_{\mathrm{iso}}(S)$.) Note that the Theorem 2 LP witness fails Eq. (3) for all $S \in (2,4)$ because diagonal vs. off-diagonal depressions demand opposite cross-ratios $\frac{4+S}{3(4-S)} \neq \frac{3(4-S)}{4+S}$ (and at the PR endpoint $S = 4$, 3-of-4 support violates Eq. (3) directly via $0 \neq \text{nonzero}$). $\square$

### Corollary (Zero-Sensitivity No-Go)
*In any Class I or Class II positive-measure model, demanding first-order robustness of no-signaling against bounded bulk perturbations ($\Sigma_{\mathrm{bulk}}^{\mathrm{tot}} = 0$) enforces $|S| \le 2$.*

---

## 4. Illustrative Classical Two-Boundary Gibbs Toy Models

We evaluate our theorems on two explicitly solvable classical positive-measure two-boundary Gibbs toy models (Class II statistical ensembles—illustrative toy actions rather than sourced 4D Einstein gravitational dynamics) that sit on an exact $\mathbb{Z}_2$-symmetric no-signaling locus yet violate Bell–CHSH ($S > 2$) and even overshoot Tsirelson's bound $2\sqrt{2}$ [6]:

### Example A: 1-Mode Scalar Elliptic / Gaussian Wormhole Toy Action
Consider a classical scalar field $(\phi_A, \phi_B) \in \mathbb{R}^2$ with $m_0^2 > 0$ coupled across a throat of conductance $g_{\mathrm{wh}} > 0$ with local boundary sources:
$$S_{\mathrm{bulk}}(\phi_A, \phi_B; a,b,x,y) = \frac{m_0^2}{2}(\phi_A^2+\phi_B^2) + \frac{g_{\mathrm{wh}}}{2}(\phi_A-\phi_B)^2 - x\,j_A(a)\phi_A - y\,j_B(b)\phi_B.$$
Integrating out $(\phi_A, \phi_B)$ yields exact $E_{ab} = \tanh(G_{AB} j_A(a) j_B(b))$ with $G_{AB} = \frac{g_{\mathrm{wh}}}{m_0^2(m_0^2+2g_{\mathrm{wh}})}$, and exact no-signaling ($P_A = P_B = \frac{1}{2}$) by $\mathbb{Z}_2$ parity $(\phi_A,\phi_B,x,y) \mapsto (-\phi_A,-\phi_B,-x,-y)$. Because $\prod_{a,b} E_{ab} \ge 0$, $S < 3$ strictly, yet $\sup S = 3 > 2\sqrt{2}$ (e.g., setting $u_a = \sqrt{G_{AB}} j_A(a) = (25, 0.12) = v_b$ gives $S = 2.975711$). For the baseline law, the model admits a 1D Hubbard–Stratonovich auxiliary representation $\phi \sim \mathcal{N}(0,1)$, $f_A = e^{x u_a \phi}$, $f_B = e^{y v_b \phi}$ (note: this 1D auxiliary equivalence holds for the baseline law, whereas an arbitrary perturbation of the original two-mouth action need not correspond to a setting-independent auxiliary perturbation $\eta(\phi)$). At the Tsirelson tuning $u_0 = v_0 = 8.0, u_1 = v_1 = 0.214266$ ($S = 2\sqrt{2}$):
- $\Sigma_{\mathrm{bulk}}^{\mathrm{tot}} = 3.110309 > 2\sqrt{2} - 2 = 0.828427$ (computed by split adaptive quadrature on $[0, 26]$ around the exact density-crossing root with total aggregated error estimate $2.18\times 10^{-13}$ across all four edges plus an omitted Gaussian tail $\ll 10^{-21}$, strictly above Theorem 3's Gibbs bound).
- Under a **bounded $L^\infty$** bulk perturbation $\delta S_0(\phi) = -\epsilon \tanh(\phi)$ ($\|\eta\|_\infty = 1$), the exact first-order signaling slope at $a=1$ is $0.401933$, producing $\Delta_{\mathrm{NS}} = 0.004019$ at $\epsilon = 10^{-2}$.

### Example B: $O(3)$ Classical Vector / Frame-Transport Wormhole Toy Handle
Consider two classical unit vectors $\vec{n}_A, \vec{n}_B \in S^2$ coupled across a throat of stiffness $K > 0$ with local Stern–Gerlach boundary couplings along measurement axes $\vec{a}, \vec{b} \in S^2$:
$$S_{\mathrm{bulk}}(\vec{n}_A, \vec{n}_B; \vec{a},\vec{b},x,y) = -K\,\vec{n}_A\cdot\vec{n}_B - h x(\vec{a}\cdot\vec{n}_A) - h y(\vec{b}\cdot\vec{n}_B). \tag{16}$$
By $\mathbb{Z}_2$ parity, $P_A = P_B = \frac{1}{2}$ identically for all $K, h > 0$.
- **Fixed finite $K$, $h \to \infty$ asymptote:** By Laplace's method, $\vec{n}_A \to x\vec{a}$ and $\vec{n}_B \to y\vec{b}$, so $E(\theta) \to \tanh(K\cos\theta)$ and $S \to 4\tanh(K/\sqrt{2}) < 4$ (e.g., at $K = 2$, $S(h=5) = 2.7216 \to 3.5535$; at $K = 10$, $S(h=5) = 3.8125 \to 3.999994$). Reaching the PR-box limit $S \to 4$ requires taking $K \to \infty$ along with $h \to \infty$.
- **Locked-throat limit ($K \to \infty$, $\vec{n}_A = \vec{n}_B = \vec{n}$):** Exact integration gives
  $$E(\theta) = \frac{W_+(\theta) - W_-(\theta)}{W_+(\theta) + W_-(\theta)}, \qquad W_\pm(\theta) = \frac{\sinh\!\big(h\sqrt{2 \pm 2\cos\theta}\big)}{h\sqrt{2 \pm 2\cos\theta}}. \tag{17}$$
  For the standard CHSH axes ($\cos\theta = \pm 1/\sqrt{2}$), $S(h)$ crosses $S = 2$ at $h = 1.766626$, crosses $S = 2\sqrt{2}$ at $h = 2.419941$, and approaches $S \to 4$ ($S(10) = 3.999615$).
- **Bulk-perturbation instability at $h = 2.419941$ ($S = 2\sqrt{2}$):** Numerical quadrature ($n=96$ spherical grid; $n=48\to 96$ grid-refinement differences are $1.59\times 10^{-4}$ for $\Sigma_{\mathrm{bulk}}^{\mathrm{tot}}$ and $2.25\times 10^{-4}$ for $\Sigma_{\mathrm{bulk}}^{\max}$ due to the nonsmooth $|\mu_{a0}-\mu_{a1}|$ integrand) yields $\Sigma_{\mathrm{bulk}}^{\mathrm{tot}} = 1.4584 > 0.8284$ and $\Sigma_{\mathrm{bulk}}^{\max} = 0.3647 > 0.2071$. Under the smooth bounded $L^\infty$ bulk field $\delta S_0(\vec{n}) = -\epsilon\,n_x$ ($\|n_x\|_\infty = 1$), the first-order signaling slope is $0.184597$ (discrete-grid derivative agrees with complex-step differentiation to $< 10^{-14}$, and $n=48\to 96$ spherical quadrature refinement agrees to $3.77\times 10^{-15}$).

### Outcome-Dependent Exponential Reweighting vs. Quantum Non-Selective POVMs
In any unbiased two-boundary Gibbs ensemble, adding an exponential outcome weight $\delta S_B = -\epsilon_B y$ at Bob's wing is mathematically equivalent to conditioning on success of a local outcome-dependent filter ($e^{\epsilon_B y} \propto p(\mathrm{pass}\mid y)$). Differentiating $P_A(+1\mid a,b;\epsilon_B)$ yields the exact slope
$$\left.\frac{\partial}{\partial\epsilon_B}\Big(P_A(+1\mid a,b_0;\epsilon_B) - P_A(+1\mid a,b_1;\epsilon_B)\Big)\right|_{\epsilon_B=0} = \frac{1}{2}\big(E_{a,0} - E_{a,1}\big), \tag{18}$$
which equals $1/\sqrt{2} \approx 0.707107$ at $a=1$ for the locked $O(3)$ wormhole at $S = 2\sqrt{2}$. Note carefully the operational distinction: in quantum mechanics, *selective* post-selection on Bob's outcomes can also shift Alice's conditioned distribution, whereas **causal, non-selective** quantum operations preserve no-signaling to all orders: arbitrary setting-independent global bulk CPTP Kraus channels $\rho \mapsto \sum_k K_k \rho K_k^\dagger$ can bias Alice's marginal away from $\frac{1}{2}$ (by up to $0.0906$ across 50 random non-unital bulk channels in Suite 5) while keeping it strictly independent of $b$ ($\Delta_{\mathrm{NS}} \le 1.11\times 10^{-16}$), and arbitrary local biased complete Bob POVMs ($\sum_y E_y = I$) preserve Alice's original marginal identically (shift $\le 5.55\times 10^{-17}$).

---

## 5. Relation to Prior Literature and Scope

Our results directly quantify and separate three lines of prior work:
1. **Qualitative causal fine-tuning:** Wood and Spekkens [7] and Cavalcanti [8] proved that faithful classical causal models cannot reproduce Bell violations without fine-tuning. Our Theorems 1–3 quantify this fine-tuning directly in terms of the exact first-order $L^\infty$ bulk-perturbation signaling rate $\Sigma_{\mathrm{bulk}}^{\mathrm{tot}}$, without restricting to finite DAGs or deterministic responses.
2. **Nonequilibrium signaling bounds:** Valentini [9, 10] established that perturbing the hidden-variable distribution away from quantum equilibrium generally enables signaling, with quantitative bounds expressed via deterministic transition fractions [10]; our bounds apply directly to stochastic response kernels and separate general measurement-dependent models ($\frac{1}{2}, \frac{2}{3}$) from factorized two-boundary Gibbs models ($1$).
3. **Measurement-dependence resource theory:** Hall [11] and Hall and Branciard [3] studied the total variation distance $M_{\mathrm{TV}} := \max_{(a,b),(a',b')}\frac{1}{2}\int_\Lambda |\mu_{ab}(\lambda) - \mu_{a'b'}(\lambda)|\,d\nu(\lambda)$ and mutual information, showing $\min M_{\mathrm{TV}} = (S-2)/6$ over unrestricted Class I models reproducing $S$ (for unbiased marginals) and $I_{\min}(2\sqrt{2}) \approx 0.04627\text{ bits}$ for uniform independent setting choices under unrestricted measurement dependence (noting also the Bayesian setting-factorization structure in Ref. [3, Sec. III.2]). Our Theorem 2 recovers the exact same $(S-2)/6$ peak scale as a *response-weighted* first-order signaling sensitivity, while Theorem 3 proves that imposing the two-boundary Gibbs cross-product identity elevates the exact peak sensitivity by $50\%$ to $(S-2)/4$.

**Scope caveat:** Symmetry-restricted perturbations (e.g., perturbations strictly preserving global $\mathbb{Z}_2$ parity [12]) can maintain $\Delta_{\mathrm{NS}} = 0$ at $S > 2$. Our bounds quantify the unavoidable linear signaling rate under **unrestricted bounded $L^\infty$ bulk perturbations** that break such symmetries.

---

## 6. Reproducibility

All finite-dimensional algebraic identities, 81-corner pointwise checks, explicit saturating witnesses, 81-strategy linear programs, illustrative scalar and $O(3)$ toy models (including split adaptive quadrature and grid-refinement checks), and quantum CPTP/POVM contrasts are verified by:
```bash
python3 -B -W error verify_bulk_perturbation_signaling.py
```
Tested under Python 3.12.3, NumPy 2.4.6, and SciPy 1.17.1 (exit code `0`, zero warnings, maximum exact algebraic/LP/discrete-derivative residual `3.553e-15`; scalar adaptive quadrature total error estimate across all four edges `2.18e-13` on $[0, 26]$ with omitted Gaussian tail $\ll 10^{-21}$; $O(3)$ $S^2$ quadrature refinement $n=48 \to 96$ differs by `1.59e-4` for $\Sigma_{\mathrm{bulk}}^{\mathrm{tot}}$, `2.25e-4` for $\Sigma_{\mathrm{bulk}}^{\max}$, and `3.77e-15` for the smooth $n_x$ bulk slope).

---

## References

[1] J. S. Bell, *On the Einstein Podolsky Rosen paradox*, Physics Physique Fizika **1**, 195–200 (1964).  
[2] J. F. Clauser, M. A. Horne, A. Shimony, and R. A. Holt, *Proposed experiment to test local hidden-variable theories*, Phys. Rev. Lett. **23**, 880–884 (1969).  
[3] M. J. W. Hall and C. Branciard, *Measurement-dependence cost for Bell nonlocality: Causal versus retrocausal models*, Phys. Rev. A **102**, 052228 (2020), arXiv:2007.11903.  
[4] A. Fine, *Hidden variables, joint probability, and the Bell inequalities*, Phys. Rev. Lett. **48**, 291–295 (1982).  
[5] S. Popescu and D. Rohrlich, *Quantum nonlocality as an axiom*, Found. Phys. **24**, 379–385 (1994).  
[6] B. S. Cirel'son, *Quantum generalizations of Bell's inequality*, Lett. Math. Phys. **4**, 93–100 (1980).  
[7] C. J. Wood and R. W. Spekkens, *The lesson of causal discovery algorithms for quantum correlations: Causal explanations of Bell-inequality violations require fine-tuning*, New J. Phys. **17**, 033002 (2015), arXiv:1208.4119.  
[8] E. G. Cavalcanti, *Classical causal models for Bell and Kochen–Specker inequality violations require fine-tuning*, Phys. Rev. X **8**, 021018 (2018), arXiv:1705.05961.  
[9] A. Valentini, *Signal-locality in hidden-variables theories*, Phys. Lett. A **297**, 273–278 (2002), arXiv:quant-ph/0106098.  
[10] A. Valentini, *Signal-locality and subquantum information in deterministic hidden-variables theories*, in *Non-Locality and Modality*, edited by T. Placek and J. Butterfield (Kluwer Academic, Dordrecht, 2002), pp. 81–103, arXiv:quant-ph/0112151.  
[11] M. J. W. Hall, *Local deterministic model of singlet state correlations based on relaxing measurement independence*, Phys. Rev. Lett. **105**, 250404 (2010), arXiv:1007.5518; Erratum: Phys. Rev. Lett. **116**, 219902 (2016).  
[12] D. Almada, K. Ch'ng, S. Kintner, B. Morrison, and K. B. Wharton, *Are retrocausal accounts of entanglement unnaturally fine-tuned?*, Int. J. Quantum Found. **2**, 1–16 (2016), arXiv:1510.03706.
