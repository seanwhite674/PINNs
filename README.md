# Numerical Solution of Differential Equations Using Physics-Informed Neural Networks

> Repository for my Scientific Computing case study completed as part of my M.Sc. in Mathematical Modelling and Scientific Computing at the University of Oxford, in which I received a **Distinction**.

📄 **[Read the full report (PDF)](https://seanwhite674.github.io/docs/pinns-failure-modes-report.pdf)**

A systematic empirical study diagnosing **three fundamental failure modes** of Physics-Informed Neural Networks (PINNs) — **optimisation gradient imbalance**, **spectral bias**, and **non-convex transport loss landscapes** — across canonical ODE and PDE benchmarks, paired with targeted algorithmic remedies implemented in PyTorch.

---

## Summary of Failure Modes & Remedies

| Benchmark | Equation | Failure Mode | Remedy | Headline Improvement |
|---|---|---|---|---|
| **Dirichlet ODE** | $y^{\prime\prime}(x) = -2$, $y(0)=y(1)=1$ | Boundary-gradient stiffness under large fixed $\gamma$ | Adaptive gradient-statistic annealing & hard constraints | Eliminates oscillatory BC spikes; smooth convergence |
| **1-D Heat PDE** | $u_t = \frac{1}{(n\pi)^2} u_{xx}$, $n = 8$ | Spectral bias (low NTK eigenvalues for high spatial modes) | Spatio-temporal Fourier Feature embeddings | **60× lower** rel. $L^2$ error (`0.860 → 0.0142`) |
| **1-D Convection PDE** | $u_t + \beta u_x = 0$, $\beta = 30$ | Irregular, sharply curved non-convex loss landscape | Curriculum learning ramping $\beta$ | **4× lower** rel. $L^2$ error (`1.37 → 0.338`) |

---

## Visual Walkthrough

### PINN Architecture: Soft vs. Hard Constraints

Given $\mathcal{N}[u(\mathbf{x})] = f(\mathbf{x})$ on $\Omega$ with boundary/initial conditions $\mathcal{C}[u(\mathbf{x})] = g(\mathbf{x})$ on $\Gamma$:

- **Soft constraint:** $\hat{u}_\theta(\mathbf{x}) = N(\mathbf{x}; \theta)$, minimising $\mathcal{L}_{\mathrm{soft}} = \mathcal{L}_r + \sum_i \gamma_i \mathcal{L}_i$.
- **Hard constraint:** $\bar{u}_\theta(\mathbf{x}) = T(\mathbf{x}, N(\mathbf{x}; \theta))$, satisfying $\Gamma$ exactly by construction (corrective or multiplicative ansatz) so that $\mathcal{L}_{\mathrm{hard}} = \mathcal{L}_r$.

![Soft- and hard-constraint PINN schematic](assets/pinn_architecture.png)

### 1. Gradient Imbalance — Dirichlet ODE ($y^{\prime\prime}(x) = -2$)

![ODE residual and BC loss comparison across gamma values](assets/ode_gamma_stiffness.png)

> Increasing fixed $\gamma$ slows residual convergence and induces severe oscillations in $\mathcal{L}_{\mathrm{BC}}$. The hard-constraint formulation avoids this competition entirely.

![Zoomed loss and gradient norms for gamma=1000](assets/ode_gradient_imbalance.png)

> Even when $\mathcal{L}_{\mathrm{BC}} \ll \mathcal{L}_r$, the scaled boundary gradient $\lVert \gamma \nabla_\theta \mathcal{L}_{\mathrm{BC}} \rVert_2$ repeatedly dominates parameter updates.

To eliminate stiff gradient imbalance without hand-tuning $\gamma$, we update the penalty dynamically from gradient statistics via an exponential moving average ($\beta = 0.9$, every 10 iterations):

$$
\hat{\gamma} = \frac{\max_\theta \lvert \nabla_\theta \mathcal{L}_r(\theta_n) \rvert}{\mathrm{mean}_\theta \lvert \nabla_\theta \mathcal{L}_{\mathrm{BC}}(\theta_n) \rvert}, \qquad \gamma \leftarrow \beta \gamma + (1 - \beta)\hat{\gamma}.
$$

![Adaptive annealing evolution of gamma, loss, and gradient norms](assets/ode_annealed_gamma.png)

> Adaptive EMA annealing keeps residual and boundary gradient norms balanced throughout training, yielding smooth convergence.

### 2. Spectral Bias — Oscillatory Heat Equation ($n = 8$)

Standard PINNs degrade sharply with spatial frequency $n$ — soft-constraint relative $L^2$ error rises from $6.29 \times 10^{-3}$ at $n = 1$ to $8.60 \times 10^{-1}$ at $n = 8$ (and hard-constraint formulations degrade even further). To mitigate NTK spectral bias on $u(x,t) = e^{-t}\sin(8\pi x)$, spatial and temporal coordinates are embedded with separate Gaussian Fourier maps ($\sigma_x = 4, \sigma_t = 1$, 100 features each) and fused multiplicatively after shared MLP layers (introducing **no extra trainable parameters**):

$$
\gamma_x(x) = \begin{bmatrix}
\cos(2\pi \mathbf{B}_x x) \\
\sin(2\pi \mathbf{B}_x x)
\end{bmatrix},
\qquad
\gamma_t(t) = \begin{bmatrix}
\cos(2\pi \mathbf{B}_t t) \\
\sin(2\pi \mathbf{B}_t t)
\end{bmatrix},
\qquad
H(x,t) = H_x(x) \odot H_t(t).
$$

![Spatio-temporal Fourier Feature PINN architecture](assets/fourier_feature_architecture.png)

![Plain PINN vs Fourier Feature PINN on the n=8 heat equation](assets/heat_fourier_features.png)

> Cross-sections averaged over 5 seeds: the plain PINN collapses toward an overly smooth low-frequency mode, whereas the spatio-temporal Fourier Feature PINN tracks the exact oscillatory solution across all times — cutting relative $L^2$ error **60×** (`0.860 → 0.0142 ± 0.0072`) and PDE residual **4,500×** (`2.86e-1 → 6.29e-5`).

### 3. Non-Convex Transport Landscapes — 1-D Convection ($\beta = 30$)

![Hessian-eigenvector loss landscapes for beta=1, 10, 30](assets/convection_loss_landscapes.png)

> Loss landscapes along the two dominant Hessian eigenvectors as $\beta$ increases from $1$ to $30$, transitioning from a smooth basin to a sharply curved, irregular surface.

Ramping the transport velocity linearly from $\beta = 1$ to $\beta = 30$ (25,000 total epochs, 2,500 epochs per stage) steers optimisation into a favourable basin before entering the stiff advection-dominated regime:

![Plain PINN vs Curriculum PINN at beta=30](assets/convection_curriculum.png)

> Curriculum training recovers coherent wave propagation at $\beta = 30$, cutting relative $L^2$ error **4×** (`1.37 → 0.338 ± 0.150` over 5 seeds) despite a slightly higher mean PDE residual (`1.55e-2` vs. `2.15e-3`) — illustrating that low residual loss alone does not guarantee global accuracy in transport-dominated PDEs.

---

## Repository Structure

```text
.
├── src/
│   ├── __init__.py
│   ├── heat_pinn.py            # 1-D heat equation soft/hard PINNs & FourierMLP
│   └── burgers_pinn.py         # 1-D viscous Burgers' FDM baseline & PINNs
├── notebooks/
│   ├── 01_ode_soft_vs_hard_constraints.ipynb        # ODE gamma stiffness & gradient diagnostics
│   ├── 02_ode_adaptive_gamma_annealing.ipynb        # ODE adaptive penalty annealing
│   ├── 03_heat_pde_frequency_and_constraints.ipynb  # Heat PDE sweep over n and BC formulations
│   ├── 04_heat_pde_annealed_gamma.ipynb             # Heat PDE fixed vs annealed gamma
│   ├── 05_heat_pde_fourier_features.ipynb           # Spatio-temporal Fourier Feature PINN (n=8)
│   ├── 06_convection_loss_landscapes.ipynb          # Hessian-eigenvector 3-D loss landscapes
│   ├── 07_convection_curriculum_learning.ipynb      # Curriculum learning sweep up to beta=30
│   └── 08_burgers_fdm_vs_pinn.ipynb                 # Viscous Burgers' FDM vs PINN comparison
├── assets/                     # Curated figures rendered in this README
├── docs/                       # Compiled paper PDF
├── Paper/                      # Full Oxford M.Sc. case study LaTeX source & benchmark tables
├── pyproject.toml
└── requirements.txt
```

---

## Quickstart

```bash
pip install -r requirements.txt
# or install src/ in editable mode:
pip install -e .
```

All notebooks in `notebooks/` have saved outputs stripped for cleanliness and import cleanly from `src/`. Full benchmark tables and derivations are in [`Paper/main.tex`](Paper/main.tex).
