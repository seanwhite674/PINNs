# Numerical Solution of Differential Equations Using Physics-Informed Neural Networks

**Seán White** — M.Sc. Scientific Computing Case Study (Lecturer: Dr Kathryn Gillow), Mathematical Institute, University of Oxford · PhD in Machine Learning, Imperial College London

A systematic empirical study diagnosing **three fundamental failure modes** of Physics-Informed Neural Networks (PINNs) — **optimisation gradient imbalance**, **spectral bias**, and **non-convex transport loss landscapes** — across canonical ODE and PDE benchmarks, paired with targeted algorithmic remedies implemented in PyTorch.

---

## Summary of Failure Modes & Remedies

| Benchmark | Equation | Failure Mode | Remedy | Headline Improvement |
|---|---|---|---|---|
| **Dirichlet ODE** | $y^{\prime\prime}(x) = -2$, $y(0)=y(1)=1$ | Boundary-gradient stiffness under large fixed $\gamma$ | Adaptive gradient-statistic annealing & hard constraints | Eliminates oscillatory BC spikes; smooth convergence |
| **1-D Heat PDE** | $u_t = \frac{1}{(n\pi)^2} u_{xx}$, $n = 8$ | Spectral bias (low NTK eigenvalues for high spatial modes) | Spatio-temporal Fourier Feature embeddings | **60× lower** rel. $L^2$ error (`0.860 → 0.0142`) |
| **1-D Convection PDE** | $u_t + \beta u_x = 0$, $\beta = 30$ | Irregular, sharply curved non-convex loss landscape | Curriculum learning ramping $\beta$ | **4× lower** rel. $L^2$ error (`1.37 → 0.338`) |

---

## Headline Benchmark Results

All multi-seed results are reported as mean $\pm$ standard deviation over 5 random seeds (exact figures from [`Paper/main.tex`](Paper/main.tex)).

### 1. Heat Equation — Frequency & Constraint Comparison

| $n$ | Constraint | Residual Error | Relative $L^2$ Error ↓ | Training Time (s) |
|---:|---|---:|---:|---:|
| 1 | Soft | $1.33 \times 10^{-3} \pm 6.55 \times 10^{-4}$ | $6.29 \times 10^{-3} \pm 2.31 \times 10^{-3}$ | $49.7 \pm 1.5$ |
| 1 | Corrective Hard | $2.12 \times 10^{-5} \pm 1.06 \times 10^{-5}$ | $1.83 \times 10^{-3} \pm 2.43 \times 10^{-3}$ | $121.0 \pm 0.9$ |
| 1 | Multiplicative Hard | $\mathbf{5.77 \times 10^{-6} \pm 2.12 \times 10^{-6}}$ | $\mathbf{4.40 \times 10^{-4} \pm 6.61 \times 10^{-5}}$ | $53.7 \pm 0.8$ |
| 4 | Soft | $6.40 \times 10^{-2} \pm 1.79 \times 10^{-2}$ | $9.05 \times 10^{-2} \pm 1.70 \times 10^{-2}$ | $48.7 \pm 1.1$ |
| 4 | Corrective Hard | $\mathbf{4.53 \times 10^{-2} \pm 1.67 \times 10^{-3}}$ | $\mathbf{8.58 \times 10^{-2} \pm 3.69 \times 10^{-2}}$ | $122.1 \pm 0.9$ |
| 4 | Multiplicative Hard | $6.58 \times 10^{0} \pm 1.56 \times 10^{0}$ | $1.88 \times 10^{0} \pm 3.25 \times 10^{-1}$ | $52.2 \pm 0.3$ |
| 8 | Soft | $\mathbf{2.86 \times 10^{-1} \pm 1.82 \times 10^{-1}}$ | $\mathbf{8.60 \times 10^{-1} \pm 1.91 \times 10^{-1}}$ | $49.0 \pm 1.2$ |
| 8 | Corrective Hard | $2.84 \times 10^{2} \pm 1.31 \times 10^{2}$ | $7.71 \times 10^{0} \pm 8.71 \times 10^{-1}$ | $122.6 \pm 2.1$ |
| 8 | Multiplicative Hard | $4.82 \times 10^{2} \pm 8.80 \times 10^{1}$ | $7.96 \times 10^{0} \pm 1.36 \times 10^{0}$ | $52.6 \pm 1.2$ |

### 2. Oscillatory Heat Equation ($n = 8$, 5 Seeds)

| Model | Final PDE Loss ↓ | Relative $L^2$ Error ↓ |
|---|---:|---:|
| Plain PINN | $2.86 \times 10^{-1} \pm 1.82 \times 10^{-1}$ | $8.60 \times 10^{-1} \pm 1.91 \times 10^{-1}$ |
| **Spatio-Temporal Fourier Feature PINN** | $\mathbf{6.29 \times 10^{-5} \pm 3.23 \times 10^{-5}}$ | $\mathbf{1.42 \times 10^{-2} \pm 7.19 \times 10^{-3}}$ |

### 3. Convection-Dominated Transport ($\beta = 30$)

| Method | Residual Loss | Relative $L^2$ Error ↓ |
|---|---:|---:|
| Plain PINN (representative run) | $2.15 \times 10^{-3}$ | $1.37 \times 10^{0}$ |
| **Curriculum PINN (5 seeds)** | $1.55 \times 10^{-2} \pm 2.20 \times 10^{-2}$ | $\mathbf{3.38 \times 10^{-1} \pm 1.50 \times 10^{-1}}$ |

> Notably, curriculum training achieves substantially higher global solution accuracy despite a slightly larger mean PDE residual — highlighting that low residual loss alone does not guarantee accurate wave propagation in advection-dominated regimes.

---

## Methodology

### Soft vs. Hard Constraint Formulations

Given a differential equation $\mathcal{N}[u(\mathbf{x})] = f(\mathbf{x})$ on $\Omega$ with boundary/initial constraints $\mathcal{C}[u(\mathbf{x})] = g(\mathbf{x})$ on $\Gamma$:

- **Soft-constraint PINN:** $\hat{u}_\theta(\mathbf{x}) = N(\mathbf{x}; \theta)$, minimising $\mathcal{L}_{\mathrm{soft}} = \mathcal{L}_r + \sum_i \gamma_i \mathcal{L}_i$.
- **Hard-constraint PINN:** $\bar{u}_\theta(\mathbf{x}) = T(\mathbf{x}, N(\mathbf{x}; \theta))$, satisfying $\Gamma$ exactly by construction (either corrective or multiplicative ansatz) so that $\mathcal{L}_{\mathrm{hard}} = \mathcal{L}_r$.

### Adaptive Penalty Annealing

To eliminate stiff gradient imbalance when $\gamma$ is fixed too large, the penalty weight is updated dynamically from gradient statistics via an exponential moving average ($\beta = 0.9$, every 10 iterations):

$$
\hat{\gamma} = \frac{\max_\theta \lvert \nabla_\theta \mathcal{L}_r(\theta_n) \rvert}{\mathrm{mean}_\theta \lvert \nabla_\theta \mathcal{L}_{\mathrm{BC}}(\theta_n) \rvert}, \qquad \gamma \leftarrow \beta \gamma + (1 - \beta)\hat{\gamma}.
$$

### Spatio-Temporal Fourier Feature Embeddings

To overcome spectral bias on multi-scale solutions such as $u(x,t) = e^{-t}\sin(8\pi x)$, spatial and temporal coordinates are embedded with separate Gaussian Fourier maps ($\sigma_x = 4, \sigma_t = 1$, 100 features each):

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

The shared-layer representations are fused via elementwise multiplication before a linear output layer, introducing **no extra trainable parameters** relative to the baseline MLP.

### Curriculum Learning for Convection-Dominated Transport ($\beta = 30$)

The transport velocity $\beta$ is ramped linearly across training stages from $\beta = 1$ (smooth, well-conditioned basin) up to $\beta = 30$ (25,000 total epochs, 2,500 epochs per stage), steering parameters into a favourable basin before entering the non-convex transport-dominated regime.

---

## Visual Results

### PINN Architecture: Soft vs. Hard Constraints

![Soft- and hard-constraint PINN schematic](assets/pinn_architecture.png)

### Failure Mode 1: Gradient Imbalance on the Dirichlet ODE

![ODE residual and BC loss comparison across gamma values](assets/ode_gamma_stiffness.png)

> Increasing fixed $\gamma$ slows residual convergence and induces severe oscillations in $\mathcal{L}_{\mathrm{BC}}$. The hard-constraint formulation avoids this competition entirely.

![Zoomed loss and gradient norms for gamma=1000](assets/ode_gradient_imbalance.png)

> Even when $\mathcal{L}_{\mathrm{BC}} \ll \mathcal{L}_r$, the scaled boundary gradient $\lVert \gamma \nabla_\theta \mathcal{L}_{\mathrm{BC}} \rVert_2$ repeatedly dominates parameter updates.

![Adaptive annealing evolution of gamma, loss, and gradient norms](assets/ode_annealed_gamma.png)

> Adaptive EMA annealing keeps residual and boundary gradient norms balanced throughout training, yielding smooth convergence.

### Failure Mode 2: Spectral Bias on the Oscillatory Heat Equation ($n = 8$)

![Spatio-temporal Fourier Feature PINN architecture](assets/fourier_feature_architecture.png)

![Plain PINN vs Fourier Feature PINN on the n=8 heat equation](assets/heat_fourier_features.png)

> Cross-sections averaged over 5 seeds: the plain PINN collapses toward an overly smooth low-frequency mode, whereas the spatio-temporal Fourier Feature PINN tracks the exact oscillatory solution across all times (`0.860 → 0.0142` rel. $L^2$ error).

### Failure Mode 3: Non-Convex Landscapes on Convection-Dominated Transport

![Hessian-eigenvector loss landscapes for beta=1, 10, 30](assets/convection_loss_landscapes.png)

> Loss landscapes along the two dominant Hessian eigenvectors as $\beta$ increases from $1$ to $30$, transitioning from a smooth basin to a sharply curved, irregular surface.

![Plain PINN vs Curriculum PINN at beta=30](assets/convection_curriculum.png)

> Ramping $\beta$ linearly across training stages recovers coherent wave propagation at $\beta = 30$, cutting relative $L^2$ error from `1.37` to `0.338`.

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
├── Paper/                      # Full Oxford M.Sc. case study LaTeX source & figures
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

All notebooks in `notebooks/` have saved outputs stripped for cleanliness and import cleanly from `src/`. The full LaTeX report is in [`Paper/main.tex`](Paper/main.tex).
