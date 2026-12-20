"""Soft-constraint, hard-constraint, and Fourier-feature PINNs for the 1-D heat equation."""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class MLP(nn.Module):
    """Fully-connected MLP taking ``(x, t)`` coordinates and returning ``u(x, t)``."""

    def __init__(self, input_dim=2, output_dim=1, width=50, depth=3, activation=nn.Tanh):
        super().__init__()
        layers = [nn.Linear(input_dim, width), activation()]
        for _ in range(depth - 1):
            layers.append(nn.Linear(width, width))
            layers.append(activation())
        layers.append(nn.Linear(width, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x, t):
        inp = torch.cat([x, t], axis=1)
        return self.net(inp)


def derivatives(x, y, order=1):
    """Compute first- or second-order partial derivatives of ``y`` w.r.t. ``x`` via autograd."""
    if order == 1:
        return torch.autograd.grad(y.sum(), x, create_graph=True)[0]
    elif order == 2:
        y_x = torch.autograd.grad(y.sum(), x, create_graph=True)[0]
        return torch.autograd.grad(y_x.sum(), x, create_graph=True)[0]
    raise ValueError(f"Unsupported derivative order: {order}")


def training_data(a, b, T, Nx, Nt):
    """Construct uniform collocation grids split into IC, left/right BC, and interior points."""
    x = torch.linspace(a, b, Nx)
    t = torch.linspace(0.0, T, Nt)

    T_grid, X_grid = torch.meshgrid(t, x, indexing="ij")
    X_flat = X_grid.reshape(-1, 1)
    T_flat = T_grid.reshape(-1, 1)

    is_initial_t = T_flat[:, 0] == 0.0
    is_later_t = ~is_initial_t
    X_ic = X_flat[is_initial_t].clone().requires_grad_(True)
    T_ic = T_flat[is_initial_t].clone().requires_grad_(True)

    is_left_bc = X_flat[:, 0] == a
    is_right_bc = X_flat[:, 0] == b
    is_boundary_x = is_left_bc | is_right_bc

    X_bc_left = X_flat[is_left_bc & is_later_t].clone().requires_grad_(True)
    T_bc_left = T_flat[is_left_bc & is_later_t].clone().requires_grad_(True)
    X_bc_right = X_flat[is_right_bc & is_later_t].clone().requires_grad_(True)
    T_bc_right = T_flat[is_right_bc & is_later_t].clone().requires_grad_(True)

    mask_interior = (~is_boundary_x) & is_later_t
    X_interior = X_flat[mask_interior].clone().requires_grad_(True)
    T_interior = T_flat[mask_interior].clone().requires_grad_(True)

    return X_ic, T_ic, X_bc_left, T_bc_left, X_bc_right, T_bc_right, X_interior, T_interior


def u_init(x, n):
    """Sinusoidal initial condition ``sin(n * pi * x)``."""
    return torch.sin(np.pi * n * x)


def train(
    model,
    epochs=2000,
    lr=1e-3,
    gamma=10,
    seed=0,
    alpha=0.5,
    a=0,
    b=1,
    T_end=1,
    Nx=100,
    Nt=100,
    n=1,
    uL=0.0,
    uR=0.0,
    u0=u_init,
    verbose=True,
):
    """Train a soft-constraint PINN for ``u_t - alpha * u_xx = 0`` with Adam."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    loss_history, pde_loss, ic_loss, bc_loss = [], [], [], []

    (
        X_ic, T_ic,
        X_bc_left, T_bc_left,
        X_bc_right, T_bc_right,
        X_interior, T_interior,
    ) = training_data(a, b, T_end, Nx, Nt)

    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()

        u = model(X_interior, T_interior)
        u_xx = derivatives(X_interior, u, order=2)
        u_t = derivatives(T_interior, u, order=1)
        PDE_Loss = torch.mean((u_t - alpha * u_xx) ** 2)

        u_ic = model(X_ic, T_ic)
        IC_Loss = torch.mean((u_ic - u0(X_ic, n)) ** 2)

        ua = model(X_bc_left, T_bc_left)
        ub = model(X_bc_right, T_bc_right)
        BC_Loss = torch.mean((ua - uL) ** 2) + torch.mean((ub - uR) ** 2)

        loss = PDE_Loss + gamma * (IC_Loss + BC_Loss)
        loss.backward()
        optimizer.step()

        loss_history.append(loss.item())
        pde_loss.append(PDE_Loss.item())
        ic_loss.append(IC_Loss.item())
        bc_loss.append(BC_Loss.item())

        if verbose and epoch % 100 == 0:
            print(
                f"Epoch {epoch + 1}/{epochs} | "
                f"Total: {loss.item():.6e} | "
                f"PDE: {PDE_Loss.item():.6e} | "
                f"IC: {IC_Loss.item():.6e} | "
                f"BC: {BC_Loss.item():.6e}"
            )

    return model, loss_history, pde_loss, ic_loss, bc_loss


def ubar(model, X, T, a=0, b=1, uL=0, uR=0, n=1, u0=u_init):
    """Corrective hard-constraint trial solution enforcing IC and Dirichlet BCs exactly."""
    x_a = a * torch.ones_like(X)
    x_b = b * torch.ones_like(X)
    t_0 = torch.zeros_like(T)

    u_hat_L = model(x_a, T)
    u_hat_R = model(x_b, T)
    u_hat0 = model(X, t_0)
    u_hat0_a = model(x_a, t_0)
    u_hat0_b = model(x_b, t_0)

    u_init0 = u0(X, n)
    u_init_a = u0(x_a, n)
    u_init_b = u0(x_b, n)
    u_hat = model(X, T)

    return (
        u_hat
        + (u_init0 - u_hat0)
        + (b - X) / (b - a) * (uL - u_hat_L)
        + (X - a) / (b - a) * (uR - u_hat_R)
        - (b - X) / (b - a) * (u_init_a - u_hat0_a)
        - (X - a) / (b - a) * (u_init_b - u_hat0_b)
    )


def u_bar_train(
    model,
    epochs=2000,
    lr=1e-3,
    gamma=0,
    seed=0,
    alpha=0.5,
    a=0,
    b=1,
    T_end=1,
    uL=0,
    uR=0,
    u0=u_init,
    Nx=100,
    Nt=100,
    n=1,
    verbose=True,
):
    """Train a corrective hard-constraint PINN for the 1-D heat equation."""
    x = torch.linspace(a, b, Nx)
    t = torch.linspace(0.0, T_end, Nt)
    T_grid, X_grid = torch.meshgrid(t, x, indexing="ij")
    X = X_grid.reshape(-1, 1).requires_grad_(True)
    T = T_grid.reshape(-1, 1).requires_grad_(True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    loss_history = []

    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        u_bar_val = ubar(model, X, T, a=a, b=b, uL=uL, uR=uR, n=n, u0=u0)
        u_xx = derivatives(X, u_bar_val, order=2)
        u_t = derivatives(T, u_bar_val, order=1)
        PDE_Loss = torch.mean((u_t - alpha * u_xx) ** 2)
        PDE_Loss.backward()
        optimizer.step()
        loss_history.append(PDE_Loss.item())
        if verbose:
            print(f"Epoch {epoch + 1}/{epochs} - loss: {PDE_Loss.item():.6e}")

    return model, loss_history


def ubar_AB(model, X, T, a=0, b=1, T_end=1, uL=0, uR=0, n=1, u0=u_init):
    """Multiplicative hard-constraint trial solution ``A(x, t) + B(x, t) * N(x, t)``."""
    s = (X - a) / (b - a)
    tau = T / T_end
    x_a = a * torch.ones_like(X)
    x_b = b * torch.ones_like(X)

    A = (
        (1 - s) * uL
        + s * uR
        + (1 - tau) * (u0(X, n) - (1 - s) * u0(x_a, n) - s * u0(x_b, n))
    )
    B = s * (1 - s) * tau
    return A + B * model(X, T)


def u_bar_train_AB(
    model,
    epochs=2000,
    lr=1e-3,
    gamma=0,
    seed=0,
    alpha=0.5,
    a=0,
    b=1,
    T_end=1,
    uL=0,
    uR=0,
    u0=u_init,
    Nx=100,
    Nt=100,
    n=1,
    verbose=True,
):
    """Train a multiplicative hard-constraint PINN for the 1-D heat equation."""
    x = torch.linspace(a, b, Nx)
    t = torch.linspace(0.0, T_end, Nt)
    T_grid, X_grid = torch.meshgrid(t, x, indexing="ij")
    X = X_grid.reshape(-1, 1).requires_grad_(True)
    T = T_grid.reshape(-1, 1).requires_grad_(True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    loss_history = []

    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        u_bar_val = ubar_AB(model, X, T, a=a, b=b, T_end=T_end, uL=uL, uR=uR, n=n, u0=u0)
        u_xx = derivatives(X, u_bar_val, order=2)
        u_t = derivatives(T, u_bar_val, order=1)
        PDE_Loss = torch.mean((u_t - alpha * u_xx) ** 2)
        PDE_Loss.backward()
        optimizer.step()
        loss_history.append(PDE_Loss.item())
        if verbose:
            print(f"Epoch {epoch + 1}/{epochs} - loss: {PDE_Loss.item():.6e}")

    return model, loss_history


class FixedFourierFeatures(nn.Module):
    """Deterministic sinusoidal embedding ``[sin(n*pi*x), cos(n*pi*x)]``."""

    def __init__(self, n=1):
        super().__init__()
        self.n = n

    def forward(self, x):
        x_proj = self.n * np.pi * x
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=1)


class FourierMLP(nn.Module):
    """MLP augmented with fixed spatial Fourier features concatenated with time ``t``."""

    def __init__(self, output_dim=1, width=50, depth=3, activation=nn.Tanh, n=1):
        super().__init__()
        self.ff = FixedFourierFeatures(n=n)
        layers = [nn.Linear(3, width), activation()]
        for _ in range(depth - 1):
            layers.append(nn.Linear(width, width))
            layers.append(activation())
        layers.append(nn.Linear(width, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x, t):
        inp = torch.cat([self.ff(x), t], dim=1)
        return self.net(inp)
