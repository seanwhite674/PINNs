"""Explicit finite-difference baseline and PINN solvers for the 1-D viscous Burgers' equation."""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


def burgers_fdm(a, b, T, dx, dt, nu, u0_func, uL, uR):
    """Solve ``u_t + u * u_x = nu * u_xx`` with an explicit central-difference scheme."""
    Nx = int((b - a) / dx) + 1
    Nt = int(T / dt) + 1
    x = np.linspace(a, b, Nx)
    t = np.linspace(0, T, Nt)

    diffusion_CFL = 2 * nu * dt / dx**2
    u_init_vals = u0_func(x, nu)
    convection_CFL = np.max(np.abs(u_init_vals)) * dt / dx
    print("Diffusion CFL", diffusion_CFL)
    print("Convection CFL ", convection_CFL)

    u = np.zeros((Nt, Nx))
    u[0, :] = u_init_vals

    for n in range(Nt - 1):
        u[n, 0] = uL
        u[n, -1] = uR
        for i in range(1, Nx - 1):
            convection = u[n, i] * (u[n, i + 1] - u[n, i - 1]) / (2 * dx)
            diffusion = nu * (u[n, i + 1] - 2 * u[n, i] + u[n, i - 1]) / dx**2
            u[n + 1, i] = u[n, i] - dt * convection + dt * diffusion
        u[n + 1, 0] = uL
        u[n + 1, -1] = uR

    return x, t, u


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


def derivatives(x, y):
    """Compute first and second derivatives ``(dy/dx, d^2y/dx^2)`` via autograd."""
    y_x = torch.autograd.grad(y.sum(), x, create_graph=True)[0]
    y_xx = torch.autograd.grad(y_x.sum(), x, create_graph=True)[0]
    return y_x, y_xx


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


def u_init(x, nu):
    """Smooth shock-like initial profile ``-tanh(x / nu)``."""
    return -torch.tanh(x / nu)


def train(
    model,
    epochs=2000,
    lr=1e-3,
    gamma=10,
    seed=0,
    nu=0.15,
    a=-1,
    b=1,
    T_end=1,
    uL=1,
    uR=-1,
    u0=u_init,
    Nx=100,
    Nt=100,
    verbose=True,
):
    """Train a soft-constraint PINN for the 1-D viscous Burgers' equation with Adam."""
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
        u_x, u_xx = derivatives(X_interior, u)
        u_t, _ = derivatives(T_interior, u)
        PDE_Loss = torch.sum((u_t + u * u_x - nu * u_xx) ** 2) / len(X_interior)

        u_ic = model(X_ic, T_ic)
        IC_Loss = torch.sum((u_ic - u0(X_ic, nu)) ** 2) / len(T_ic)

        ua = model(X_bc_left, T_bc_left)
        ub = model(X_bc_right, T_bc_right)
        BC_Loss = torch.sum((ua - uL) ** 2 + (ub - uR) ** 2) / (len(X_bc_left) + len(X_bc_right))

        loss = PDE_Loss + gamma * (IC_Loss + BC_Loss)
        loss.backward()
        optimizer.step()

        loss_history.append(float(loss.item()))
        pde_loss.append(PDE_Loss.item())
        ic_loss.append(IC_Loss.item())
        bc_loss.append(BC_Loss.item())

        if verbose:
            print(f"Epoch {epoch + 1}/{epochs} - loss: {loss.item()}")

    return model, loss_history, pde_loss, ic_loss, bc_loss


def ubar(model, X, T, a=-1, b=1, T_end=1, uL=0, uR=0, Nt=100, Nx=100, nu=1, u0=u_init):
    """Corrective hard-constraint trial solution enforcing IC and Dirichlet BCs exactly."""
    x_a = a * torch.ones_like(X)
    x_b = b * torch.ones_like(X)
    t_0 = torch.zeros_like(T)

    u_hat_L = model(x_a, T)
    u_hat_R = model(x_b, T)
    u_hat0 = model(X, t_0)
    u_hat0_a = model(x_a, t_0)
    u_hat0_b = model(x_b, t_0)

    u_init0 = u0(X, nu)
    u_init_a = u0(x_a, nu)
    u_init_b = u0(x_b, nu)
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
    nu=0.15,
    a=-1,
    b=1,
    T_end=1,
    uL=1,
    uR=-1,
    u0=u_init,
    Nx=100,
    Nt=100,
    verbose=True,
):
    """Train a hard-constraint PINN for the 1-D viscous Burgers' equation."""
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
        u_bar_val = ubar(model, X, T, a, b, T_end, uL, uR, Nt, Nx, nu, u0)
        u_bar_x, u_bar_xx = derivatives(X, u_bar_val)
        u_bar_t, _ = derivatives(T, u_bar_val)
        loss = torch.sum((u_bar_t + u_bar_val * u_bar_x - nu * u_bar_xx) ** 2) / len(X)
        loss.backward()
        optimizer.step()
        loss_history.append(float(loss.item()))
        if verbose:
            print(f"Epoch {epoch + 1}/{epochs} - loss: {loss.item()}")

    return model, loss_history
