import time
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch import Tensor
from torch.autograd import grad  
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm
from matplotlib.ticker import LinearLocator, FormatStrFormatter
from tqdm.notebook import tqdm_notebook as tqdm 
import plotly.graph_objects as go


class MLP(nn.Module):
    def __init__(self, input_dim=2, output_dim=1, width=50, depth=3, activation=nn.Tanh):
        """
        width  = neurons per hidden layer
        depth  = number of hidden layers
        """

        super().__init__()

        layers = []

        # Input layer
        layers.append(nn.Linear(input_dim, width))
        layers.append(activation())

        # Hidden layers
        for _ in range(depth - 1):
            layers.append(nn.Linear(width, width))
            layers.append(activation())

        # Output layer
        layers.append(nn.Linear(width, output_dim))

        self.net = nn.Sequential(*layers)


    def forward(self, x, t):
        input = torch.cat([x,t],axis=1)
        return self.net(input)


    
def derivatives(x, y, order=1):

    if order == 1:
        return torch.autograd.grad(
            y.sum(),
            x,
            create_graph=True
        )[0]

    elif order == 2:

        y_x = torch.autograd.grad(
            y.sum(),
            x,
            create_graph=True
        )[0]

        y_xx = torch.autograd.grad(
            y_x.sum(),
            x,
            create_graph=True
        )[0]

        return y_xx



def training_data(a,b,T,Nx,Nt):

    x = torch.linspace(a, b, Nx)         
    t = torch.linspace(0.0, T, Nt)

    T_grid, X_grid = torch.meshgrid(t, x, indexing='ij')   # both shape (Nt,Nx)

    X_flat = X_grid.reshape(-1, 1)   # shape (Nt*Nx, 1)
    T_flat = T_grid.reshape(-1, 1)   # shape (Nt*Nx, 1)

    #### ICS

    is_initial_t = (T_flat[:,0] == 0.0)
    is_later_t   = ~is_initial_t

    mask_ic = is_initial_t

    X_ic = X_flat[mask_ic].clone().requires_grad_(True)
    T_ic = T_flat[mask_ic].clone().requires_grad_(True)

    ### BCS 
    is_left_bc  = (X_flat[:,0] == a)
    is_right_bc = (X_flat[:,0] ==  b)

    mask_bc_left = is_left_bc & is_later_t
    mask_bc_right = is_right_bc & is_later_t
    is_boundary_x = is_left_bc| is_right_bc

    X_bc_left = X_flat[mask_bc_left].clone().requires_grad_(True)
    T_bc_left = T_flat[mask_bc_left].clone().requires_grad_(True)

    X_bc_right = X_flat[mask_bc_right].clone().requires_grad_(True)
    T_bc_right = T_flat[mask_bc_right].clone().requires_grad_(True)

    ### Internal points

    mask_interior = (~is_boundary_x) & is_later_t
    X_interior = X_flat[mask_interior].clone().requires_grad_(True)
    T_interior = T_flat[mask_interior].clone().requires_grad_(True)

    return X_ic,T_ic, X_bc_left,T_bc_left, X_bc_right, T_bc_right, X_interior,T_interior

def u_init(x, n):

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
    verbose=True
):

    torch.manual_seed(seed)
    np.random.seed(seed)

    optimizer = optim.Adam(model.parameters(), lr=lr)

    loss_history = []
    pde_loss = []
    ic_loss = []
    bc_loss = []

    (
        X_ic, T_ic,
        X_bc_left, T_bc_left,
        X_bc_right, T_bc_right,
        X_interior, T_interior
    ) = training_data(a, b, T_end, Nx, Nt)

    model.train()

    for epoch in range(epochs):

        optimizer.zero_grad()

        # ===== PDE LOSS =====
        u = model(X_interior, T_interior)

        u_xx = derivatives(X_interior, u, order = 2)
        u_t = derivatives(T_interior, u, order = 1)

        PDE_Residual = u_t - alpha * u_xx

        PDE_Loss = torch.mean(PDE_Residual**2)

        # ===== INITIAL CONDITION LOSS =====
        u_ic = model(X_ic, T_ic)

        IC_Err = u_ic - u0(X_ic, n)

        IC_Loss = torch.mean(IC_Err**2)

        # ===== DIRICHLET BC LOSS =====
        ua = model(X_bc_left, T_bc_left)
        ub = model(X_bc_right, T_bc_right)

        BC_Loss = (torch.mean((ua - uL)**2) + torch.mean((ub - uR)**2))

        # ===== TOTAL LOSS =====
        loss = PDE_Loss + gamma * (IC_Loss + BC_Loss)

        loss.backward()
        optimizer.step()

        # ===== STORE LOSSES =====
        loss_history.append(loss.item())
        pde_loss.append(PDE_Loss.item())
        ic_loss.append(IC_Loss.item())
        bc_loss.append(BC_Loss.item())

        if verbose and epoch % 100 == 0:
            print(
                f"Epoch {epoch+1}/{epochs} | "
                f"Total: {loss.item():.6e} | "
                f"PDE: {PDE_Loss.item():.6e} | "
                f"IC: {IC_Loss.item():.6e} | "
                f"BC: {BC_Loss.item():.6e}"
            )

    return model, loss_history, pde_loss, ic_loss, bc_loss


def ubar(model, X, T, a=0, b=1, uL=0, uR=0, n=1, u0=u_init):
    """
    Hard-constraint trial solution for the heat equation.
    Enforces:
        u(x,0) = u0(x)
        u(a,t) = uL
        u(b,t) = uR
    """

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

    u_bar = (
        u_hat
        + (u_init0 - u_hat0)
        + (b - X) / (b - a) * (uL - u_hat_L)
        + (X - a) / (b - a) * (uR - u_hat_R)
        - (b - X) / (b - a) * (u_init_a - u_hat0_a)
        - (X - a) / (b - a) * (u_init_b - u_hat0_b)
    )

    return u_bar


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
    verbose=True
):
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

        # Hard-constraint solution
        u_bar_val = ubar(model, X, T, a=a, b=b, uL=uL, uR=uR, n=n, u0=u0)

        # Heat equation residual: u_t - alpha u_xx = 0
        u_xx = derivatives(X, u_bar_val, order = 2)
        u_t = derivatives(T, u_bar_val, order = 1)

        pred_PDE = u_t - alpha * u_xx
        PDE_Loss = torch.mean(pred_PDE**2)

        PDE_Loss.backward()
        optimizer.step()

        loss_history.append(PDE_Loss.item())

        if verbose:
            print(f"Epoch {epoch+1}/{epochs} - loss: {PDE_Loss.item():.6e}")

    return model, loss_history


def ubar_AB(model, X, T, a=0, b=1, T_end=1, uL=0, uR=0, n=1, u0=u_init):
    """
    Hard-constraint trial solution of the form:
        u(x,t) = A(x,t) + B(x,t) N(x,t)

    Enforces:
        u(x,0) = u0(x)
        u(a,t) = uL
        u(b,t) = uR
    """

    # Normalize coordinates
    s = (X - a) / (b - a)     # spatial coordinate in [0, 1]
    tau = T / T_end           # time coordinate in [0, 1]

    x_a = a * torch.ones_like(X)
    x_b = b * torch.ones_like(X)

    # Base function A(x,t)
    A = (
        (1 - s) * uL
        + s * uR
        + (1 - tau) * (
            u0(X, n)
            - (1 - s) * u0(x_a, n)
            - s * u0(x_b, n)
        )
    )

    # Factor that vanishes on x=a, x=b, and t=0
    B = s * (1 - s) * tau

    # Free neural network output
    N = model(X, T)

    return A + B * N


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
    verbose=True
):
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

        # Hard-constraint solution
        u_bar_val = ubar_AB(model, X, T, a=a, b=b, T_end=T_end, uL=uL, uR=uR, n=n, u0=u0)

        # Heat equation residual: u_t - alpha u_xx = 0
        u_xx = derivatives(X, u_bar_val, order=2)
        u_t = derivatives(T, u_bar_val, order=1)

        pred_PDE = u_t - alpha * u_xx
        PDE_Loss = torch.mean(pred_PDE**2)

        PDE_Loss.backward()
        optimizer.step()

        loss_history.append(PDE_Loss.item())

        if verbose:
            print(f"Epoch {epoch+1}/{epochs} - loss: {PDE_Loss.item():.6e}")

    return model, loss_history




class FixedFourierFeatures(nn.Module):
    def __init__(self, n=1):
        super().__init__()
        self.n = n

    def forward(self, x):
        # x: (N, 1)
        x_proj = self.n * np.pi * x
        return torch.cat(
            [
                torch.sin(x_proj),
                torch.cos(x_proj)
            ],
            dim=1
        )


class FourierMLP(nn.Module):
    def __init__(
        self,
        output_dim=1,
        width=50,
        depth=3,
        activation=nn.Tanh,
        n=1
    ):
        super().__init__()

        self.ff = FixedFourierFeatures(n=n)

        input_dim = 2 + 1   # sin/cos features + time

        layers = []
        layers.append(nn.Linear(input_dim, width))
        layers.append(activation())

        for _ in range(depth - 1):
            layers.append(nn.Linear(width, width))
            layers.append(activation())

        layers.append(nn.Linear(width, output_dim))

        self.net = nn.Sequential(*layers)

    def forward(self, x, t):
        x_feat = self.ff(x)
        inp = torch.cat([x_feat, t], dim=1)
        return self.net(inp)





