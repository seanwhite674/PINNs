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


def burgers_fdm(a, b, T, dx, dt, nu, u0_func, uL, uR):

    ## Grid to solve on
    Nx = int((b - a)/dx) + 1
    Nt = int(T/dt) + 1

    x = np.linspace(a, b, Nx)
    t = np.linspace(0, T, Nt)

    Nx = len(x)
    Nt = len(t)


    # Stability numbers
    diffusion_CFL = 2 * nu * dt / dx**2
    print("Diffusion CFL", diffusion_CFL)

    # estimate max u from initial conds
    u_init = u0_func(x, nu)
    max_u = np.max(np.abs(u_init))
    convection_CFL = max_u * dt / dx
    print("Convection CFL ", convection_CFL)

    
    ## Sol grid
    u = np.zeros((Nt, Nx))

    # Initial condition
    u[0, :] = u0_func(x,nu)

    
    for n in range(0, Nt - 1):
        # Enforce boundary conditions
        u[n, 0] = uL
        u[n, -1] = uR

        for i in range(1, Nx - 1):
            convection = u[n, i] * (u[n, i+1] - u[n, i-1]) / (2*dx)
            diffusion = nu * (u[n, i+1] - 2*u[n, i] + u[n, i-1]) / dx**2

            u[n+1, i] = u[n, i] - dt * convection + dt * diffusion

        # Enforce BCs at next time step
        u[n+1, 0] = uL
        u[n+1, -1] = uR

    return x, t, u


# class MLP(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.fc1 = nn.Linear(2, 50, bias=True)
#         self.fc2 = nn.Linear(50, 100, bias=True)
#         self.fc3 = nn.Linear(100, 20, bias=True)
#         self.fc4 = nn.Linear(20, 1,bias = True )
#         self.tanh = nn.Tanh()
#         self.sigmoid = nn.Sigmoid()

#     def forward(self, x, t):
#         input = torch.cat([x,t],axis=1)
#         h = self.tanh(self.fc1(input))
#         h2 = self.tanh(self.fc2(h))
#         h3 = self.tanh(self.fc3(h2))
#         out = self.fc4(h3)
#         return out  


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
    
def derivatives(x, y):
    y_x = torch.autograd.grad(y.sum(), x, create_graph=True)[0]
    y_xx = torch.autograd.grad(y_x.sum(),x, create_graph = True)[0]
    return y_x, y_xx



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


def u_init(x,nu):    
    return -torch.tanh(x/nu) 

def train(model, epochs=2000, lr=1e-3, gamma=10, seed = 0,nu=0.15,  a = -1, b = 1, T_end = 1, uL = 1, uR = -1, u0 = u_init , Nx =100, Nt =100,  verbose = True):
    torchseed = torch.manual_seed(seed)
    npseed = np.random.seed(seed)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    loss_history = []
    pde_loss = []
    ic_loss = []
    bc_loss = []


    X_ic,T_ic, X_bc_left,T_bc_left,X_bc_right, T_bc_right,X_interior,T_interior = training_data(a,b,T_end,Nx,Nt)
    

    model.train()
    for epoch in range(epochs):
        running = 0.0   ### monitors the loss per epoch    
        optimizer.zero_grad()  ### 0 the gradient each iteration

        ##### Internal PDE Residual
        u = model(X_interior,T_interior)

        u_x, u_xx = derivatives(X_interior,u)
        u_t,_ = derivatives(T_interior,u)

        pred_PDE = u_t + u*u_x - nu*u_xx    

        true_PDE = 0
        PDE_Consistency_Err = pred_PDE - true_PDE


        PDE_Loss = 1/(len(X_interior))*torch.sum(PDE_Consistency_Err**2)

        #### IC Loss

        u_ic = model(X_ic, T_ic)
        
        IC_Err = u_ic - u0(X_ic,nu)

        IC_Loss = 1/(len(T_ic))*(torch.sum(IC_Err**2))

        ua = model(X_bc_left,T_bc_left)
        ub = model(X_bc_right,T_bc_right)

        BC_Err = (ua-uL)**2 + (ub-uR)**2 
        BC_Loss = 1/(len(X_bc_left) + len(X_bc_right))*(torch.sum(BC_Err))

        loss = PDE_Loss + gamma * (IC_Loss+ BC_Loss)

        loss.backward()  ### computes the gradient of the loss
        optimizer.step()   ### makes the step decided by optimiser here SGD
        running += loss.item()
        loss_history.append(float(loss.item()))
        pde_loss.append(PDE_Loss.item())
        ic_loss.append(IC_Loss.item())
        bc_loss.append(BC_Loss.item())
        

        if verbose:
            print(f"Epoch {epoch+1}/{epochs} - loss: {running}")
            
    return model, loss_history ,pde_loss, ic_loss, bc_loss


def ubar(model,X, T, a=-1,b=1,T_end=1,uL=0,uR=0,Nt = 100, Nx = 100,nu =1 ,u0=u_init):
    #### This function is manually setting the boundaries so the NN is only learning internal grid points
    #### we must define a u_hat_L = model(at x = a,t) also u_hat_R = model( at x = b, t)
    #### then also must defined u_hat_0 = model(x, t=0)

    x_a = a*torch.ones_like(X)
    x_b = b*torch.ones_like(X)

    t_0 = torch.zeros_like(T)

    u_hat_L = model(x_a,T)
    u_hat_R = model(x_b,T)
    u_hat0 = model(X,t_0)
    u_hat0_a = model(x_a,t_0)
    u_hat0_b = model(x_b,t_0)

    u_init0 = u0(X,nu)
    u_init_a = u0(x_a,nu)
    u_init_b = u0(x_b,nu)

    u_hat = model(X,T)

    u_bar = u_hat + (u_init0-u_hat0) +(b-X)/(b-a)*(uL - u_hat_L)+(X-a)/(b-a)*(uR - u_hat_R) - (b-X)/(b-a)*(u_init_a - u_hat0_a) - \
        (X-a)/(b-a)*(u_init_b - u_hat0_b)

    return u_bar


def u_bar_train(model, epochs=2000, lr=1e-3, gamma = 0, seed = 0,nu=0.15,  a = -1, b = 1, T_end = 1, uL = 1, uR = -1, u0 = u_init , Nx =100, Nt =100,  verbose = True):
    x = torch.linspace(a, b, Nx)         
    t = torch.linspace(0.0, T_end, Nt)

    T_grid, X_grid = torch.meshgrid(t, x, indexing='ij')   # both shape (Nt,Nx)

    X = X_grid.reshape(-1, 1).requires_grad_(True)
    T = T_grid.reshape(-1, 1).requires_grad_(True)

    torchseed = torch.manual_seed(seed)
    npseed = np.random.seed(seed)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    loss_history = []

    model.train()
    for epoch in range(epochs):
        running = 0.0   ### monitors the loss per epoch    
        optimizer.zero_grad()  ### 0 the gradient each iteration

        u_bar = ubar(model,X,T,a,b,T_end,uL,uR,Nt, Nx,nu ,u0)

        ##### Internal PDE Residual

        u_bar_x, u_bar_xx = derivatives(X,u_bar)
        u_bar_t,_ = derivatives(T,u_bar)

        pred_PDE = u_bar_t + u_bar*u_bar_x - nu*u_bar_xx    

        true_PDE = 0
        PDE_Consistency_Err = pred_PDE - true_PDE


        PDE_Loss = 1/(len(X))*torch.sum(PDE_Consistency_Err**2)

        loss = PDE_Loss
        
        loss.backward()  ### computes the gradient of the loss
        optimizer.step()   ### makes the step decided by optimiser here SGD
        running += loss.item()
        loss_history.append(float(loss.item()))
        
        if verbose:
            print(f"Epoch {epoch+1}/{epochs} - loss: {running}")
            
    return model, loss_history 