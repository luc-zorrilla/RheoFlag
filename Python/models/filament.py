import numpy as np
import math
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d
from scipy.linalg import solve
from scipy.optimize import root, approx_fprime
from models.core import Model, ModelList
import time
from dataclasses import dataclass

## --- Initial conditions --- ##

def StraightLine(N):
    """ A straight line """
    X_0 = np.zeros(N+2, dtype = np.double)
    return X_0

def Bend(N, k = 2, phi = np.pi / 4):
    """ A bend (of the kth segment). k = 2 and phi = pi/4 corresponds to ProximalBend """
    X_0 = np.zeros(N+2, dtype = np.double)
    X_0[k] = phi
    return X_0

def ProximalBend(N):
    """ A proximal bend (of the first segment) """
    X_0 = Bend(N, k = 2, phi = np.pi/4)
    return X_0    

def SecondBend(N):
    """ A proximal bend (of the second segment) """
    X_0 = Bend(N, k = 3, phi = np.pi/1024)
    return X_0

## --- Parameter functions --- ##

def Theta(X, k):
    """ Returns Theta_k from X_Np2. """

    theta_k = np.sum(X[2:k+3])
    return theta_k

def X2(X, i):
    """ Returns non-dimensional position vector X_i from X_Np2. """

    X_2 = np.zeros(2)
    # print("X[0]", X[0])
    # print("X_2[0]", X_2[0])
    X_2[0] = X[0]
    X_2[1] = X[1]
    for k in range(i):
        theta_k = Theta(X, k)
        X_2[0] += np.cos(theta_k)
        X_2[1] += np.sin(theta_k)
    return X_2

def X3N(X):
    """ Returns adimensional X_3N vector from X_Np2.

    Vectorised equivalent of the original per-segment loop (which called
    `X2`/`Theta` for every segment, recomputing cumsums from scratch):
    node positions and angles are single cumulative sums.
    """

    Xf = np.asarray(X, dtype=np.double).ravel()
    N = Xf.shape[0]-2
    theta = np.cumsum(Xf[2:])
    seg_x = np.cos(theta)
    seg_y = np.sin(theta)

    X_3N = np.zeros((3*N,1), dtype=np.double)
    X_3N[0, 0] = Xf[0]
    X_3N[N, 0] = Xf[1]
    if N > 1:
        X_3N[1:N, 0] = Xf[0] + np.cumsum(seg_x)[:-1]
        X_3N[N+1:2*N, 0] = Xf[1] + np.cumsum(seg_y)[:-1]
    X_3N[2*N:, 0] = theta

    return X_3N

def XNp2(X_3N):
    """ Returns adimensional X_Np2 vector from X_3N. """

    N = X_3N.shape[0]//3
    X_Np2 = np.zeros((N+2,), dtype=np.double)

    X_Np2[0] = X_3N[0,0] # x_0
    X_Np2[1] = X_3N[N,0] # y_0
    X_Np2[2] = X_3N[2*N,0] # alpha_0 = theta_0
    X_Np2[3:] = X_3N[2*N+1:,0] - X_3N[2*N:-1,0] # alpha_i = theta_i - theta_{i-1}
    return X_Np2

# Unit test
# N = 5
# X = ProximalBend(N)
# X_3N = X3N(X)
# print("X = ", X)
# print("X_3N = ", X_3N)

def QQ(X_3N):
    """ Non-dimensional Transfert matrix from X_Np2_dot to X_3N_dot. 
    It is shape-dependent while the opposite transfert matrix is not. """

    N = X_3N.shape[0]//3
    Q = np.zeros((3*N, N+2))
    Q[:N,0] = np.ones((N,1)).ravel()
    Q[N:2*N,1] = np.ones((N,1)).ravel()

    Q_x = np.zeros((N,N))
    Q_y = np.zeros((N,N))
    Q_theta = np.tri(N)
    
    for i in range(1,N):
        theta_im1 = X_3N[2*N+i-1,0]
        Q_x[i,:i] = Q_x[i-1,:i] - np.sin(theta_im1)*np.ones((1,i))
        Q_y[i,:i] = Q_y[i-1,:i] + np.cos(theta_im1)*np.ones((1,i))
    Q[:N,2:] = Q_x
    Q[N:2*N,2:] = Q_y
    Q[2*N:3*N,2:] = Q_theta
    return Q

## --- Fluid drag --- ##

def Eta(mu, r, L, h = -1):
    """ Returns the parallel drag coefficient (RFT). """
    if h<0:
        return 2 * np.pi * mu / (np.log(L/r) - 0.807)
    else:
        return 2 * np.pi * mu / np.log(2*h/r)

def Xi(mu, r, L, h = -1):
    """ Returns the perpendicular drag coefficient (RFT). """
    if h<0:
        return 4 * np.pi * mu / (np.log(L/r) + 0.193)
    else:
        return 2 * Eta(mu, r, L, h)

def GG(theta, gamma):
    """ Computes the matrix G of fluid drag for RFT computation. """

    G = np.zeros((3,5))
    cos = np.cos(theta)
    sin = np.sin(theta)

    G[0,0] = (gamma-1)*cos*sin
    G[1,1] = - G[0,0]
    G[0,1] = - sin**2 - gamma*cos**2
    G[1,0] = cos**2 + gamma*sin**2
    G[0,2] = - gamma*cos/2
    G[2,1] = G[0,2]
    G[1,2] = - gamma*sin/2
    G[2,0] = - G[1,2]
    G[2,2] = - gamma/3

    G[0,3] = 0
    G[0,4] = 0
    G[1,3] = 0
    G[1,4] = 0    

    # Components used for external flow only
    G[2,3] = - gamma * sin
    G[2,4] = gamma * cos

    return G

def _GG_all(theta, gamma):
    """Vectorised `GG` for an array of segment angles: returns shape (N, 3, 5)."""
    theta = np.asarray(theta, dtype=np.double).ravel()
    c = np.cos(theta)
    s = np.sin(theta)
    G = np.zeros((theta.shape[0], 3, 5))
    g00 = (gamma-1)*c*s
    G[:, 0, 0] = g00
    G[:, 1, 1] = -g00
    G[:, 0, 1] = -s**2 - gamma*c**2
    G[:, 1, 0] = c**2 + gamma*s**2
    G[:, 0, 2] = -gamma*c/2
    G[:, 2, 1] = G[:, 0, 2]
    G[:, 1, 2] = -gamma*s/2
    G[:, 2, 0] = -G[:, 1, 2]
    G[:, 2, 2] = -gamma/3
    G[:, 2, 3] = -gamma*s
    G[:, 2, 4] = gamma*c
    return G


def UU(X_3N, k, gamma):
    """ Non-dimensional operator G @ [X_dot] """
    N = X_3N.shape[0]//3
    theta_k = X_3N[2*N+k, 0]
    G = GG(theta_k, gamma)
    U = np.zeros((3, 3*N))
    U[:,k] = G[:,0]
    U[:,N+k] = G[:,1]
    U[:,2*N+k] = G[:,2]
    return U

def DD(X_3N, k, i):
    """ Returns non-dimensional (x_k-x_j, y_k-y_j, 1) """
    D = np.zeros((1,3))
    N = X_3N.shape[0]//3
    D[0,0] = X_3N[k,0] - X_3N[i,0]
    D[0,1] = X_3N[N+k,0] - X_3N[N+i,0]
    D[0,2] = 1
    return D

def AA(X_3N, gamma):
    """ Computes and returns non-dimensional A(X_3N) such that A @ X_3N_dot = A @ [Q @ X_dot] = B. """

    N = X_3N.shape[0]//3
    A = np.zeros((N+2,3*N))

    A[0,0] = 1 # 1*x0_dot = b_0
    A[1,N] = 1 # 1*y0_dot = b_1
    # A[2,2*N] = 1 # 1*theta_0_dot = b_2
    for j in range(0, N):
        for i in range(j, N):
            A[j+2,:] = A[j+2,:] + DD(X_3N, i, j) @ UU(X_3N, i, gamma)
    return A

## A dashpots
def ADB(taus_b, N):
    """ Returns the matrix used to model bending dashpots all along the axoneme.
    taus_b is a list of non-dimensional internal bending viscosities. """

    if len(taus_b)==(N-1):
        A_DB = np.diag([0,0,0] + taus_b)
    else:
        A_DB = np.zeros((N+2, N+2))
    return A_DB

def ADS(N):
    """ Returns the matrix A_DS used to model shear dissipation all along the axoneme.
    taus_s is a list of non-dimensional internal shearing viscosity.
    Remark: A_DS applies to X_3N_dot and not directly to X_Np2_dot """

    A_DS = np.zeros((N+2,3*N))
    A_DS[2:, 2*N:] = np.triu(np.ones((N, N))) # upper triangular matrix
    A_DS[2:, 2*N] = np.arange(-N, 0, 1) # change first column
    return A_DS

@lru_cache(maxsize=128)
def _ADB_cached(taus_b_key, N):
    """Cached `ADB` for a tuple of bending viscosities (constant per system)."""
    return ADB(list(taus_b_key), N)

@lru_cache(maxsize=128)
def _ADS_cached(N):
    """Cached `ADS(N)` (constant per N). Callers must not mutate the result."""
    return ADS(N)

# N = 10
# A_DS = ADS(N)
# print("A_DS = ", A_DS)
# exit()

## --- External flow --- ##

def CreateFlowField(A = 0., w0 = 0., psi = 0., T_meas = [], filename = ""):

    """ Creates a non-dimensional flow field and returns a string and an array representing resp. the type and data
    - 1. If filename = "" and if A = 0 or T_meas = [], there is no flow field: return 0
    - 2. If filemame = "" and if A > 0 and if w0 = 0, returns a constant homogeneous flow # TODO: change so the time dimension disappears
    - 3. If filemame = "" and if A > 0 and if w0 > 0, returns [A*sin(t)] for t in T (homogeneous flow)
    - 4. If a filename is given, import flow field from the file (PIV);
    Returned flow field in the 2 last cases is an array of shape (2x|T|)
    psi is the angle between the x-axis and the flow.

    Note: for a non-dimensional flow, A should be chosen in non-dimensional units and t is non-dimensional (i.e., counted in w0 units)

    """

    X_flow_field = 0
    return_string = "NO FLOW"

    if filename == "":
        if len(T_meas)<=1:
            if A == 0: # Case 1 - No Flow
                print("Case 1")
                return return_string, X_flow_field
            
            elif A>0 and w0 == 0: # Case 2 - A>0, Constant Flow
                X_flow_field = A * np.array([np.cos(psi), np.sin(psi)]).reshape((2,1))
                return_string = "CONSTANT FLOW: (psi, A) = (" + str(psi) + ", " + str(A) + ")"
                return return_string, X_flow_field
            
            else:
                raise ValueError(f"w0 > 0 but there T_span is 0-dimensional. w0 = {w0}")

        else: # Case 3
            if w0 == 0:
                X_flow_field = A * np.array([np.cos(psi), np.sin(psi)]).reshape((2,1)) @ np.ones((1, len(T_meas)))
            else:
                X_flow_field = A * np.array([np.cos(psi), np.sin(psi)]).reshape((2,1)) @ np.sin(w0*T_meas[:]).reshape((1,-1))
            return_string = "SINE FLOW: (psi, A, w0) = (" + str(psi) + ", " + str(A) + ", " + str(w0) + ")"

            return return_string, X_flow_field

    else: # Case 4
        # Import field from filename (Change later) # TODO: include experimental data
        return_string = "PIV-IMPORTED from " + filename
        return return_string, X_flow_field 

def Flow(X_3N, X_flow_field = np.array([0]) ):

    """ Computes non-dimensional average flow speed and 1st moment of flow speed on each axoneme segment
    given a flow vector field X_flow_field. There are N segments, numerated from 0 to N-1.
    If a homogeneous flow is imposed, the flow is supposed to be constant within the same segment and
    the first moment is a simple average. """

    N = X_3N.shape[0]//3
    X_dot_flow = np.zeros((4*N,1))

    # No flow is imposed
    if np.shape(X_flow_field)[0] == 1:
        return X_dot_flow

    # A homogeneous flow is imposed
    elif np.shape(X_flow_field)[0] == 2:
        X_dot_flow[:N, 0] = X_flow_field[0] # Flow velocity on x axis
        X_dot_flow[N:2*N, 0] = X_flow_field[1] # Flow velocity on y axis
        X_dot_flow[2*N:3*N, 0] = (1 / 2) * X_flow_field[0] # First moment of flow velocity on x axis
        X_dot_flow[3*N:, 0] = (1 / 2) * X_flow_field[1] # First moment of flow velocity on y axis
        return X_dot_flow

    # An inhomogeneous flow is imposed, e.g. with PIV experiments
    else: 
        # Add things here later
        return X_dot_flow

def TT_flow(X_dot_flow, k):
    """ Non-dimensional operator [X_dot_flow]_k where X_dot_flow is of shape (4*N x 1). 
    Returns the external flow components that contribute to the hydrodynamic drag, i.e.,
        - the flow speed on each segment (2 scalars),
        - the first moment of flow speed on each segment (2 scalars),
        - there is no direct contribution for the angle (see equations) (1 scalar). 
    """

    T_flow_k = np.zeros((5,1))
    N = X_dot_flow.shape[0]//4
    T_flow_k[2] = 0 # No (direct!) contribution for the filament angle

    T_flow_k[0] = - X_dot_flow[k] # Opposite of Flow velocity on x axis
    T_flow_k[1] = - X_dot_flow[N+k] # Opposite of Flow velocity on y axis
    T_flow_k[3] = X_dot_flow[2*N+k] # First moment of flow velocity on x axis
    T_flow_k[4] = X_dot_flow[3*N+k] # First moment of flow velocity on y axis

    return T_flow_k

## --- Right-hand side --- ##

def BC_L(X_3N, n_L=[0,0], m_L=0):
    """Returns non-dimensional B_C representing boundary conditions at the distal end. 
    Zero is default for a free end. n_L and m_L are chosen adimensionally."""

    N = X_3N.shape[0]//3
    B_C = np.zeros((N+2,1))

    ## point force and point moment at distal end.
    x_L = X_3N[N-1, 0] + np.cos(X_3N[-1, 0])
    y_L = X_3N[2*N-1, 0] + np.sin(X_3N[-1, 0])
    
    B_C[0] = - n_L[0]
    B_C[1] = - n_L[1]
    B_C[2:] = (y_L - X_3N[N:2*N])*n_L[0] - (x_L - X_3N[:N])*n_L[1] - m_L

    return B_C

def BC_0(X_3N, n_0 = [0,0], m_0 = 0):
    """ Returns non-dimensional right-hand side of the differential system for boundary conditions at s = 0 (proximal end). """

    N = X_3N.shape[0]//3
    B_C = np.zeros((N+2,1))

    B_C[0] = n_0[0] # force equation on x axis
    B_C[1] = n_0[1] # force equation y axis
    B_C[2] = m_0
    # Partial filament torque balances (B_C[3:]) does not depend on torque or force at s = 0.
    
    return B_C

def BB(X_3N): # Argument X_3N could be replaced by X
    """ Returns non-dimensional right-hand side of the differential system for bending elasticity. """

    N = X_3N.shape[0]//3
    B = np.zeros((N+2,1))

    B[0] = 0 # force equation (here on x axis) is not affected by elasticity
    B[1] = 0 # force equation (here on y axis) is not affected by elasticity    
    B[2] = 0 # total torque equation does not depend on bending resistance

    # Bending resistance (constitutive equations)
    B[3:] = (X_3N[2*N+1:, :] - X_3N[2*N:-1, :]) # Bending resistance
    
    return B

def BS(X_3N):
    """ Returns non-dimensional right-hand side of the differential system for shear elasticity. """

    N = X_3N.shape[0]//3
    B = np.zeros((N+2,1))

    # Boundary conditions at proximal end are zero (rows 0..2 remain 0).
    # Sliding resistance, vectorised with suffix sums over theta:
    # B[3+i] = sum_{m>i} theta_m - (N-i-1)*theta_0 for i in 0..N-2.
    if N > 1:
        theta = X_3N[2*N:, 0]
        suffix = np.cumsum(theta[::-1])[::-1]  # suffix[i] = sum_{m>=i} theta_m
        counts = np.arange(N-1, 0, -1, dtype=np.double)
        B[3:, 0] = suffix[1:N] - counts*theta[0]
    return B

def BFlow(X_3N, X_dot_flow, gamma):
    """ Returns non-dimensional B_flow representing moments due to background flow. This is similar to computations on the left-hand side of the differential equation.
    Importantly, when put on the right-hand side of the equation one should add a minus sign. """

    N = X_3N.shape[0]//3
    B_flow = np.zeros((N+2, 1))

    B_flow[0,0] = 0
    B_flow[1,0] = 0

    for j in range(N):
        for i in range(j, N):
            theta_i = X_3N[2*N+i, 0]
            B_flow[j+2,0] += np.squeeze(DD(X_3N, i, j) @ GG(theta_i, gamma) @ TT_flow(X_dot_flow, i))
    return B_flow

def BF(X_3N, Lambdas):
    """ returns B_F representing non-dimensional moments of uniform density forces on each segment.

    Vectorised with suffix sums. Note the zero check must handle the
    `[[0, 0]] * N` representation used by the simulator (the previous
    `Lambdas == [0]*N` comparison never matched it, so the full O(N^2)
    loop ran even for zero forcing).
    """
    N = len(Lambdas)
    B_F = np.zeros((N+2,1))
    Lam = np.asarray(Lambdas, dtype=np.double)
    if Lam.size == 0 or not np.any(Lam):
        return B_F
    Lam = Lam.reshape(N, 2)
    x = X_3N[:N, 0]
    y = X_3N[N:2*N, 0]
    th = X_3N[2*N:, 0]
    lam1 = Lam[:, 0]
    lam2 = Lam[:, 1]
    # B_F[j+2] = sum_{i>=j} lam2_i*(x_i - x_j + cos(th_i)/2)
    #                  - lam1_i*(y_i - y_j + sin(th_i)/2), via suffix sums.
    suffix1 = np.cumsum(lam1[::-1])[::-1]
    suffix2 = np.cumsum(lam2[::-1])[::-1]
    suffix1y = np.cumsum((lam1*(y + np.sin(th)/2))[::-1])[::-1]
    suffix2x = np.cumsum((lam2*(x + np.cos(th)/2))[::-1])[::-1]
    B_F[2:, 0] = suffix2x - x*suffix2 - suffix1y + y*suffix1
    return B_F

def BM(Zetas):
    """returns B_M representing torques between each segment. """
    N = len(Zetas)
    B_M = np.zeros((N+2,1))
    Z = np.asarray(Zetas, dtype=np.double).ravel()
    if Z.size == 0 or not np.any(Z):
        return B_M
    B_M[2:, 0] = np.cumsum(Z[::-1])[::-1]
    return B_M

### Active bending moments

def ActiveBending(X):
    # try with local (one node or more) constant + dissipation ()
    N = X.shape[0]-2
    B_active = np.zeros((N+2,1))
    return B_active

## --- Differential system AQX_dot = B --- ##

def g(
    t, 
    X, 
    Sp4, k0, bool_EI, Beta, # Hydrodynamic-Elasticity timescales
    taus_b, tau_s=0, # Internal Viscosity-Elasticity timescales
    gamma=2, # Drag ratio (RFT)
    n_L=[0,0], m_L=0, # Boundary conditions (at the tip)
    Lambdas=0, Zetas=0, InterpFlow=0, # External forcings: resp. force at node, torque at node, flow
):
    """ TODO: Missing description. """

    # --- Setup ---
    N = X.shape[0] - 2
    X_3N = X3N(X)

    x = X_3N[:N, 0]
    y = X_3N[N:2*N, 0]
    theta = X_3N[2*N:, 0]

    # --- Boundary conditions ---
    n_0 = n_L # This is later turned into a no-translation condition at the base, to avoid error propagation.
    m_0 = k0 * X[2]

    # --- Precompute GG (vectorised: (N, 3, 5)) ---
    G_all = _GG_all(theta, gamma)

    # --- Build A (vectorised equivalent of the original double loop) ---
    A = np.zeros((N+2, 3*N))
    A[0, 0] = 1
    A[1, N] = 1

    dx = x[None, :] - x[:, None]  # dx[j, i] = x_i - x_j
    dy = y[None, :] - y[:, None]
    for b in range(3):
        M = dx*G_all[None, :, 0, b] + dy*G_all[None, :, 1, b] + G_all[None, :, 2, b]
        A[2:, b*N:(b+1)*N] = np.triu(M)

    # --- Q matrix ---
    Q = QQ(X_3N)

    # --- Dissipation matrices are constant per system; they are assembled
    # (cached) and applied only when their coefficients are nonzero, in the
    # system-matrix section below. ---

    # --- Flow --- #
    if callable(InterpFlow):
        X_flow = InterpFlow(t) # Only t-dependent component
    else:
        if type(InterpFlow) == float or type(InterpFlow) == int:
            X_flow = np.array([0])
        elif InterpFlow.size == 2: 
            X_flow = InterpFlow
    X_dot_flow = Flow(X_3N, X_flow)

    # --- BFlow (vectorised) ---
    # TT_flow per segment, built once for all i (the original loop rebuilt
    # it for every (j, i) pair). With coeff[i, r] = sum_c G[i, r, c]*TT[i, c],
    # B_flow[j] = sum_{i>=j} (dx_ji*coeff[i,0] + dy_ji*coeff[i,1] + coeff[i,2]),
    # which collapses to suffix sums.
    fd = np.asarray(X_dot_flow, dtype=np.double).ravel()
    Tm = np.empty((N, 5))
    Tm[:, 0] = -fd[:N]
    Tm[:, 1] = -fd[N:2*N]
    Tm[:, 2] = 0.0
    Tm[:, 3] = fd[2*N:3*N]
    Tm[:, 4] = fd[3*N:4*N]
    coeff = np.einsum('irc,ic->ir', G_all, Tm)
    a1, a2, a3 = coeff[:, 0], coeff[:, 1], coeff[:, 2]
    suffix_a1 = np.cumsum(a1[::-1])[::-1]
    suffix_a2 = np.cumsum(a2[::-1])[::-1]
    suffix_mix = np.cumsum((x*a1 + y*a2 + a3)[::-1])[::-1]
    B_flow = np.zeros((N+2, 1))
    B_flow[2:, 0] = suffix_mix - x*suffix_a1 - y*suffix_a2

    # --- RHS ---
    # (ActiveBending currently returns zeros, so its term is omitted;
    # zero-coefficient terms are skipped instead of assembled.)
    B = BC_L(X_3N, n_L, m_L) + BC_0(X_3N, n_0, m_0)
    if bool_EI:
        B = B + BB(X_3N)
    if Beta != 0:
        B = B + Beta * BS(X_3N)
    B = B - BF(X_3N, Lambdas) - BM(Zetas) - Sp4 * B_flow

    # --- System matrix ---
    A_tilde = Sp4 * (A @ Q)
    if Beta != 0 and tau_s != 0:
        A_tilde -= (Beta * tau_s) * (_ADS_cached(N) @ Q)
    if bool_EI:
        A_db = _ADB_cached(tuple(float(v) for v in taus_b), N)
        if np.any(A_db):
            A_tilde -= A_db

    # --- Solve A_tilde @ X_dot = B => X_dot = inv(A_tilde) @ B ---
    try:
        X_dot = np.linalg.solve(A_tilde, B).ravel()
    except np.linalg.LinAlgError:
        X_dot = (np.linalg.pinv(A_tilde) @ B).ravel()

    # --- Enforce no-translation at the base (and not rotation at base): this is necessary to avoid error propagation.
    X_dot[0] = 0
    X_dot[1] = 0
    # --- Warning:  Those will translate into 0 eigenvalues when using a fixed-point search algorithm.

    return X_dot

def make_g_no_basal_translation( # TODO start using it in ViscoElasticFilament_Simulate
    t, 
    reduced_X, 
    Sp4, k0, bool_EI, Beta, # Hydrodynamic-Elasticity timescales
    taus_b, tau_s=0, # Internal Viscosity-Elasticity timescales
    gamma=2, # Drag ratio (RFT)
    n_L=[0,0], m_L=0, # Boundary conditions (at the tip)
    Lambdas=0, Zetas=0, InterpFlow=0, # External forcings: resp. force at node, torque at node, flow
    ):
        """ Compute g but get rid of unnecessary fixed variables (X_0, Y_0) = (0, 0). """
        augmented_X = np.hstack(([0,0], reduced_X)).reshape(-1,)
        g_computed = g(    
            t, 
            augmented_X, 
            Sp4, k0, bool_EI, Beta, # Hydrodynamic-Elasticity timescales
            taus_b, tau_s=0, # Internal Viscosity-Elasticity timescales
            gamma=2, # Drag ratio (RFT)
            n_L=[0,0], m_L=0, # Boundary conditions (at the tip)
            Lambdas=0, Zetas=0, InterpFlow=0, # External forcings: resp. force at node, torque at node, flow)
        )

        return g_computed[2:]

def ViscoElasticFilament_Simulate(int_params, ext_params, sim_params):
    """
    Run forward simulation for a single instance of the viscoelastic filament.
    This method should populate sim_output with the result before returning.
    Returns: {"value": np.ndarray, "shape": tuple} # Is shape necessary?
    """

    # Modify Lambdas and Zetas if they are None
    N = int_params['N']
    if ext_params['Lambdas'] is None:
        ext_params['Lambdas'] = [[0, 0]] * N
    if ext_params['Zetas'] is None:
        ext_params['Zetas'] = [0] * N

    Args = (
        # Internal parameters
        int_params['Sp4'],
        int_params['k0'],
        int_params['bool_EI'],
        int_params['Beta'],
        int_params['taus_b'],
        int_params['tau_s'],
        int_params['gamma'],
        int_params['n_L'],
        int_params['m_L'],
        # External parameters
        ext_params['Lambdas'],
        ext_params['Zetas'], 
        ext_params['InterpFlow'],
    )

    # Define the time limiter
    class StopOnTime:
        def __init__(self, max_simulation_time):
            self.max_simulation_time = max_simulation_time
            self.start_time = time.time()

        def terminate_integration(self, t, y, *args):
            if time.time() - self.start_time > self.max_simulation_time:
                return 0
            return 1
    time_limiter = StopOnTime(sim_params['T_sim_max'])

    # Run the simulation
    try:
        if callable(ext_params["InterpFlow"]): # Solve ODE by integrating in time
            method = sim_params['method']
            solver_options = dict(sim_params.get('solver_options') or {})

            def _solve_ode(options):
                return solve_ivp(
                    fun = g,
                    t_span = sim_params['T_span'],
                    y0 = int_params['X_0'],
                    args=Args,
                    t_eval=sim_params['T_eval'],
                    method = method,
                    events=time_limiter.terminate_integration,
                    **options,
                )

            sol = _solve_ode(solver_options)
            retried_lsoda = False
            if not sol.success and method == "LSODA":
                t0, t1 = sim_params['T_span']
                span = abs(float(t1) - float(t0))
                if math.isfinite(span) and span > 0.0:
                    floor = np.finfo(float).eps * max(1.0, abs(float(t0)))
                    requested = solver_options.get("first_step")
                    if requested is not None and float(requested) > 0.0:
                        retry_step = min(float(requested) * 0.1, span * 1e-6)
                    else:
                        retry_step = min(1e-8, span * 1e-6)
                    retry_step = max(retry_step, floor)
                    if retry_step < span:
                        retry_options = dict(solver_options)
                        retry_options["first_step"] = retry_step
                        sol = _solve_ode(retry_options)
                        retried_lsoda = True

            if not sol.success:
                message = getattr(sol, "message", "solver did not converge")
                raise RuntimeError(
                    f"ODE solver {method} failed: {message}"
                )

            T_sim = time.time() - time_limiter.start_time
            t_events = getattr(sol, "t_events", None)
            timed_out = bool(
                t_events
                and len(t_events) > 0
                and getattr(t_events[0], "size", 0) > 0
            )
            if timed_out:
                T_sim = np.inf
                mistake = np.array(["Solving aborted: too long."])
                print(mistake)
                sim_output = {"value": None, "shape": None}
            else:
                y = np.asarray(sol.y, dtype=float)
                sim_output = {"value": y, "shape": y.shape}
                if retried_lsoda:
                    sim_output["warning"] = (
                        "LSODA retried with a smaller initial step after a "
                        "convergence failure."
                    )

        else: # Root finding algorithm
            # Warning: excluded the first two coordinates because they are numerically fixed to 0 to avoid error propagation # TODO: use g_no_basal_translation instead

            # Method "hybr" seems to be the only one that works, because it handles metastable eigenvalues (i.e., lambda = 0)
            root_options = dict(sim_params.get('solver_options') or {})
            root_kwargs = {}
            if root_options:
                root_kwargs["options"] = root_options
            solver_tol = sim_params.get("solver_tol")
            if solver_tol is not None:
                root_kwargs["tol"] = float(solver_tol)
            sol = root(
                lambda x:g(0, np.hstack(([0,0], x)).reshape(int_params['N']+2,), *Args)[2:],
                int_params['X_0'][2:],
                method=sim_params["method"],
                **root_kwargs,
            )
            if not sol.success:
                raise RuntimeError(
                    f"Root solve did not converge: {sol.message}"
                )

            # Stability analysis
            ## Jacobian
            epsilon = np.sqrt(np.finfo(float).eps) * (1 + np.abs(sol.x))
            J = approx_fprime(sol.x, lambda x: g(0, np.hstack(([0,0], x)).reshape(int_params['N']+2,), *Args)[2:], epsilon=epsilon)
            eigenvalues = np.linalg.eigvals(J)

            ## Sign of eigenvalues
            tol = 1e-6 # Tolerance for numerical precision (before, we had tol = 0)
            is_stable = bool(np.all(np.real(eigenvalues) <= tol)) # (Meta-)stable if all Re(λ) <(=) 0. Equality means meta-stable.
            warning = None
            if not is_stable:
                max_re = float(np.max(np.real(eigenvalues))) if eigenvalues.size else 0.0
                warning = (
                    "Static equilibrium is unstable "
                    f"(max Re(eigenvalue) = {max_re:.3g}); "
                    "showing the converged equilibrium anyway."
                )

            sol.x = np.hstack(([0,0], sol.x)).reshape(int_params['N']+2,)
            sim_output = {
                "value": sol.x,
                "shape": sol.x.shape,
                "warning": warning,
            }

    except Exception as ex:
        T_sim = np.inf
        mistake = np.array([str(ex)])
        print(mistake)
        sim_output = {
            "value": np.nan,
            "shape": np.nan,
            "warning": None,
            "error": str(ex),
        }

    return sim_output

@dataclass
class ViscoElasticFilament(Model):
    int_params: Any
    ext_params: Any
    sim_params: Any

    def __post_init__(self):
        # Call parent's __post_init__ if it exists
        if hasattr(super(), '__post_init__'):
            super().__post_init__()
        
    def simulate_single(self) -> Dict[str, Any]:
        """
        Run forward simulation for a single instance of the viscoelastic filament.
        """
        
        res = ViscoElasticFilament_Simulate(self.int_params, self.ext_params, self.sim_params)
        self.sim_output = res
        return res

# Define the pre-determined function to transform (A, w0, psi) into InterpFlow
def FlowParams_to_InterpFlow(int_params, ext_params, sim_params):
    """ Transform external parameters (Lambdas, Zetas, A, w0, psi) -> (Lambdas, Zetas, InterpFlow). """

    ## Intermediate parameters
    T_eval = sim_params['T_eval']
    X_flow_field_string, X_flow_field = CreateFlowField(ext_params['A'], ext_params['w0'], ext_params['psi'], T_eval)
    ## Final parameters # TODO: modify so that one gets an interpolated flow in time except when "CONSTANT FLOW" (len(T_eval)==1)
    if ("NO FLOW" in X_flow_field_string):
        InterpFlow = 0
    elif ("CONSTANT FLOW" in X_flow_field_string):
        InterpFlow = X_flow_field # TODO: To be completed
    else:         
        InterpFlow = interp1d(np.array(T_eval).reshape(len(T_eval),), X_flow_field, axis=1, fill_value="extrapolate")
    
    return {'Lambdas': ext_params['Lambdas'], 'Zetas': ext_params['Zetas'], 'InterpFlow': InterpFlow}
    
# Define the ViscoElasticFilament_FlowParams class by composing the ViscoElasticFilament class
ViscoElasticFilament_FlowParams = ViscoElasticFilament.compose(
    compose_ext_params=FlowParams_to_InterpFlow,
)

# Define the pre-determined function to transform (A, w0, psi) into InterpFlow
def tau_b_to_taus_b(int_params, ext_params, sim_params):
    """ Transform internal parameters (..., tau_b, ...) -> (..., taus_b, ...). """
    
    new_int_params = int_params.copy()
    new_int_params['taus_b'] = [new_int_params['tau_b']]*(new_int_params['N']-1) # Making uniform distribution of taus_b.
    new_int_params.pop('tau_b')
    
    return new_int_params

ViscoElasticFilament_FlowParams_ScalarBending = ViscoElasticFilament_FlowParams.compose(
    compose_int_params=tau_b_to_taus_b,
)