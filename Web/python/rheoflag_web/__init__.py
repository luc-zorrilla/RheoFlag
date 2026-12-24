"""RheoFlag browser engine (Pyodide). Fixed: N=10, k0=1e12, gamma=2, T_sim_max=60."""
from .engine import FIXED, MAX_N_T, run

__all__ = ["FIXED", "MAX_N_T", "run"]
