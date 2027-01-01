"""Scale transformations for optimizer parameters."""
from typing import Any, Callable, Dict, List, Tuple, Optional, Type

import numpy as np
from scipy.optimize import Bounds
from scipy.special import erf, erfinv


def log10_or_inf(x):
    result = np.full_like(x, -np.inf, dtype=float)
    mask = x != 0
    result[mask] = np.log10(x[mask])
    return result

def to_log10_scale(x, bounds):
    """
    Convert value(s) x within bounds (a, b) to log10 scale.
    
    Args:
        x: Scalar or numpy array of values to convert (must be in (a, b) and > 0)
        bounds: A tuple (a, b) where a and b can be finite, -inf, or inf
        
    Returns:
        Tuple of (log10-scaled values, transformed bounds (log_a, log_b))
        
    Raises:
        ValueError: If any x is not in valid range or is <= 0
    """
    a, b = bounds.lb, bounds.ub
    
    # Validate bounds
    if np.any(a < 0):
        raise ValueError(f"Lower bound a must be strictly positive (got {a})")
    if np.any(b <= 0) and np.any(not np.isinf(b)):
        raise ValueError(f"Upper bound b must be positive (got {b})")
    
    x = np.asarray(x, dtype=float)
    
    # Validate x values and clip them otherwise
    if np.any(x < a) or np.any(x > b):
        x = np.clip(x, a, b)
    
    # Transform bounds to log10 scale
    log_a = log10_or_inf(a)
    log_b = log10_or_inf(b)
    
    # Transform x to log10 scale
    log_x = log10_or_inf(x)
    
    return log_x, Bounds(log_a, log_b)


def from_log10_scale(log_x, log_bounds):
    """
    Convert value(s) from log10 scale back to original scale.
    
    Args:
        log_x: Scalar or numpy array of log10-scaled values
        log_bounds: A tuple (log_a, log_b) of transformed bounds
        
    Returns:
        Tuple of (original-scale values, original bounds (a, b))
    """
    log_a, log_b = log_bounds.lb, log_bounds.ub
    
    log_x = np.asarray(log_x, dtype=float)
    
    # Inverse transformation: 10^(log_x)
    x = np.power(10.0, log_x)
    
    # Original bounds (for reference/validation)
    a = np.power(10.0, log_a)
    b = np.power(10.0, log_b)
    
    return x, Bounds(a, b)

def to_bounded_scale(x, bounds):
    """
    Transform value(s) x within bounds (a, b) to the interval (-1, 1).
    
    Transformation rules:
    - Finite bounds (a, b): linear y = (x - (a+b)/2) / ((b-a)/2)
    - Semi-finite (a, +inf): y = erf(ln(x - a))
    - Semi-finite (-inf, b): y = erf(ln(b - x))
    - Unbounded (-inf, +inf): y = erf(x)
    
    Args:
        x: Scalar or numpy array of values to convert (must be in (a, b))
        bounds: A tuple (a, b) where a and b can be finite, -inf, or inf
        
    Returns:
        Tuple of (transformed values in (-1, 1), transformed bounds (-1, 1), transform_params)
        where transform_params contains the parameters needed for the inverse transformation
        
    Raises:
        ValueError: If x is not in valid range
    """
    a, b = bounds.lb, bounds.ub
    
    x = np.asarray(x, dtype=float)
    y = np.zeros_like(x)
    transform_params = []
    
    # Validate bounds and x
    for l in range(bounds.lb.shape[0]):

        a = bounds.lb[l]
        b = bounds.ub[l]
        x_l = x[l]
        
        if (not np.isinf(a)) and (not np.isinf(b)):
            if a >= b:
                raise ValueError(f"Invalid bounds: a={a} must be < b={b}")
            if x_l < a or x_l > b:
                raise ValueError(f"x_l value must be in bounds ({a}, {b}), and yet x_l = {x_l}")
            
            # Finite bounds: linear transformation
            midpoint = (a + b) / 2.0
            half_width = (b - a) / 2.0
            y[l] = (x_l - midpoint) / half_width
            transform_params.append({'type': 'finite', 'a': a, 'b': b})
            
        elif np.isinf(a) and np.isinf(b):
            # Unbounded: use erf
            y[l] = erf(x_l)
            transform_params.append({'type': 'unbounded'})
            
        elif np.isinf(b):
            # Semi-finite: (a, +inf)
            if a >= 0:
                raise ValueError(f"Lower bound a must be < +inf")
            if np.any(x_l < a):
                raise ValueError(f"x_l value must be in bounds ({a}, +inf), and yet x_l = {x_l}")
            with np.errstate(divide='ignore'):
                y[l] = erf(np.log(x_l - a))
            transform_params.append({'type': 'semi_finite_upper', 'a': a})
            
        else:
            # Semi-finite: (-inf, b)
            if b <= 0:
                raise ValueError(f"Upper bound b must be > -inf")
            if x_l > b:
                raise ValueError(f"x_l value must be in bounds (-inf, {b}), and yet x_l = {x_l}")
            with np.errstate(divide='ignore'):
                y[l] = -erf(np.log(b - x_l))
            transform_params.append({'type': 'semi_finite_lower', 'b': b})
    
    return y, Bounds(-1.0, 1.0), transform_params


def from_bounded_scale(y, transform_params):
    """
    Convert value(s) from bounded scale (-1, 1) back to original scale.
    
    Args:
        y: Scalar or numpy array of values in (-1, 1)
        transform_params: Dictionary containing transformation parameters from to_bounded_scale
        
    Returns:
        Tuple of (original-scale values, original bounds (a, b))
        
    Raises:
        ValueError: If y is not in (-1, 1) or if transform_params is invalid
    """
    y = np.asarray(y, dtype=float)
    x = np.zeros_like(y)
    A = np.zeros_like(y)
    B = np.zeros_like(y)
    
    # Validate y is in (-1, 1)
    if np.any(y < -1) or np.any(y > 1):
        raise ValueError(f"All y values must be in (-1, 1)")
    
    for l in range(y.shape[0]):
        
        y_l = y[l]
        transform_type = transform_params[l].get('type')
        
        if transform_type == 'finite':
            a = transform_params[l]['a']
            b = transform_params[l]['b']
            midpoint = (a + b) / 2.0
            half_width = (b - a) / 2.0
            x[l] = midpoint + y_l * half_width
            A[l], B[l] = a, b
            
        elif transform_type == 'unbounded':
            x[l] = erfinv(y_l)
            A[l], B[l] = -np.inf, np.inf
            
        elif transform_type == 'semi_finite_upper':
            a = transform_params[l]['a']
            x[l] = a + np.exp(erfinv(y_l))
            A[l], B[l] = a, np.inf
            
        elif transform_type == 'semi_finite_lower':
            b = transform_params[l]['b']
            # Forward: y = -erf(log(b - x))  =>  x = b - exp(erfinv(-y))
            x[l] = b - np.exp(erfinv(-y_l))
            A[l], B[l] = -np.inf, b
            
        else:
            raise ValueError(f"Unknown transform type: {transform_type}")
    
    bounds = Bounds(A, B)
    return x, bounds

def to_log10_bounded_scale(x, bounds):
    """
    Transform value(s) x within bounds (a, b) to (-1, 1) via two-stage process:
    1. Convert to log10 scale using to_log10_scale()
    2. Normalize log10 values to (-1, 1) using to_bounded_scale()
    
    Args:
        x: Scalar or numpy array of positive values to convert (must be in (a, b))
        bounds: A tuple (a, b) where a, b must be positive
        
    Returns:
        Tuple of (transformed values in (-1, 1), transformed bounds (-1, 1), transform_params)
        where transform_params contains all parameters needed for inverse transformation
        
    Raises:
        ValueError: If bounds or x contain non-positive values or invalid ranges
    """
    # Stage 1: Convert to log10 scale
    log10_x, log10_bounds = to_log10_scale(x, bounds)
    
    # Stage 2: Normalize log10 values to (-1, 1)
    y, _, bounded_params = to_bounded_scale(log10_x, log10_bounds)
    
    # Combine parameters for inverse transformation
    transform_params = {
        'log10_bounds': log10_bounds,
        'bounded_params': bounded_params
    }
    
    return y, Bounds(-1.0, 1.0), transform_params


def from_log10_bounded_scale(y, transform_params):
    """
    Convert values from (-1, 1) bounded scale back to original scale.
    Reverses the two-stage process:
    1. Convert from (-1, 1) back to log10 scale using from_bounded_scale()
    2. Convert from log10 scale back to original scale using from_log10_scale()
    
    Args:
        y: Scalar or numpy array of values in (-1, 1)
        transform_params: Dictionary containing transformation parameters from to_log10_bounded_scale
        
    Returns:
        Tuple of (original-scale values, original bounds (a, b))
        
    Raises:
        ValueError: If y is not in (-1, 1) or if transform_params is invalid
    """
    # Stage 1: Convert from (-1, 1) back to log10 scale
    bounded_params = transform_params['bounded_params']
    log10_x, log10_bounds = from_bounded_scale(y, bounded_params)
    
    # Stage 2: Convert from log10 scale back to original scale
    x, bounds = from_log10_scale(log10_x, log10_bounds)
    
    return x, bounds


