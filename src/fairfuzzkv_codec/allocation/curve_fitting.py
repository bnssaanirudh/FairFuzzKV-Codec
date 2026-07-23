import numpy as np
from typing import List, Tuple, Callable
import warnings

class MonotoneInterpolator:
    """
    Non-parametric monotone interpolation.
    Ensures that distortion strictly decreases or stays flat as bits increase.
    """
    def __init__(self, bits: List[float], distortions: List[float]):
        if not bits or not distortions:
            raise ValueError("Empty data for MonotoneInterpolator")
            
        # Sort by bits
        sorted_indices = np.argsort(bits)
        self.b = np.array(bits)[sorted_indices]
        d = np.array(distortions)[sorted_indices]
        
        # Enforce monotonicity: D[i] <= D[i-1]
        self.d = np.zeros_like(d)
        self.d[0] = d[0]
        for i in range(1, len(d)):
            self.d[i] = min(self.d[i-1], d[i])
            
    def predict(self, b: float) -> float:
        """Linear interpolation between points, flat outside."""
        if b <= self.b[0]:
            return self.d[0]
        if b >= self.b[-1]:
            return self.d[-1]
            
        return np.interp(b, self.b, self.d)


class ExponentialCurveFitter:
    """
    Fits D(b) = alpha * exp(-beta * b).
    Uses log-linear regression: log(D) = log(alpha) - beta * b.
    """
    def __init__(self, bits: List[float], distortions: List[float], min_r2: float = 0.8):
        self.fallback = MonotoneInterpolator(bits, distortions)
        self.use_fallback = False
        
        if len(bits) < 2:
            self.use_fallback = True
            return
            
        b_arr = np.array(bits)
        d_arr = np.array(distortions)
        
        # Filter out D <= 0 for log
        valid = d_arr > 1e-12
        if np.sum(valid) < 2:
            self.use_fallback = True
            return
            
        b_valid = b_arr[valid]
        y = np.log(d_arr[valid])
        
        # Linear regression: y = mx + c
        A = np.vstack([b_valid, np.ones(len(b_valid))]).T
        m, c = np.linalg.lstsq(A, y, rcond=None)[0]
        
        self.alpha = np.exp(c)
        self.beta = -m
        
        # Check if decay is actually happening (beta > 0)
        if self.beta <= 0:
            self.use_fallback = True
            return
            
        # Compute R^2
        y_pred = m * b_valid + c
        ss_res = np.sum((y - y_pred)**2)
        ss_tot = np.sum((y - np.mean(y))**2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        if r2 < min_r2:
            self.use_fallback = True
            self.r2 = r2
        else:
            self.r2 = r2

    def predict(self, b: float) -> float:
        if self.use_fallback:
            return self.fallback.predict(b)
        return self.alpha * np.exp(-self.beta * b)
