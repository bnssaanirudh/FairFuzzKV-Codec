import numpy as np
from fairfuzzkv_codec.allocation.curve_fitting import ExponentialCurveFitter, MonotoneInterpolator

def test_exponential_fit():
    # D(b) = 100 * exp(-0.5 * b)
    bits = [2.0, 4.0, 8.0, 16.0]
    distortions = [100 * np.exp(-0.5 * b) for b in bits]
    
    fitter = ExponentialCurveFitter(bits, distortions, min_r2=0.9)
    assert not fitter.use_fallback
    assert np.isclose(fitter.alpha, 100.0, rtol=1e-2)
    assert np.isclose(fitter.beta, 0.5, rtol=1e-2)
    
    # Predict inside range
    pred = fitter.predict(6.0)
    assert np.isclose(pred, 100 * np.exp(-0.5 * 6.0), rtol=1e-2)

def test_fallback_poor_fit():
    bits = [2.0, 4.0, 8.0]
    distortions = [100.0, 99.0, 98.0] # Almost linear, not exponential, or just poor fit
    
    # Add noise to ruin R2
    distortions = [100.0, 10.0, 95.0]
    
    fitter = ExponentialCurveFitter(bits, distortions, min_r2=0.8)
    assert fitter.use_fallback
    
    # Monotone interpolation should enforce non-increasing
    # 100 -> 10 -> 95 gets transformed to 100 -> 10 -> 10
    assert fitter.predict(2.0) == 100.0
    assert fitter.predict(4.0) == 10.0
    assert fitter.predict(8.0) == 10.0 # Monotonized

def test_monotone_interpolator():
    bits = [2.0, 4.0, 8.0]
    distortions = [50.0, 60.0, 30.0] # Spike at 4.0
    
    interp = MonotoneInterpolator(bits, distortions)
    # 50 -> min(50, 60)=50 -> min(50, 30)=30
    assert interp.predict(2.0) == 50.0
    assert interp.predict(4.0) == 50.0
    assert interp.predict(8.0) == 30.0
    
    # Extrapolation
    assert interp.predict(1.0) == 50.0
    assert interp.predict(10.0) == 30.0
