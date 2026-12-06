"""Closed-form ball flight with gravity and quadratic air drag (|v| ~ |v_z|).

Vertical: apex parameterisation (ta, za); before the apex the ball rises with
v = c tan(w (ta - t)), after it falls with v = -c tanh(w (t - ta)), where
c = sqrt(g / k) and w = sqrt(g k).  Horizontal velocity decays with the vertical
path length: v_h(t) = v_h(ta) * exp(-k * (za - z(t)) * sign(t - ta)).
"""
import numpy as np

G = 9.81


def z_of_t(t, ta, za, k):
    t = np.asarray(t, dtype=np.float64)
    if k <= 1e-9:
        return za - 0.5 * G * (t - ta) ** 2
    w = np.sqrt(G * k)
    s = t - ta
    out = np.empty_like(s)
    up = s < 0
    arg = np.clip(w * (-s[up]), 0, 1.5)
    out[up] = za + np.log(np.cos(arg)) / k
    out[~up] = za - np.log(np.cosh(w * s[~up])) / k
    return out


def vz_of_t(t, ta, za, k):
    t = np.asarray(t, dtype=np.float64)
    if k <= 1e-9:
        return -G * (t - ta)
    w = np.sqrt(G * k); c = np.sqrt(G / k)
    s = t - ta
    out = np.empty_like(s)
    up = s < 0
    out[up] = c * np.tan(np.clip(w * (-s[up]), 0, 1.5))
    out[~up] = -c * np.tanh(w * s[~up])
    return out


def horiz_weight(t, ta, za, k):
    """d(position)/d(v_apex) for horizontal motion: v_h(t)/v_h(ta)."""
    z = z_of_t(t, ta, za, k)
    s = np.sign(np.asarray(t, dtype=np.float64) - ta)
    return np.exp(-k * (za - z) * s)


def horiz_integral(t, ta, za, k, n=64):
    """I(t) = integral_{ta}^{t} v_h(t')/v_h(ta) dt' (signed)."""
    t = np.atleast_1d(np.asarray(t, dtype=np.float64))
    if k <= 1e-9:
        return t - ta
    u = np.linspace(0.0, 1.0, n)
    tt = ta + (t[:, None] - ta) * u[None, :]
    w = horiz_weight(tt.ravel(), ta, za, k).reshape(tt.shape)
    return (t - ta) * np.trapezoid(w, u, axis=1)


def fit_vertical(t, z, k, wts=None, ta0=None, za0=None, iters=8):
    """Gauss-Newton fit of (ta, za) to observations z(t). Returns ta, za, rms."""
    t = np.asarray(t, np.float64); z = np.asarray(z, np.float64)
    wts = np.ones_like(t) if wts is None else np.asarray(wts, np.float64)
    if ta0 is None:
        tm = t.mean()
        A = np.c_[np.ones_like(t), t - tm]
        coef = np.linalg.lstsq(A * wts[:, None], (z + 0.5 * G * (t - tm) ** 2) * wts, rcond=None)[0]
        ta0 = tm + coef[1] / G; za0 = coef[0] + coef[1] ** 2 / (2 * G)
    ta, za = float(ta0), float(za0)
    for _ in range(iters):
        r = z - z_of_t(t, ta, za, k)
        J = np.c_[-vz_of_t(t, ta, za, k), np.ones_like(t)]
        Jw = J * wts[:, None]; rw = r * wts
        try:
            d = np.linalg.solve(Jw.T @ Jw + 1e-12 * np.eye(2), Jw.T @ rw)
        except np.linalg.LinAlgError:
            break
        ta += d[0]; za += d[1]
        if abs(d[0]) < 1e-7 and abs(d[1]) < 1e-8:
            break
    r = z - z_of_t(t, ta, za, k)
    return ta, za, float(np.sqrt(np.mean((r * wts) ** 2) / max(np.mean(wts ** 2), 1e-12)))


def fit_horizontal(t, x, ta, za, k, wts=None):
    """Linear fit x(t) = xa + va * I(t). Returns xa, va."""
    t = np.asarray(t, np.float64); x = np.asarray(x, np.float64)
    wts = np.ones_like(t) if wts is None else np.asarray(wts, np.float64)
    I = horiz_integral(t, ta, za, k)
    A = np.c_[np.ones_like(t), I] * wts[:, None]
    if len(t) < 2:
        return float(x[0]), 0.0
    coef = np.linalg.lstsq(A, x * wts, rcond=None)[0]
    return float(coef[0]), float(coef[1])


def time_at_height(zh, ta, za, k, descending=True):
    """Time when the trajectory passes height zh (descending or ascending branch)."""
    if zh > za:
        return None
    if k <= 1e-9:
        dt = np.sqrt(2 * (za - zh) / G)
    else:
        w = np.sqrt(G * k)
        if descending:
            dt = np.arccosh(np.exp(k * (za - zh))) / w
        else:
            dt = np.arccos(np.exp(-k * (za - zh))) / w
    return ta + dt if descending else ta - dt
