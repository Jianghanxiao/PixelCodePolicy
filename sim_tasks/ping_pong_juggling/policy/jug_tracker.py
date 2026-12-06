"""Causal ball Feature State: 3-D observations -> drag-aware flight segments with bounce events."""
import numpy as np
from jug_flightmodel import z_of_t, vz_of_t, horiz_integral, horiz_weight, G
from jug_controller import Flight

DT = 0.02


def accel_z(t, ta, za, k):
    v = vz_of_t(np.atleast_1d(t), ta, za, k)
    return -G - k * np.abs(v) * v


def fit_flight(obs, k, vprior=None, fid=0, bid=0):
    """Weighted Gauss-Newton fit of a drag flight.

    obs: list of (t, X(3), sigma(3)) with per-axis standard deviations.
    vprior: None or (T, v(3), sigma_vz, sigma_vh) soft velocity prior."""
    t = np.array([o[0] for o in obs], np.float64); X = np.array([o[1] for o in obs], np.float64)
    S = np.array([np.broadcast_to(np.asarray(o[2], np.float64), (3,)) for o in obs])
    W3 = 1.0 / S
    w = W3[:, 2]
    n = len(obs)
    if n == 0:
        return None
    if n == 1 and vprior is None:
        f = Flight(t[0], X[0, 2], X[0, 0], 0.0, X[0, 1], 0.0, k, fid); f.bid = bid
        return f
    # initial guess
    if vprior is not None and n == 1:
        T, v0, _, _ = vprior
        # ballistic apex from position at t[0] and velocity at T (~t0)
        vz0 = v0[2] - G * (t[0] - T)
        ta = t[0] + vz0 / G; za = X[0, 2] + vz0 ** 2 / (2 * G)
    else:
        tm = t.mean(); A = np.c_[np.ones(n), t - tm]
        coef = np.linalg.lstsq(A * w[:, None], (X[:, 2] + 0.5 * G * (t - tm) ** 2) * w, rcond=None)[0]
        ta = tm + coef[1] / G; za = coef[0] + coef[1] ** 2 / (2 * G)
    for _ in range(10):
        r = list((X[:, 2] - z_of_t(t, ta, za, k)) * w)
        J = list(np.c_[-vz_of_t(t, ta, za, k), np.ones(n)] * w[:, None])
        if vprior is not None:
            T, v0, svz, _ = vprior
            vz = vz_of_t(np.array([T]), ta, za, k)[0]
            r.append((v0[2] - vz) / svz)
            J.append(np.array([-accel_z(T, ta, za, k)[0], 0.0]) / svz)
        r = np.asarray(r); J = np.asarray(J)
        try:
            d = np.linalg.lstsq(J, r, rcond=None)[0]
        except np.linalg.LinAlgError:
            break
        ta += d[0]; za += d[1]
        if abs(d[0]) < 1e-8 and abs(d[1]) < 1e-9:
            break
    if not (np.isfinite(ta) and np.isfinite(za)):
        return None
    I = horiz_integral(t, ta, za, k)
    out = []
    for ax in (0, 1):
        wa = W3[:, ax]
        A = np.c_[np.ones(n), I] * wa[:, None]; b = X[:, ax] * wa
        if vprior is not None:
            T, v0, _, svh = vprior
            wT = horiz_weight(np.array([T]), ta, za, k)[0]
            A = np.r_[A, [[0.0, wT / svh]]]; b = np.r_[b, v0[ax] / svh]
        if n == 1 and vprior is None:
            out += [X[0, ax], 0.0]
        else:
            c = np.linalg.lstsq(A, b, rcond=None)[0]; out += [c[0], c[1]]
    f = Flight(ta, za, out[0], out[1], out[2], out[3], k, fid); f.bid = bid
    return f


class FlightTracker:
    def __init__(self, p):
        self.p = dict(p)
        self.reset()

    def reset(self):
        self.k = self.p["k_nominal"]; self.k_n = 0.0; self.k_sum = 0.0
        self.obs = []; self.vprior = None; self.flight = None; self.fid = 0
        self.last_bounce_t = None; self.outliers = []; self.n_obs_total = 0
        self.last_obs_t = None; self.n_missing = 0; self.history = []
        self.flight_age_obs = 0
        self.bid = 0

    def _refit(self):
        self.flight = fit_flight(self.obs, self.k, self.vprior, self.fid, self.bid)

    def _close_flight(self):
        obs = self.obs
        if len(obs) >= 8 and obs[-1][0] - obs[0][0] >= 0.24 and self.vprior is not None:
            best = None
            for k in np.linspace(0.06, 0.22, 33):
                fl = fit_flight(obs, k, None, self.fid, self.bid)
                if fl is None:
                    continue
                t = np.array([o[0] for o in obs]); z = np.array([o[1][2] for o in obs])
                rms = float(np.sqrt(np.mean((z - z_of_t(t, fl.ta, fl.za, k)) ** 2)))
                if best is None or rms < best[1]:
                    best = (k, rms)
            if best is not None and best[1] < 0.0008:
                self.k_sum += best[0]; self.k_n += 1
                n0 = self.p["k_prior_weight"]
                self.k = (n0 * self.p["k_nominal"] + self.k_sum) / (n0 + self.k_n)
        self.history.append(dict(fid=self.fid, n=len(obs)))

    def gate_ok(self, r, sigma3):
        p = self.p
        g = p["gate_base"] + 3.0 * np.asarray(sigma3, np.float64)
        npts = len(self.obs)
        if npts < 2:
            g = g + p["gate_young"]
        elif npts < 3:
            g = g + 0.5 * p["gate_young"]
        return bool(np.all(np.abs(r) < g))

    def mature(self):
        return self.flight is not None and len(self.obs) >= 3

    def start_bounce(self, Ti, p_in, v_in, v_paddle, n_paddle=None):
        """Begin a new flight at impact time Ti with restitution prior on velocity."""
        p = self.p
        e = p["e_prior"]
        n = np.array([0.0, 0.0, 1.0]) if n_paddle is None else np.asarray(n_paddle, np.float64)
        vrel = v_in - np.array([0.0, 0.0, v_paddle])
        vn = float(vrel @ n)
        v_out = v_in - (1.0 + e) * vn * n
        self._close_flight()
        self.fid += 1; self.bid += 1
        self.vprior = (Ti, v_out, p["sigma_vz_prior"], p["sigma_vh_prior"])
        self.obs = [(Ti, np.asarray(p_in, np.float64), np.full(3, p["anchor_sigma"]))]
        self.last_bounce_t = Ti
        self.outliers = []

    def update(self, t, X, sigma, bounce_info=None, single=False):
        """Add observation at time t (sigma: per-axis std). single: one-view (ray) observation.

        bounce_info(flight, t_prev, t, X, mode) -> (Ti, p_in, v_in, v_pad, n) or None, where
        mode 'crossed' requires the flight to reach the paddle in (t_prev, t] and mode 'closest'
        returns the closest approach in that interval."""
        p = self.p
        self.last_obs_t = t
        if X is None:
            self.n_missing += 1
            return "missing"
        X = np.asarray(X, np.float64); self.n_missing = 0
        sigma = np.broadcast_to(np.asarray(sigma, np.float64), (3,)).copy()
        if self.flight is None:
            self.n_obs_total += 1
            self.obs = [(t, X, sigma)]; self.vprior = None; self._refit()
            return "init"
        if single and not self.mature() and self.n_obs_total > 1 and self.vprior is None:
            return "single_skipped"
        self.n_obs_total += 1
        t_prev = max(o[0] for o in self.obs) if self.obs else t - p["bounce_window"]
        # (1) time-based bounce: the tracked flight must have reached the paddle since t_prev
        if bounce_info is not None and self.flight.vel(t_prev)[0, 2] < 0.3:
            info = bounce_info(self.flight, t_prev, t, X, "crossed")
            if info is not None:
                self.start_bounce(*info)
                self.obs.append((t, X, sigma)); self._refit()
                return "bounce"
        pred = self.flight.pos(t)[0]
        r = X - pred
        if self.gate_ok(r, sigma):
            if single and len(self.obs) == 1 and self.vprior is None and self.obs[0][2].max() > 0.002:
                self.obs = [(t, X, sigma)]
            else:
                self.obs.append((t, X, sigma))
            self._refit(); self.outliers = []
            return "ok"
        # (2) residual-based bounce: ball well above the prediction near the paddle
        if bounce_info is not None and r[2] > 3.0 * sigma[2] + p["gate_base"]:
            info = bounce_info(self.flight, t_prev, t, X, "closest")
            if info is not None:
                self.start_bounce(*info)
                self.obs.append((t, X, sigma)); self._refit()
                return "bounce"
        if single:
            return "single_outlier"
        if len(self.obs) == 1 and self.obs[0][2].max() > 0.002 and self.vprior is None:
            self.obs = [(t, X, sigma)]; self._refit()
            return "reinit"
        self.outliers.append((t, X, sigma))
        if len(self.outliers) >= p["restart_after"]:
            cand = fit_flight(self.outliers, self.k, None, self.fid + 1, self.bid)
            ok = cand is not None
            if ok and len(self.outliers) >= 3:
                res = [np.abs(o[1] - cand.pos(o[0])[0]).max() for o in self.outliers]
                ok = max(res) < p["gate_base"]
            if ok and len(self.outliers) == 2:
                # two points always fit: require a plausible velocity (|v| < 4 m/s, |v_h| < 0.6 m/s)
                v = cand.vel(self.outliers[-1][0])[0]
                ok = abs(v[2]) < 4.0 and np.hypot(v[0], v[1]) < 0.6
            if ok:
                self._close_flight(); self.fid += 1
                self.vprior = None; self.obs = list(self.outliers); self.outliers = []
                self._refit()
                return "restart"
            if len(self.outliers) > 3:
                self.outliers.pop(0)
        return "outlier"
