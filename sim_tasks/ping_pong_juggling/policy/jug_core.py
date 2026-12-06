"""Policy core: vision Feature State + flight tracker + expert-law tick controller."""
import copy
import numpy as np
from jug_vision import detect_ball, Camera, triangulate
from jug_controller import TickController, ExpertLaw, DT, quat_from_normal
from jug_tracker import FlightTracker

BOX_LO = np.array([0.2, -0.45, 0.2]); BOX_HI = np.array([0.9, 0.45, 1.0])


def quat_to_normal(q):
    w, x, y, z = q
    return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])


class PolicyCore:
    def __init__(self, params):
        self.params = params
        self.cams = {"head": Camera(params["camera_head"]), "side": Camera(params["camera_side"])}
        self.law = ExpertLaw(params["law"])
        self.tp = params["tracker"]
        self.paddle_override = None     # offline evaluation only: commands that produced the recording
        self.reset()

    def reset(self):
        self.ctl = TickController(self.law)
        self.trk = FlightTracker(self.tp)
        self.issued = []
        self.pending = []
        self.last_chunk = None
        self.started = False
        self.debug = {}
        self.n_dec = 0
        self.terminal = False
        self.lost_count = 0
        self.meas = {}              # tick -> measured paddle z (robot_state at decisions)

    # ---------------- vision -------------------------------------------------
    def detect(self, views):
        return {c: detect_ball(views[c]) if (views is not None and c in views) else {"found": False}
                for c in ("head", "side")}

    def observe(self, t_sec, dets):
        tp = self.tp
        cams = []; uvs = []; use = []
        for c in ("head", "side"):
            d = dets[c]
            if not d["found"] or not (tp["area_min"][c] <= d["area"] <= tp["area_max"][c] or d.get("border")):
                continue
            uu = not d.get("cut_lr", False); vv = not d.get("cut_tb", False)
            if uu or vv:
                cams.append(self.cams[c]); uvs.append((d["u"], d["v"])); use.append((uu, vv))
        X = None; sigma = None; kind = "none"; res = None; self.single = False
        ncoord = sum(int(a) + int(b) for a, b in use)
        if len(cams) == 2 and ncoord >= 3:
            X, res = triangulate(cams, uvs, use)
            if X is not None and res.max() <= tp["reproj_max"]:
                sigma = tp["sigma_tri"] if ncoord == 4 else tp["sigma_tri_partial"]
                kind = "tri" if ncoord == 4 else "tri_partial"
            else:
                X = None; kind = "inconsistent"
        self.single = False
        if X is None:
            for c in ("side", "head"):
                d = dets[c]
                if not d["found"] or d.get("border"):
                    continue
                cam = self.cams[c]; C, ray = cam.ray(d["u"], d["v"])
                fl = self.trk.flight
                if self.trk.mature():
                    P = fl.pos(t_sec)[0]; s = float((P - C) @ ray); s_along = tp["sigma_single_pred"]
                else:
                    r = np.hypot(d["u"] - cam.cx, d["v"] - cam.cy) / cam.f
                    s = tp["size_k"][c] / np.sqrt(max(d["area"], 1.0) * np.cos(np.arctan(r)))
                    s_along = tp["sigma_single_size"]
                X = C + s * ray; kind = "single_" + c; self.single = True
                sigma = np.sqrt(tp["sigma_tri"] ** 2 + (s_along * ray) ** 2)
                break
        self.debug["obs_kind"] = kind
        self.debug["reproj_px"] = None if res is None else [round(float(v), 3) for v in res]
        return X, sigma, kind

    # ---------------- paddle trajectory (executed) ------------------------------
    def _cmd(self, i):
        src = self.paddle_override if self.paddle_override is not None else self.issued
        if len(src) == 0:
            return np.r_[0.55, 0.0, 0.5, 1.0, 0, 0, 0]
        i = min(max(i, 0), len(src) - 1)
        return np.asarray(src[i], np.float64)

    def _cmd_model(self, tau_ticks):
        k = int(np.floor(tau_ticks)); f = tau_ticks - k
        a = self._cmd(k - 1); b = self._cmd(k)
        return a + (b - a) * f, (b[2] - a[2]) / DT

    def paddle_at(self, tau_ticks):
        """Executed paddle pose at time tau (ticks): issued commands reached one tick later
        (linear in between), corrected by the measured paddle height at decision ticks."""
        pose, v = self._cmd_model(tau_ticks)
        if self.paddle_override is None and self.meas:
            ks = sorted(k for k in self.meas if abs(k - tau_ticks) <= 4)
            if ks:
                lo = [k for k in ks if k <= tau_ticks]; hi = [k for k in ks if k >= tau_ticks]
                def corr(k):
                    return self.meas[k] - self._cmd_model(float(k))[0][2]
                if lo and hi and hi[0] != lo[-1]:
                    a, b = lo[-1], hi[0]; w = (tau_ticks - a) / (b - a)
                    c = (1 - w) * corr(a) + w * corr(b)
                else:
                    c = corr(lo[-1] if lo else hi[0])
                pose = pose.copy(); pose[2] += float(np.clip(c, -0.02, 0.02))
        return pose, v

    def bounce_info(self, fl, t_prev, t, X, mode):
        """Contact of the tracked (incoming) flight with the executed paddle in (t_prev, t]."""
        tp = self.tp
        pz_now = self._cmd(int(round(t / DT)) - 1)[2]
        zmax = tp["bounce_zmax"] + 3.0 * max(t - t_prev - DT, 0.0)   # ball keeps rising while unobserved
        if X[2] > pz_now + zmax or X[2] < pz_now - 0.03:
            return None
        r = tp["r_contact"]
        def gap(tt):
            return fl.z(tt) - r - self.paddle_at(tt / DT)[0][2]
        lo = max(t_prev, t - tp["bounce_window_max"]); hi = t
        if mode == "crossed":
            if gap(lo) <= 0 or gap(hi) > 0:
                return None
            a, b = lo, hi
            for _ in range(30):
                m = 0.5 * (a + b)
                if gap(m) > 0:
                    a = m
                else:
                    b = m
            Ti = 0.5 * (a + b)
        else:
            ts = np.linspace(lo, hi, 21)
            g = np.array([gap(x) for x in ts])
            if g.min() > tp["bounce_gap_max"]:
                return None
            Ti = float(ts[int(np.argmin(g))])
        pose, vpad = self.paddle_at(Ti / DT)
        p_in = fl.pos(Ti)[0]; v_in = fl.vel(Ti)[0]
        if v_in[2] > 0:
            return None
        n = quat_to_normal(pose[3:7])
        return Ti, p_in, v_in, vpad, n

    # ---------------- main decision ------------------------------------------
    def decide(self, views, robot_state, tick, horizon=16, dets=None):
        t_sec = tick * DT
        if dets is None:
            dets = self.detect(views)
        X, sigma, kind = self.observe(t_sec, dets)
        if robot_state is not None and np.all(np.isfinite(robot_state[:3])):
            self.meas[int(tick)] = float(robot_state[2])
            if len(self.meas) > 64:
                self.meas.pop(min(self.meas))
        ev = self.trk.update(t_sec, X, sigma if sigma is not None else 1.0,
                             bounce_info=self.bounce_info if self.issued else None, single=self.single)
        self.debug["track_event"] = ev
        fl = self.trk.flight
        sim = copy.deepcopy(self.ctl)
        if not self.started and fl is not None:
            sim.do_return(fl, tick)
            self.started = True
        cmds = []; states = []
        for h in range(horizon):
            j = tick + h
            c = sim.command(j, fl) if fl is not None else self._hold()
            cmds.append(self._safe(c))
            if len(sim.events) > 60:
                del sim.events[:-40]
            states.append(copy.deepcopy(sim))
        self.pending = states
        self.last_chunk = np.array(cmds)
        self.n_dec += 1
        self.debug.update(phase=int(self.ctl.phase), flight_id=int(self.trk.fid), k_drag=round(float(self.trk.k), 4),
                          n_obs_flight=int(len(self.trk.obs)))
        return self.last_chunk

    def _hold(self):
        if self.issued:
            return np.asarray(self.issued[-1], np.float64).copy()
        return np.r_[0.55, 0.0, 0.48, 1.0, 0, 0, 0]

    def _safe(self, c):
        c = np.asarray(c, np.float64).copy()
        if not np.all(np.isfinite(c)):
            c = self._hold()
        c[:3] = np.clip(c[:3], BOX_LO, BOX_HI)
        q = c[3:7]; nq = np.linalg.norm(q)
        c[3:7] = q / nq if nq > 1e-9 else np.array([1.0, 0, 0, 0])
        return c

    def issued_action(self, action):
        self.issued.append(np.asarray(action, np.float64).copy())
        if self.pending:
            self.ctl = self.pending.pop(0)
