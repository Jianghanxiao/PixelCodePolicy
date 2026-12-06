"""Expert-law juggling controller (tick level), fitted from demonstrations.

Phases per bounce:  READY (hold + creep) -> SWING (constant acceleration from rest over
n_sw ticks, reaching hit velocity V) -> CLIP (command the swing value at the predicted
ball/paddle meeting time) -> FOLLOW (n_ft ticks, decelerate V to 0) -> RETURN (jump to the
next ready pose computed from the outgoing flight) -> READY ...
The command of tick j is the paddle target for time (j+1)*DT.
"""
import numpy as np
from jug_flightmodel import z_of_t, vz_of_t, time_at_height, horiz_integral, horiz_weight, G

DT = 0.02


def quat_from_normal(n):
    """Minimal rotation taking +z to n, as wxyz (matches demonstration commands)."""
    n = np.asarray(n, np.float64); n = n / np.linalg.norm(n)
    ang = np.arccos(np.clip(n[2], -1, 1))
    ax = np.array([-n[1], n[0], 0.0]); s = np.linalg.norm(ax)
    if s < 1e-12:
        return np.array([1.0, 0, 0, 0])
    ax /= s
    return np.r_[np.cos(ang / 2), np.sin(ang / 2) * ax]


class Flight:
    """Ballistic + quadratic-drag flight in closed form (apex parameterisation)."""
    def __init__(self, ta, za, xa, vxa, ya, vya, k, fid=0):
        self.ta, self.za, self.xa, self.vxa, self.ya, self.vya, self.k = map(float, (ta, za, xa, vxa, ya, vya, k))
        self.fid = fid
        self.bid = 0

    def pos(self, t):
        t = np.atleast_1d(np.asarray(t, np.float64))
        z = z_of_t(t, self.ta, self.za, self.k); I = horiz_integral(t, self.ta, self.za, self.k)
        return np.c_[self.xa + self.vxa * I, self.ya + self.vya * I, z]

    def z(self, t):
        return float(z_of_t(np.array([t], np.float64), self.ta, self.za, self.k)[0])

    def vel(self, t):
        t = np.atleast_1d(np.asarray(t, np.float64))
        w = horiz_weight(t, self.ta, self.za, self.k)
        return np.c_[self.vxa * w, self.vya * w, vz_of_t(t, self.ta, self.za, self.k)]

    def arrival(self, h):
        return time_at_height(h, self.ta, self.za, self.k, True)

    def ballistic_arrival(self, t0, h):
        """Drag-free prediction (as the demonstrator's swing timing) from the state at t0."""
        z0 = self.z(t0); vz = float(vz_of_t(np.array([t0]), self.ta, self.za, self.k)[0])
        disc = vz ** 2 + 2 * G * (z0 - h)
        if disc < 0:
            return None
        return t0 + (vz + np.sqrt(disc)) / G

    def meet_swing(self, t_lo, t_hi, zv, a, Tv, rc):
        """Earliest t in [t_lo, t_hi] with centre - rc <= swing(t); t_lo if already met."""
        def gap(t):
            s = max(t - Tv, 0.0)
            return self.z(t) - rc - (zv + 0.5 * a * s * s)
        if gap(t_lo) <= 0:
            return t_lo
        if gap(t_hi) > 0:
            return None
        lo, hi = t_lo, t_hi
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if gap(mid) > 0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)


class ExpertLaw:
    """Fitted constants of the demonstrated controller."""
    def __init__(self, p):
        self.p = dict(p)

    def V_of_vin(self, vin):
        p = self.p
        return float(np.clip(p["V_c0"] + p["V_c1"] * vin, p["V_min"], p["V_max"]))

    def tilt(self, pxy, vxy, V, vin):
        p = self.p
        den = max(V - vin, 0.3)
        nx = (p["tx0"] + p["tx1"] * pxy[0] + p["tx2"] * vxy[0]) / den
        ny = (p["ty0"] + p["ty1"] * pxy[1] + p["ty2"] * vxy[1]) / den
        nh = np.array([nx, ny]); s = np.linalg.norm(nh)
        if s > p["n_max"]:
            nh *= p["n_max"] / s
        return nh

    def z_return(self, V, za):
        p = self.p
        return float(np.clip(p["zr0"] + p["zr1"] * V + p["zr2"] * za, p["z_ready_min"], p["z_ready_max"]))


class TickController:
    READY, SWING, FOLLOW = 0, 1, 2

    def __init__(self, law):
        self.law = law
        self.reset()

    def reset(self):
        self.phase = self.READY
        self.pose_xy = np.array([0.55, 0.0]); self.n = np.array([0.0, 0.0, 1.0]); self.q = np.array([1.0, 0, 0, 0])
        self.z_base = 0.48; self.R = 0; self.jumped = False; self.first_segment = True
        self.zv = self.Tv = self.V = self.a = self.Zb = None
        self.m = 0; self.z_ret = 0.48; self.V_ready = 0.3
        self.swing_fid = None
        self.swing_bid = None
        self.plan_bid = None
        self.clip_t = None
        self.events = []
        self._xyz_last_z = 0.48

    # ------------------------------------------------------------------
    def impact_plan(self, fl, zref):
        """Hit height, V, v_in, impact xy and horizontal velocity for flight fl and ready height zref."""
        p = self.law.p
        V = self.V_ready
        for _ in range(3):
            zh = zref + 0.5 * p["n_sw"] * V * DT + p["r_c"]
            Th = fl.arrival(zh)
            if Th is None:
                return None
            vin = float(fl.vel(Th)[0, 2])
            V = self.law.V_of_vin(vin)
        pos = fl.pos(Th)[0]; vel = fl.vel(Th)[0]
        return dict(V=V, vin=vin, Th=Th, zh=zh, pxy=pos[:2], vxy=vel[:2])

    def _set_lateral(self, plan):
        p = self.law.p
        nh = self.law.tilt(plan["pxy"], plan["vxy"], plan["V"], plan["vin"])
        self.n = np.array([nh[0], nh[1], np.sqrt(max(1 - nh @ nh, 0.0))]); self.q = quat_from_normal(self.n)
        self.pose_xy = plan["pxy"] + np.asarray(p["xy_off"]) + p["xy_n"] * nh

    def _return_plan(self, fl):
        p = self.law.p
        plan = self.impact_plan(fl, 0.5 - 0.5 * p["n_sw"] * self.V_ready * DT)
        if plan is None:
            return None, None
        z_ret = self.law.z_return(plan["V"], fl.za)
        plan2 = self.impact_plan(fl, z_ret)
        return (plan2 or plan), z_ret

    def do_return(self, fl, j):
        self.plan_bid = getattr(fl, "bid", 0)
        plan, z_ret = self._return_plan(fl)
        if plan is not None:
            self.V_ready = plan["V"]; self._set_lateral(plan); self.z_ret = z_ret
        self.z_base = self.z_ret; self.R = j; self.jumped = False
        self.phase = self.READY
        self.events.append(("return", j))

    def _swing_time(self, fl, j, zr, V):
        p = self.law.p
        ztop = zr + 0.5 * p["n_sw"] * V * DT
        Thb = fl.ballistic_arrival(j * DT, ztop + p["r_e"])
        if Thb is None:
            return None
        return Thb - p["n_sw"] * DT

    def _xyz_cmd(self, z):
        p = self.law.p
        lo = np.asarray(p["cmd_lo"]); hi = np.asarray(p["cmd_hi"])
        z = float(np.clip(z, lo[2], hi[2]))
        self._xyz_last_z = z
        xy = self.pose_xy + p["k_nz"] * (z - self.z_ret) * self.n[:2] / self.n[2]
        xy = np.clip(xy, lo[:2], hi[:2])
        return np.r_[xy, z, self.q]

    def _start_swing(self, j, Tv, zv, V, fl):
        p = self.law.p
        self.phase = self.SWING; self.Tv = Tv; self.zv = zv; self.V = V
        self.a = V / (p["n_sw"] * DT); self.swing_fid = fl.fid; self.swing_bid = getattr(fl, "bid", 0)
        self.events.append(("swing", j, Tv, V))

    def command(self, j, fl):
        """Command for tick j. fl: current flight estimate at time j*DT (None if unknown)."""
        p = self.law.p
        t0 = j * DT; t1 = (j + 1) * DT
        if self.phase == self.FOLLOW:
            self.m += 1
            new_flight = fl is not None and getattr(fl, "bid", 0) != self.swing_bid and fl.vel(t0)[0, 2] > -0.5
            aborted = False
            if (fl is not None and not new_flight and self.m >= p["abort_after"] and self.clip_t is not None
                    and fl.vel(t0)[0, 2] < 0 and fl.z(t0) > self.Zb + p["r_c"] + p["abort_margin"]):
                # verification failed: no bounce observed and the ball is still descending above
                # the paddle -> the clip was premature; re-plan a new strike for this flight
                self.events.append(("abort_follow", j))
                self.phase = self.READY; self.R = j
                self.z_base = float(np.clip(min(self._xyz_last_z, self.z_ret), p["z_ready_min"], p["z_ready_max"]))
                self.jumped = True; aborted = True
            if not aborted:
                forced = False
                if new_flight and self.m <= p["n_ft"]:
                    plan, z_ret = self._return_plan(fl)
                    if plan is not None:
                        Tv = self._swing_time(fl, j, z_ret, plan["V"])
                        if Tv is not None and t1 > Tv:
                            forced = True
                if self.m <= p["n_ft"] and not forced:
                    m = self.m
                    z = self.Zb + self.V * DT * (m - m * m / (2.0 * p["n_ft"]))
                    return self._xyz_cmd(z)
                if new_flight:
                    self.do_return(fl, j)
                    self.first_segment = False
                else:
                    self.z_base = self.z_ret; self.R = j; self.phase = self.READY; self.jumped = False
                    self.events.append(("return_noflight", j))
        if self.phase == self.READY:
            if fl is not None and self.plan_bid is not None and getattr(fl, "bid", 0) != self.plan_bid \
                    and fl.vel(t0)[0, 2] > -0.5:
                # a bounce happened while waiting (e.g. weak/unplanned contact): plan for the new flight
                self.do_return(fl, j); self.events.append(("replan_bounce", j))
            if fl is not None and (self.first_segment or p.get("lateral_update_ready", False)):
                plan, _ = self._return_plan(fl)
                if plan is not None:
                    self._set_lateral(plan)
            zr = self.z_base + p["creep"] * (j - self.R)
            plan = self.impact_plan(fl, zr) if fl is not None else None
            if plan is not None:
                self.V_ready = plan["V"]
                if (not self.jumped) and zr + 0.5 * p["n_sw"] * plan["V"] * DT > p["jump_thr"]:
                    self.z_base -= p["jump_dz"]; self.jumped = True
                    zr = self.z_base + p["creep"] * (j - self.R)
                Tv = self._swing_time(fl, j, zr, plan["V"])
                stale = plan["Th"] < t0 - 0.5 * DT
                if Tv is not None and t1 > Tv and fl.vel(t0)[0, 2] < 0.5 and not stale:
                    self._start_swing(j, Tv, zr, plan["V"], fl)
                    self.first_segment = False
            if self.phase == self.READY:
                return self._xyz_cmd(zr)
        if self.phase == self.SWING:
            Tb = None
            bounced = fl is not None and getattr(fl, "bid", 0) != self.swing_bid
            if fl is not None and not bounced:
                Tb = fl.meet_swing(t0, t1 + 0.5 * DT, self.zv, self.a, self.Tv, p["r_c"])
                if p.get("lateral_replan_swing", 0) > 0 and (Tb is None or t1 <= Tb):
                    plan = self.impact_plan(fl, self.zv)
                    if plan is not None:
                        tgt = plan["pxy"] + np.asarray(p["xy_off"])
                        if np.linalg.norm(tgt - self.pose_xy) > p["lateral_replan_swing"]:
                            self._set_lateral(plan); self.events.append(("lateral_replan", j))
            elif bounced:
                Tb = t0   # ball already bounced (impact detected) -> clip now
            if Tb is not None and Tb < t1:
                z_hi = self.zv + 0.5 * self.a * ((p["n_sw"] + 1) * DT) ** 2
                if Tb <= t0 and fl is not None and not bounced:
                    self.Zb = fl.z(t0) - p["r_late"]          # contact already due: late clip
                else:
                    s = max(Tb - self.Tv, 0.0); self.Zb = self.zv + 0.5 * self.a * s * s
                self.Zb = float(np.clip(self.Zb, self.zv, z_hi))
                self.phase = self.FOLLOW; self.m = 0; self.clip_t = Tb
                self.events.append(("clip", j, Tb))
                return self._xyz_cmd(self.Zb)
            s = max(t1 - self.Tv, 0.0)
            z = self.zv + 0.5 * self.a * s * s
            if t1 - self.Tv > (p["n_sw"] + 4) * DT:          # ball never met: end the swing
                self.Zb = z; self.phase = self.FOLLOW; self.m = 0
                self.events.append(("noclip", j))
            return self._xyz_cmd(z)
