"""Push planner for the T-pushing task: skill parameters chosen with the fitted push model.

Skills (all parameterised in the current block frame):
  approach(contact, direction): collision-free disc path to a staging point in front of
      the chosen contact, planned on a visibility graph around the T inflated by r_clear;
  push(contact, direction, depth): straight disc motion through the contact;
  settle: hold the final target until the disc stops (block motion ends with contact).
Candidate (contact, direction, depth) triples are scored by the model-predicted block
pose error after the push plus a time cost; the chosen plan is verified with a full
PD+contact rollout before it is issued.
"""
import numpy as np
from te_model import POLY, EDGE_NORMALS, CONVEX, rot, wrap, world_poly, t_distance


def t_keypoints(spacing=10.0):
    pts = []
    for x in np.arange(-60 + spacing / 2, 60, spacing):
        for y in np.arange(spacing / 2, 30, spacing):
            pts.append((x, y))
    for x in np.arange(-15 + spacing / 2, 15, spacing):
        for y in np.arange(30 + spacing / 2, 120, spacing):
            pts.append((x, y))
    return np.array(pts, float)


KEYPOINTS = t_keypoints()


KP_CENTROID = KEYPOINTS.mean(0)
KP_RHO2 = float(((KEYPOINTS - KP_CENTROID) ** 2).sum(1).mean())


def pose_error(poses, goal):
    """Geodesic pose error E = sqrt(|dc|^2 + rho^2 dtheta^2) of the block keypoints.

    dc: displacement of the keypoint centroid, dtheta wrapped to [-pi, pi], rho: RMS keypoint
    radius. Equals the RMS keypoint distance to first order near the goal, but stays linear
    in the rotation error up to 180 deg (the RMS chord distance flattens near a flipped block).
    """
    poses = np.atleast_2d(np.asarray(poses, float))
    c, s = np.cos(poses[:, 2]), np.sin(poses[:, 2])
    cx = poses[:, 0] + c * KP_CENTROID[0] - s * KP_CENTROID[1]
    cy = poses[:, 1] + s * KP_CENTROID[0] + c * KP_CENTROID[1]
    gc = rot(goal[2]) @ KP_CENTROID + goal[:2]
    dth = wrap(poses[:, 2] - goal[2])
    return np.sqrt((cx - gc[0]) ** 2 + (cy - gc[1]) ** 2 + KP_RHO2 * dth ** 2)


def chord_error(poses, goal):
    """RMS distance between corresponding block keypoints (reporting only)."""
    poses = np.atleast_2d(poses)
    c, s = np.cos(poses[:, 2]), np.sin(poses[:, 2])
    gx = KEYPOINTS @ rot(goal[2]).T + goal[:2]
    X = poses[:, None, 0] + c[:, None] * KEYPOINTS[None, :, 0] - s[:, None] * KEYPOINTS[None, :, 1]
    Y = poses[:, None, 1] + s[:, None] * KEYPOINTS[None, :, 0] + c[:, None] * KEYPOINTS[None, :, 1]
    return np.sqrt(((X - gx[None, :, 0]) ** 2 + (Y - gx[None, :, 1]) ** 2).mean(1))


# ---------------------------------------------------------------------------------------
# geometry helpers
def _point_seg_dist(P, A, B):
    """P (...,2), A,B broadcastable (...,2)."""
    AB = B - A
    t = np.clip(((P - A) * AB).sum(-1) / np.maximum((AB * AB).sum(-1), 1e-12), 0.0, 1.0)
    C = A + t[..., None] * AB
    return np.linalg.norm(P - C, axis=-1)


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def seg_poly_dist(P0, P1, poly):
    """Minimum distance between segments P0->P1 (M,2) and the closed polygon boundary (V,2).

    Returns 0 when a segment crosses the boundary. Endpoints are assumed outside the polygon.
    """
    A = poly[None, :, :]
    B = np.roll(poly, -1, axis=0)[None, :, :]
    p0 = P0[:, None, :]
    p1 = P1[:, None, :]
    d = np.minimum.reduce([_point_seg_dist(p0, A, B), _point_seg_dist(p1, A, B),
                           _point_seg_dist(A, p0, p1), _point_seg_dist(B, p0, p1)])
    r = p1 - p0
    s = B - A
    den = _cross(r, s)
    qp = A - p0
    with np.errstate(divide="ignore", invalid="ignore"):
        t = _cross(qp, s) / den
        u = _cross(qp, r) / den
    inter = (np.abs(den) > 1e-12) & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
    d = np.where(inter, 0.0, d)
    return d.min(1)


class PushPlanner:
    def __init__(self, model, goal, cfg):
        self.m = model
        self.goal = np.asarray(goal, float)
        self.cfg = dict(cfg)
        self._local_candidates = self._make_local_candidates()
        self._coarse = self._make_local_candidates(spacing=self.cfg.get("lookahead_spacing", 12.0), betas=[0.0])
        self.last_fail = None
        self.last_lookahead = None

    # ---- candidates ----------------------------------------------------------------------
    def _make_local_candidates(self, spacing=None, betas=None):
        c = self.cfg
        spacing = c["contact_spacing"] if spacing is None else spacing
        betas = c["betas_deg"] if betas is None else betas
        r = self.m.r
        out = []
        for i in range(8):
            a, b = POLY[i], POLY[(i + 1) % 8]
            n = EDGE_NORMALS[i]
            length = np.linalg.norm(b - a)
            ma = c["corner_margin"] if CONVEX[i] else r + 1.0
            mb = c["corner_margin"] if CONVEX[(i + 1) % 8] else r + 1.0
            if length - ma - mb < 0:
                continue
            k = max(int(np.floor((length - ma - mb) / spacing)) + 1, 1)
            us = np.linspace(ma, length - mb, k) if k > 1 else np.array([(ma + length - mb) / 2])
            for u in us:
                q = a + (b - a) / length * u
                for beta in np.deg2rad(betas):
                    d = rot(beta) @ (-n)
                    out.append((i, u, beta, q[0], q[1], n[0], n[1], d[0], d[1]))
        return np.array(out, float)

    def world_candidates(self, pose, local=None):
        LC = self._local_candidates if local is None else local
        R = rot(pose[2])
        q = LC[:, 3:5] @ R.T + pose[:2]
        n = LC[:, 5:7] @ R.T
        d = LC[:, 7:9] @ R.T
        C0 = q + n * self.m.r
        S = C0 - d * self.cfg["gap"]
        return S, d, C0, LC[:, :3]

    # ---- approach paths ------------------------------------------------------------------
    def _graph_nodes(self, pose, R):
        Pw = world_poly(pose)
        nodes = []
        for i in range(8):
            n1 = EDGE_NORMALS[i - 1] @ rot(pose[2]).T
            n2 = EDGE_NORMALS[i] @ rot(pose[2]).T
            p = Pw[i] + R * (n1 + n2) * 1.02
            nodes.append(p)
        nodes = np.array(nodes)
        lo, hi = self.cfg["agent_lo"], self.cfg["agent_hi"]
        ok = np.all((nodes >= lo) & (nodes <= hi), axis=1)
        ok &= t_distance(nodes, pose) >= R - 0.1
        return nodes[ok], Pw

    def approach(self, A, pose, targets):
        """Shortest collision-free paths from A to each target. Returns lengths, paths."""
        R = self.cfg["r_clear"]
        nodes, Pw = self._graph_nodes(pose, R)
        dA = float(t_distance(A[None], pose)[0])
        dT = t_distance(targets, pose)
        thrA = min(R, dA) - 0.5
        n = len(nodes)
        # node-node visibility
        dist = np.full(n, np.inf)
        prev = -np.ones(n, int)
        if n:
            vis_A = seg_poly_dist(np.repeat(A[None], n, 0), nodes, Pw) >= thrA
            dist[vis_A] = np.linalg.norm(nodes[vis_A] - A, axis=1)
            I, J = np.triu_indices(n, 1)
            vis_nn = seg_poly_dist(nodes[I], nodes[J], Pw) >= R - 0.5
            adj = np.full((n, n), np.inf)
            w = np.linalg.norm(nodes[I] - nodes[J], axis=1)
            adj[I[vis_nn], J[vis_nn]] = w[vis_nn]
            adj[J[vis_nn], I[vis_nn]] = w[vis_nn]
            done = np.zeros(n, bool)
            for _ in range(n):
                cand = np.where(~done, dist, np.inf)
                u = int(np.argmin(cand))
                if not np.isfinite(cand[u]):
                    break
                done[u] = True
                nd = dist[u] + adj[u]
                better = nd < dist
                dist[better] = nd[better]
                prev[better] = u
        T = len(targets)
        L = np.full(T, np.inf)
        via = -np.ones(T, int)
        thr_t = np.minimum(R, np.minimum(dT, dA)) - 0.5
        direct = seg_poly_dist(np.repeat(A[None], T, 0), targets, Pw) >= thr_t
        L[direct] = np.linalg.norm(targets[direct] - A, axis=1)
        if n:
            P0 = np.repeat(nodes, T, 0)
            P1 = np.tile(targets, (n, 1))
            thr = np.tile(np.minimum(R, dT) - 0.5, n)
            vis = (seg_poly_dist(P0, P1, Pw) >= thr).reshape(n, T)
            tot = dist[:, None] + np.linalg.norm(nodes[:, None, :] - targets[None], axis=2)
            tot = np.where(vis, tot, np.inf)
            j = np.argmin(tot, axis=0)
            best = tot[j, np.arange(T)]
            use = best < L - 1e-9
            L[use] = best[use]
            via[use] = j[use]
        # reconstruct
        paths = []
        for t in range(T):
            if not np.isfinite(L[t]):
                paths.append(None)
                continue
            seq = []
            u = via[t]
            while u >= 0:
                seq.append(nodes[u])
                u = prev[u]
            paths.append(seq[::-1])
        return L, paths

    # ---- commands ------------------------------------------------------------------------
    def commands(self, A, waypoints, S, push_end):
        """Lead-compensated command sequence along A -> waypoints -> S -> push_end."""
        c = self.cfg
        pts = [np.asarray(A, float)] + [np.asarray(w, float) for w in waypoints] + [np.asarray(S, float),
                                                                                    np.asarray(push_end, float)]
        pts = [p for i, p in enumerate(pts) if i == 0 or np.linalg.norm(p - pts[i - 1]) > 1e-6 or i == len(pts) - 2]
        pts = np.array(pts)
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        cum = np.r_[0.0, np.cumsum(seg)]
        total = cum[-1]
        s_push = total - np.linalg.norm(np.asarray(push_end) - np.asarray(S))
        corner_s = cum[1:-2] if len(cum) > 3 else np.array([])

        def at(s):
            s = np.clip(s, 0.0, total)
            i = min(np.searchsorted(cum, s, side="right") - 1, len(seg) - 1)
            f = (s - cum[i]) / max(seg[i], 1e-9)
            return pts[i] + f * (pts[i + 1] - pts[i])

        ref = [0.0]
        s = 0.0
        while s < total - 1e-6 and len(ref) < 400:
            v = c["v_app"]
            if s >= s_push:
                v = c["v_push"]
            else:
                v = min(v, c["v_push"] + (c["v_app"] - c["v_push"]) * max(s_push - s, 0.0) / c["decel"])
                if len(corner_s):
                    dc = np.min(np.abs(corner_s - s))
                    v = min(v, c["v_corner"] + (c["v_app"] - c["v_corner"]) * dc / c["decel"])
            s = min(s + max(v, 0.5), total)
            ref.append(s)
        lead = c["lead"]
        cmds, phase = [], []
        for t in range(1, len(ref)):
            sl = ref[min(t + lead, len(ref) - 1)]
            cmds.append(at(sl))
            phase.append(1 if ref[t] >= s_push - 1e-6 else 0)
        for _ in range(c["settle"]):
            cmds.append(at(total))
            phase.append(2)
        return np.clip(np.array(cmds), c["cmd_lo"], c["cmd_hi"]), np.array(phase, int)

    # ---- retreat / escape ----------------------------------------------------------------
    def retreat(self, pose, A, clearance):
        """Shortest collision-free move to a point at least `clearance` from the block.

        Returns (target, waypoints, length) or None if A is already clear / nothing reachable.
        """
        c = self.cfg
        A = np.asarray(A, float)
        if t_distance(A[None], pose)[0] >= clearance:
            return None
        angs = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        for rad in (clearance + 10.0, clearance + 25.0, clearance + 45.0):
            T = A + rad * np.stack([np.cos(angs), np.sin(angs)], 1)
            ok = np.all((T >= c["agent_lo"]) & (T <= c["agent_hi"]), axis=1) & (t_distance(T, pose) >= clearance)
            if not ok.any():
                continue
            L, paths = self.approach(A, pose, T[ok])
            if np.isfinite(L).any():
                k = int(np.argmin(L))
                return T[ok][k], paths[k], float(L[k])
        return None

    def escape_target(self, pose, A, clearance):
        """Exit point for a disc overlapping the block: along the outward normal of the closest edge."""
        loc = to_local_pt(A, pose)
        best = None
        for i in range(8):
            a, b = POLY[i], POLY[(i + 1) % 8]
            t = np.clip(np.dot(loc - a, b - a) / np.dot(b - a, b - a), 0.0, 1.0)
            q = a + t * (b - a)
            d = np.linalg.norm(loc - q)
            if best is None or d < best[0]:
                best = (d, q, EDGE_NORMALS[i])
        _, q, n = best
        target_local = q + n * clearance
        R = rot(pose[2])
        tgt = R @ target_local + pose[:2]
        return np.clip(tgt, self.cfg["agent_lo"], self.cfg["agent_hi"])

    # ---- planning ------------------------------------------------------------------------
    def time_to_go(self, E):
        """Heuristic remaining steps from pose error E: transport + log-rate fine alignment."""
        c = self.cfg
        return E / c["v_prog"] + c["t_fine"] * np.log1p(E / c["e_s"]) / np.log(c["rho"])

    def _evaluate(self, pose, A, cont_dir=None, exclude=None, local=None, depth_max=None):
        """Kinematic evaluation of all candidate pushes from (pose, A). Returns arrays or None."""
        c = self.cfg
        pose = np.asarray(pose, float)
        A = np.asarray(A, float)
        S, D, C0, meta = self.world_candidates(pose, local)
        r = self.m.r
        lo, hi = c["agent_lo"], c["agent_hi"]
        ok = np.all((S >= lo) & (S <= hi), axis=1)
        ok &= t_distance(S, pose) >= r + 2.0
        ok &= t_distance(C0, pose) >= r - 0.5
        kinds = np.zeros(len(S), int)
        # continuation pushes from the current disc position (no approach)
        if cont_dir is not None and t_distance(A[None], pose)[0] < r + c["cont_radius"]:
            extra = np.array([rot(db) @ cont_dir for db in np.deg2rad(c["cont_betas_deg"])])
            S = np.vstack([S, np.repeat(A[None], len(extra), 0)])
            D = np.vstack([D, extra])
            meta = np.vstack([meta, np.column_stack([np.full(len(extra), -1.0), np.zeros(len(extra)),
                                                     np.deg2rad(c["cont_betas_deg"])])])
            ok = np.r_[ok, np.ones(len(extra), bool)]
            kinds = np.r_[kinds, np.ones(len(extra), int)]
        idx = np.where(ok)[0]
        if len(idx) == 0:
            return None
        L, paths = self.approach(A, pose, S[idx])
        fin = np.isfinite(L)
        fin[kinds[idx] == 1] = True
        L[kinds[idx] == 1] = 0.0
        idx = idx[fin]
        L = L[fin]
        paths = [p for p, f in zip(paths, fin) if f]
        if len(idx) == 0:
            return None
        ds = c["ds"]
        K = int(np.ceil((c["gap"] + (depth_max or c["depth_max"])) / ds))
        Pk = self.m.kinematic_push(pose, S[idx], D[idx], ds, K)  # (K+1, N, 3)
        N = len(idx)
        E = pose_error(Pk.reshape(-1, 3), self.goal).reshape(K + 1, N)
        travel = np.arange(K + 1) * ds
        t_push = travel[:, None] / c["v_push"] + c["settle"]
        t_app = np.where(kinds[idx] == 1, 0.0, L / c["v_app"] + c["app_overhead"])[None, :]
        J = t_app + t_push + self.time_to_go(E)
        # walls: the block may not be pushed further out of [block_lo, block_hi] than it already is
        V = world_poly_batch(Pk.reshape(-1, 3)).reshape(K + 1, N, 8, 2)
        viol = np.maximum(c["block_lo"] - V, V - c["block_hi"]).max(axis=(2, 3))
        viol_now = float(wall_violation(pose, c))
        J = np.where(viol > max(viol_now, 0.0) + 0.5, np.inf, J)
        # push end point inside the workspace
        ends = S[idx][None] + D[idx][None] * travel[:, None, None]
        J = np.where(np.any((ends < c["cmd_lo"]) | (ends > c["cmd_hi"]), axis=2), np.inf, J)
        # the block must actually have been pushed (minimum travel beyond contact)
        J[travel < c["min_travel"], :] = np.inf
        moved = np.abs(Pk - pose[None, None]).max(axis=2) > 1e-6
        J = np.where(moved, J, np.inf)
        if exclude is not None:
            for e_idx in exclude:
                J[:, np.where(idx == e_idx)[0]] = np.inf
        return dict(S=S, D=D, meta=meta, kinds=kinds, idx=idx, L=L, paths=paths, Pk=Pk, E=E, J=J,
                    travel=travel, t_push=t_push, t_app=t_app, viol_now=viol_now, N=N)

    def _lookahead(self, ev, E_now, J_now):
        """Two-push lookahead used when no single push makes progress (e.g. a flipped block)."""
        c = self.cfg
        J, Pk, travel, idx, S, D = ev["J"], ev["Pk"], ev["travel"], ev["idx"], ev["S"], ev["D"]
        N = ev["N"]
        jt = np.argmin(J, axis=0)
        Jn = J[jt, np.arange(N)]
        cols, per_edge = [], {}
        for n in np.argsort(Jn):
            if not np.isfinite(Jn[n]) or len(cols) >= c["lookahead_k"]:
                break
            e = int(ev["meta"][idx[n], 0])
            if per_edge.get(e, 0) < 2:  # diversity: at most two first pushes per edge
                per_edge[e] = per_edge.get(e, 0) + 1
                cols.append(n)
        best = None
        for n in cols:
            j = jt[n]
            P1 = Pk[j, n]
            A1 = S[idx[n]] + D[idx[n]] * travel[j]
            t1 = float(ev["t_app"][0, n] + ev["t_push"][j, 0])
            ev2 = self._evaluate(P1, A1, local=self._coarse, depth_max=c["lookahead_depth"])
            if ev2 is None or not np.isfinite(ev2["J"]).any():
                continue
            k2 = np.unravel_index(np.argmin(ev2["J"]), ev2["J"].shape)
            J2 = t1 + float(ev2["J"][k2])
            E2 = float(ev2["E"][k2])
            if best is None or J2 < best[0]:
                best = (J2, n, j, E2)
        self.last_lookahead = None if best is None else {"J2": best[0], "E2": best[3], "J_now": J_now}
        if best is not None and (best[0] < J_now or best[3] < c["lookahead_ratio"] * E_now):
            return [(best[1], best[2], "lookahead")]
        return []

    def plan(self, pose, A, vA, cont_dir=None, exclude=None):
        """Choose the next push from block pose, disc position A and velocity vA."""
        c = self.cfg
        pose = np.asarray(pose, float)
        A = np.asarray(A, float)
        ev = self._evaluate(pose, A, cont_dir, exclude)
        if ev is None:
            return None
        S, D, meta, kinds, idx, L, paths = ev["S"], ev["D"], ev["meta"], ev["kinds"], ev["idx"], ev["L"], ev["paths"]
        E, J, travel, N, viol_now = ev["E"], ev["J"], ev["travel"], ev["N"], ev["viol_now"]
        E_now = float(pose_error(pose[None], self.goal)[0])
        J_now = float(self.time_to_go(np.array([E_now]))[0])
        # rank candidates (each with its best depth): time-to-go mode, else relative-reduction mode
        jt = np.argmin(J, axis=0)
        Jn = J[jt, np.arange(N)]
        order = [(n, jt[n], "time") for n in np.argsort(Jn) if Jn[n] < J_now - c["min_gain"]]
        ratio = np.where(np.isfinite(J), E / max(E_now, 1e-9), np.inf)
        jr = np.argmin(ratio, axis=0)
        rn = ratio[jr, np.arange(N)]
        order += [(n, jr[n], "ratio") for n in np.argsort(rn) if rn[n] < c["min_ratio"]]
        if not order and c.get("lookahead_k", 0) > 0:
            order = self._lookahead(ev, E_now, J_now)
        order = order[:c["max_attempts"]]
        self.last_fail = {"E_now": E_now, "J_now": J_now, "finite": int(np.isfinite(J).sum()),
                          "best_J": float(np.min(J)) if np.isfinite(J).any() else None,
                          "best_ratio": float(np.min(ratio)) if np.isfinite(ratio).any() else None,
                          "n_order": len(order), "rejections": []}
        if not order:
            return None
        # build commands for the top candidates and verify them with one batched PD+contact rollout
        built = []
        modes = []
        for n, j, md in order:
            ci = idx[n]
            modes.append(md)
            push_end = S[ci] + D[ci] * travel[j]
            if kinds[ci] == 1:
                waypoints, Sx = [], A
            else:
                waypoints, Sx = paths[n], S[ci]
            cmds, phase = self.commands(A, waypoints, Sx, push_end)
            built.append((n, ci, j, cmds, phase))
        Lmax = max(len(b[3]) for b in built)
        M = len(built)
        Cmd = np.stack([np.vstack([b[3], np.repeat(b[3][-1][None], Lmax - len(b[3]), 0)]) for b in built], 1)
        Pb = np.repeat(pose[None], M, 0)
        Xb = np.repeat(np.asarray(A, float)[None], M, 0)
        Vb = np.repeat(np.asarray(vA, float)[None], M, 0)
        traj_P, traj_X = [], []
        for t in range(Lmax):
            Pb, Xb, Vb = self.m.step(Pb, Xb, Vb, Cmd[t])
            traj_P.append(Pb.copy())
            traj_X.append(Xb.copy())
        traj_P = np.array(traj_P)
        traj_X = np.array(traj_X)
        rejected = 0
        for m_i, (n, ci, j, cmds, phase) in enumerate(built):
            P_pred = traj_P[:len(cmds), m_i]
            X_pred = traj_X[:len(cmds), m_i]
            E_pred = float(pose_error(P_pred[-1][None], self.goal)[0])
            pre = phase == 0
            moved_early = bool(pre.any() and (np.abs(P_pred[pre][:, :2] - pose[:2]).max() > c["approach_disturb"] or
                                              np.abs(wrap(P_pred[pre][:, 2] - pose[2])).max() > np.deg2rad(1.0)))
            out_bounds = bool(max(wall_violation(p, c) for p in P_pred) > max(viol_now, 0.0) + 0.5)
            worse = E_pred > E[j, n] + max(c["verify_abs"], c["verify_rel"] * E[j, n]) or \
                (modes[m_i] != "lookahead" and E_pred >= E_now)
            if moved_early or out_bounds or worse:
                rejected += 1
                self.last_fail["rejections"].append({"moved_early": moved_early, "out_bounds": out_bounds,
                                                     "E_kin": round(float(E[j, n]), 3), "E_pred": round(E_pred, 3)})
                continue
            return dict(cmds=cmds, phase=phase, pred_pose=P_pred, pred_agent=X_pred, mode=modes[m_i],
                        J=float(J[j, n]), J_now=J_now, E_now=E_now, E_kin=float(E[j, n]), E_pred=E_pred,
                        push_dir=D[ci].copy(), edge=int(meta[ci, 0]), u=float(meta[ci, 1]),
                        beta=float(meta[ci, 2]), travel=float(travel[j]), cand=int(ci), kind=int(kinds[ci]),
                        approach_len=float(L[n]), rejected=rejected)
        return None


def to_local_pt(p, pose):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    d = np.asarray(p, float) - np.asarray(pose[:2], float)
    return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])


def wall_violation(pose, c):
    V = world_poly(np.asarray(pose, float))
    return float(np.maximum(c["block_lo"] - V, V - c["block_hi"]).max())


def world_poly_batch(poses):
    c, s = np.cos(poses[:, 2]), np.sin(poses[:, 2])
    X = poses[:, None, 0] + c[:, None] * POLY[None, :, 0] - s[:, None] * POLY[None, :, 1]
    Y = poses[:, None, 1] + s[:, None] * POLY[None, :, 0] + c[:, None] * POLY[None, :, 1]
    return np.stack([X, Y], -1)
