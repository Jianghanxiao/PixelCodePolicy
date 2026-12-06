"""Causal, confidence-aware cube Feature State (visual part).

Maintains, from the head and side cameras only (one update per policy decision):
  * top-face identity with a two-observation confirmation rule (flip events),
  * accumulated counter-clockwise yaw (deg) from letter-mask rotation matching between
    decisions, snapped to the absolute modulo-90 face-square yaw when both ends of an
    increment have a validated square fit,
  * last reliable cube position (letter centroid) with its age,
  * cube-presence evidence from both cameras with hysteresis ('in_hand' / 'lost' /
    'unknown').
Stale values are reported with their age and never as fresh detections.
"""
import numpy as np
from features import head_cube_features, side_cube_features, rotation_between, _wrap90


class CubeTracker:
    def __init__(self, params):
        self.p = dict(params)
        self.reset()

    def reset(self):
        self.decision = -1
        self.ref_patch = None
        self.ref_yaw90 = None
        self.ref_decision = None
        self.yaw_total = 0.0
        self.yaw_series = []          # (decision, yaw_total) for valid increments only
        self.increments = []          # (decision, accepted increment in deg)
        self.n_increments = 0
        self.n_rejected = 0
        self.face = None
        self.face_candidate = None
        self.face_candidate_count = 0
        self.flips = 0
        self.pos = None
        self.pos_decision = None
        self.head_missing = 0
        self.side_missing = 0
        self.presence = "unknown"
        self.last = {}

    # ------------------------------------------------------------------
    def _accept_face(self, hf):
        """Two-observation confirmation of the top-face identity."""
        face = hf.get("face")
        if face is None or hf.get("face_conf", 0.0) < self.p["face_conf_min"]:
            return False
        if self.face is None:
            self.face = face
            return True
        if face == self.face:
            self.face_candidate, self.face_candidate_count = None, 0
            return True
        if face == self.face_candidate:
            self.face_candidate_count += 1
        else:
            self.face_candidate, self.face_candidate_count = face, 1
        if self.face_candidate_count >= 2:
            # confirmed change of the top face (cube tilted over); restart yaw reference
            self.face = face
            self.flips += 1
            self.ref_patch = None
            self.ref_yaw90 = None
            self.face_candidate, self.face_candidate_count = None, 0
            return True
        return False

    def update(self, head_rgb, side_rgb):
        self.decision += 1
        p = self.p
        hf = head_cube_features(head_rgb) if head_rgb is not None else {"found": False}
        sf = side_cube_features(side_rgb) if side_rgb is not None else {"side_found": False}
        inc = None
        status = "no_letter"
        plausible = False
        if hf.get("found"):
            x, y = hf["cx"], hf["cy"]
            bx0, by0, bx1, by1 = p["head_box"]
            plausible = bx0 <= x <= bx1 and by0 <= y <= by1 and hf["letter_area"] >= p["letter_area_min"]
        if plausible and self._accept_face(hf):
            self.pos = (hf["cx"], hf["cy"])
            self.pos_decision = self.decision
            y90 = hf["yaw90"] if hf.get("yaw90_valid") else None
            if self.ref_patch is None:
                status = "reference_set"
                self.ref_patch, self.ref_yaw90, self.ref_decision = hf["patch"], y90, self.decision
            else:
                gap = self.decision - self.ref_decision
                if gap <= p["max_gap"]:
                    # search window covers both 'cube static' (0) and nominal rotation over the gap
                    centre = 0.5 * p["nominal_rate"] * gap if gap > 1 else 0.0
                    ang, iou, second = rotation_between(self.ref_patch, hf["patch"], centre, 45.0)
                    if iou >= p["iou_min"] and iou - second >= p["iou_margin"]:
                        if y90 is not None and self.ref_yaw90 is not None:
                            # refine with the exact modulo-90 square increment when both agree
                            d90 = _wrap90(y90 - self.ref_yaw90)
                            corr = _wrap90(d90 - ang)
                            if abs(corr) <= p["snap_tol"]:
                                ang = ang + corr
                        inc = ang
                        self.yaw_total += ang
                        self.n_increments += 1
                        self.yaw_series.append((self.decision, self.yaw_total))
                        self.increments.append((self.decision, float(ang)))
                        self.increments = self.increments[-64:]
                        status = "tracked"
                        self.ref_patch, self.ref_yaw90, self.ref_decision = hf["patch"], y90, self.decision
                    else:
                        self.n_rejected += 1
                        status = "ambiguous"
                else:
                    status = "reference_reset_after_gap"
                    self.ref_patch, self.ref_yaw90, self.ref_decision = hf["patch"], y90, self.decision
        elif hf.get("found"):
            status = "implausible_or_unconfirmed"
        # presence evidence with hysteresis
        side_ok = False
        if sf.get("side_found"):
            sx0, sy0, sx1, sy1 = p["side_box"]
            side_ok = sx0 <= sf["side_cx"] <= sx1 and sy0 <= sf["side_cy"] <= sy1
        have_head, have_side = head_rgb is not None, side_rgb is not None
        if have_head:
            self.head_missing = 0 if plausible else self.head_missing + 1
        if have_side:
            self.side_missing = 0 if side_ok else self.side_missing + 1
        if plausible or side_ok:
            self.presence = "in_hand"
        elif not (have_head or have_side):
            pass                                   # no camera evidence at all: keep the belief
        elif ((not have_head or self.head_missing >= p["lost_after"])
              and (not have_side or self.side_missing >= p["lost_after"])):
            self.presence = "lost"                 # every available camera misses the cube
        self.last = {"status": status, "increment_deg": inc, "head_found": bool(hf.get("found")),
                     "plausible": bool(plausible), "side_ok": bool(side_ok),
                     "face_seen": hf.get("face"), "yaw90": hf.get("yaw90") if hf.get("yaw90_valid") else None,
                     "cx": hf.get("cx"), "cy": hf.get("cy"), "side_count": sf.get("side_count", 0),
                     "side_cy": sf.get("side_cy")}
        return self.last

    # ------------------------------------------------------------------
    def rotation_over(self, n_decisions):
        """Yaw change (deg) over roughly the last n decisions from valid increments, with the
        span actually covered; None if not enough evidence."""
        if not self.yaw_series:
            return None, 0
        d_now = self.decision
        older = [(d, y) for d, y in self.yaw_series if d <= d_now - n_decisions]
        recent = [(d, y) for d, y in self.yaw_series if d > d_now - n_decisions]
        if not recent:
            return None, 0
        if older:
            d0, y0 = older[-1]
        else:
            d0, y0 = self.yaw_series[0]
            if d0 == recent[-1][0]:
                return None, 0
        d1, y1 = recent[-1]
        return y1 - y0, d1 - d0

    def summary(self):
        age = None if self.pos_decision is None else self.decision - self.pos_decision
        return {"face": self.face, "flips": self.flips, "yaw_total_deg": round(self.yaw_total, 2),
                "increments": self.n_increments, "rejected": self.n_rejected,
                "pos": None if self.pos is None else [round(self.pos[0], 1), round(self.pos[1], 1)],
                "pos_age_decisions": age, "presence": self.presence, "last": self.last}
