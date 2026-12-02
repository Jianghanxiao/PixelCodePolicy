"""Classical source-footprint correspondence and cup-local handle geometry."""
import cv2
import numpy as np

cv2.setNumThreads(1)


def components(rgb):
    image = cv2.resize(np.asarray(rgb, dtype=np.uint8), (320, 240))
    r, g, b = image.astype(float).transpose(2, 0, 1)
    h, s, v = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).transpose(2, 0, 1)
    green = (2 * g - r - b > 6) & (h > 25) & (h < 110) & (s > 25) & (v < 160) & (g > r * 0.88)
    green = cv2.morphologyEx(green.astype("uint8"), cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    _, labels, stats, centers = cv2.connectedComponentsWithStats(green)
    objects = []
    for idx, (statistic, center) in enumerate(zip(stats[1:], centers[1:]), 1):
        x, y, width, height, area = statistic
        if 12 <= area <= 900 and 2 <= width <= 70 and 2 <= height <= 65:
            yy, xx = np.where(labels == idx)
            points = np.c_[xx, yy].astype(float)
            covariance = np.cov(points.T)
            eig, vec = np.linalg.eigh(covariance)
            axis = vec[:, -1]
            if axis[0] < 0:
                axis = -axis
            objects.append(
                {
                    "xy": center,
                    "bbox": statistic,
                    "axis": axis,
                    "elongation": float(np.sqrt(max(eig[-1], 1) / max(eig[0], 1))),
                    "mean_rgb": image[labels == idx].mean(0),
                    "pixels": points,
                }
            )
    pink = (r > 1.14 * g) & (r > 1.18 * b) & (s > 45) & (s < 180) & (v < 225)
    pink[:62] = False
    pink[195:] = False
    pink[:, :15] = False
    pink[:, 305:] = False
    pink = cv2.morphologyEx(pink.astype("uint8"), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, labels, stats, centers = cv2.connectedComponentsWithStats(pink)
    cups = []
    for idx, (statistic, center) in enumerate(zip(stats[1:], centers[1:]), 1):
        x, y, width, height, area = statistic
        if 220 < area < 3500 and 15 < width < 65 and 18 < height < 75:
            yy, xx = np.where(labels == idx)
            upper = yy < y + height * 0.35
            cups.append(
                {
                    "xy": np.array([float(xx[upper].mean()), y + height * 0.20]),
                    "bbox": statistic,
                    "area": int(area),
                }
            )
    cups.sort(key=lambda item: item["area"], reverse=True)
    return image, objects, cups, green


def table_polygon(image):
    r, g, b = image.astype(float).transpose(2, 0, 1)
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    mask = (hsv[:, :, 2] > 115) & (hsv[:, :, 1] < 105) & (r > g * 0.95) & (g > b * 0.93)
    mask[:48] = False
    mask = cv2.morphologyEx(mask.astype("uint8"), cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if len(stats) <= 1:
        return None
    label = int(labels[220, 160])
    if label == 0:
        label = int(np.argmax(stats[1:, -1])) + 1
    contours, _ = cv2.findContours(
        (labels == label).astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    return cv2.convexHull(max(contours, key=cv2.contourArea))


def initial_scene(rgb):
    image, objects, cups, green = components(rgb)
    cup = cups[0] if cups else None
    polygon = table_polygon(image)
    supported = []
    for obj in objects:
        x, y, width, height, area = obj["bbox"]
        inside = (
            polygon is not None
            and cv2.pointPolygonTest(polygon, tuple(map(float, obj["xy"])), False) >= 0
        )
        if inside and obj["elongation"] > 1.6 and width > height * 1.25 and area > 90:
            if cup is None or np.linalg.norm(obj["xy"] - cup["xy"]) > cup["bbox"][2] * 1.5:
                supported.append(obj)
    supported.sort(key=lambda obj: obj["bbox"][-1], reverse=True)
    tool = supported[0] if len(supported) == 1 else None
    return {
        "image": image,
        "tool": tool,
        "cup": cup,
        "objects": objects,
        "green": green,
        "source_candidates": len(supported),
        "table_polygon": polygon,
    }


def cup_handle(rgb, cup, method="regional_color", initial_image=None, purpose="approach"):
    image, objects, cups, global_green = components(rgb)
    if cup is None:
        return None, []
    center = np.asarray(cup["xy"])
    width = float(cup["bbox"][2])
    height = float(cup["bbox"][3])
    left = max(0, int(center[0] - width))
    right = min(320, int(center[0] + width + 1))
    top = max(0, int(center[1] - height * 1.8))
    bottom = min(240, int(center[1] + height * 0.60 + 1))
    region = image[top:bottom, left:right]
    r, g, b = region.astype(float).transpose(2, 0, 1)
    hue, sat, val = cv2.cvtColor(region, cv2.COLOR_RGB2HSV).transpose(2, 0, 1)
    orange = (hue < 25) & (sat > 145) & (val > 65)
    orange[np.indices(orange.shape)[0] + top >= int(cup["bbox"][1])] = False
    mask = (
        (2 * g - r - b > 3) & (hue > 25) & (hue < 115) & (sat > 22) & (val < 160) & (g > r * 0.88)
    )
    # The hand's orange finger edges give a visible occlusion boundary. Tool
    # pixels extend beneath those edges. This separates the green mount above.
    orange_rows = np.where(orange)[0]
    if len(orange_rows):
        lower_edge = int(np.quantile(orange_rows, 0.95))
        mask &= np.indices(mask.shape)[0] >= lower_edge
    mask = cv2.morphologyEx(mask.astype("uint8"), cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    candidates = []
    for idx, (st, xy) in enumerate(zip(stats[1:], centers[1:]), 1):
        x, y, w, h, area = st
        if not (10 <= area <= 1200 and 2 <= w <= width * 1.3 and 3 <= h <= height * 1.3):
            continue
        py, px = np.where(labels == idx)
        points = np.c_[px + left, py + top].astype(float)
        center_global = xy + np.array([left, top])
        if abs(center_global[0] - center[0]) > width * 0.8:
            continue
        normalized = (center_global - center) / np.array([width, height])
        at_mouth = abs(normalized[0]) <= 0.6 and -0.25 <= normalized[1] <= 0.4
        if purpose == "association" and not at_mouth:
            continue
        if purpose == "approach" and not at_mouth and w > width * 0.8:
            continue
        body_geometry = cup.get("approach_body_geometry")
        full_body = body_geometry is None or not (
            area < body_geometry["minimum_area"]
            or float(area) / (w * h) < body_geometry["minimum_fill"]
            or float(w) / h > body_geometry["maximum_width_height_ratio"]
        )
        if purpose == "approach" and not at_mouth and not full_body:
            continue
        workspace = cup.get("workspace_x", [20, 280])
        if not workspace[0] <= center_global[0] <= workspace[1]:
            continue
        if initial_image is not None:
            reference_points = points - np.asarray(cup.get("reference_shift", [0, 0]))
            reference_points = np.clip(reference_points, [0, 0], [319, 239]).astype(int)
            differences = np.linalg.norm(
                image[points[:, 1].astype(int), points[:, 0].astype(int)].astype(float)
                - initial_image[reference_points[:, 1], reference_points[:, 0]].astype(float),
                axis=1,
            )
            change = float(np.median(differences))
            if change < cup.get("appearance_change_min", 12):
                continue
        else:
            change = None
        covariance = np.cov(points.T)
        eigen, vectors = np.linalg.eigh(covariance)
        axis = vectors[:, -1]
        if axis[1] < 0:
            axis = -axis
        obj = {
            "xy": center_global,
            "bbox": np.array([x + left, y + top, w, h, area]),
            "axis": axis,
            "elongation": float(np.sqrt(max(eigen[-1], 1) / max(eigen[0], 1))),
            "mean_rgb": image[points[:, 1].astype(int), points[:, 0].astype(int)].mean(0),
            "pixels": points,
            "appearance_change": change,
            "metric_body_valid": bool(full_body),
        }
        candidates.append(obj)
    candidates.sort(key=lambda obj: int(obj["bbox"][-1]), reverse=True)
    return (candidates[0] if candidates else None), candidates


def template_score(image, template, left, top, radius):
    height, width = template.shape[:2]
    x0 = max(0, left - radius)
    y0 = max(0, top - radius)
    x1 = min(320, left + width + radius)
    y1 = min(240, top + height + radius)
    region = image[y0:y1, x0:x1]
    if region.shape[0] < height or region.shape[1] < width:
        return -1.0, np.array([left, top])
    response = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, location = cv2.minMaxLoc(response)
    return float(score), np.array([x0 + location[0], y0 + location[1]])


class SceneMemory:
    def __init__(self, calibration):
        self.calibration = calibration
        self.reset()

    def reset(self):
        self.initial_image = None
        self.initial_tool = None
        self.initial_tool_shape = None
        self.source_template = None
        self.source_template_xy = None
        self.cup = None
        self.cup_template = None
        self.cup_template_xy = None
        self.cup_initial_xy = None
        self.cup_bbox = None
        self.current = None
        self.values = np.full(4, np.nan)
        self.ages = np.zeros(2, dtype=int)
        self.valid = [False, False]
        self.sources = ["missing", "missing"]
        self.last_rgb_hash = None
        self.observation_count = 0
        self.source_state = "unknown"
        self.goal_state = "unknown"
        self.cup_score = None

    def update(self, rgb, measured=None, recipient=None, stage=None, packet_id=None):
        import hashlib

        image = cv2.resize(np.asarray(rgb, dtype=np.uint8), (320, 240))
        digest = hashlib.blake2b(image.tobytes(), digest_size=12)
        if measured is not None:
            digest.update(np.asarray(measured, dtype=np.float64).tobytes())
        digest.update(repr(packet_id).encode())
        key = digest.hexdigest()
        if key == self.last_rgb_hash:
            return self.current
        self.last_rgb_hash = key
        self.observation_count += 1
        self.ages += 1
        scene = initial_scene(image)
        if self.initial_image is None or (self.initial_tool is None and scene["tool"] is not None):
            self.initial_image = image.copy()
            if scene["tool"] is not None:
                tool = scene["tool"]
                self.initial_tool = tool["xy"].copy()
                self.initial_tool_shape = tool["bbox"].copy()
                x, y, w, h, area = tool["bbox"]
                left = max(0, x - 3)
                top = max(0, y - 3)
                right = min(320, x + w + 3)
                bottom = min(240, y + h + 3)
                self.source_template = image[top:bottom, left:right].copy()
                self.source_template_xy = np.array([left, top])
            if scene["cup"] is not None and self.cup_template is None:
                self.cup = scene["cup"]
                self.cup_initial_xy = self.cup["xy"].copy()
                self.cup_bbox = self.cup["bbox"].copy()
                x, y, w, h, area = self.cup_bbox
                left = max(0, x - 3)
                top = int(y + h * 0.40)
                right = min(320, x + w + 3)
                bottom = min(240, y + h)
                self.cup_template = image[top:bottom, left:right].copy()
                self.cup_template_xy = np.array([left, top])
        self.valid = [False, False]
        self.sources = ["unknown", "historical_occluded" if self.cup is not None else "missing"]
        self.source_state = "unknown"
        self.goal_state = "unknown"
        source_score = None
        empty_fraction = None
        source_xy = None
        photometric = None
        presence_score = None
        if self.cup_template is not None:
            radius = int(self.cup_bbox[2])
            self.cup_score, location = template_score(
                image, self.cup_template, *self.cup_template_xy, radius
            )
            if self.cup_score >= self.calibration["cup_template_min"]:
                shift = location - self.cup_template_xy
                self.cup = {
                    "xy": self.cup_initial_xy + shift,
                    "bbox": self.cup_bbox.copy(),
                    "reference_shift": shift,
                    "workspace_x": self.calibration["supported_tool_x"],
                    "appearance_change_min": self.calibration["appearance_change_min"],
                    "approach_body_geometry": self.calibration.get("approach_body_geometry"),
                }
                self.cup["bbox"][:2] += shift
                self.values[2:] = self.cup["xy"]
                self.valid[1] = True
                self.sources[1] = "current_cup_body_correspondence"
                self.ages[1] = 0
        if self.source_template is not None:
            radius = int(max(5, self.initial_tool_shape[2] // 2))
            source_score, location = template_score(
                image, self.source_template, *self.source_template_xy, radius
            )
            h, w = self.source_template.shape[:2]
            patch = image[location[1] : location[1] + h, location[0] : location[0] + w]
            photometric = float(
                np.mean(np.abs(patch.astype(float) - self.source_template.astype(float)))
            )
            presence_score = (
                source_score - photometric / self.calibration["source_photometric_scale"]
            )
            hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
            empty_fraction = float(
                np.mean(
                    (hsv[:, :, 2] > self.calibration["source_empty_value_min"])
                    & (hsv[:, :, 1] < self.calibration["source_empty_saturation_max"])
                )
            )
            if presence_score >= self.calibration["source_presence_score_min"]:
                self.source_state = "present"
                source_xy = self.initial_tool + (location - self.source_template_xy)
            elif empty_fraction >= self.calibration["source_empty_fraction_min"]:
                self.source_state = "absent"
        handle = None
        candidates = []
        if self.cup is not None and self.valid[1]:
            reference = self.initial_image if self.initial_tool is not None else None
            handle, candidates = cup_handle(
                image,
                self.cup,
                initial_image=reference,
                purpose="association" if self.initial_tool is None else "approach",
            )
            if handle is not None:
                area = float(handle["bbox"][-1])
                if self.initial_tool is None and area < self.calibration["cold_goal_area_min"]:
                    handle = None
        if self.source_state == "present":
            self.values[:2] = source_xy
            self.valid[0] = True
            self.sources[0] = "current_source_template_identity"
            self.ages[0] = 0
            # A second green patch cannot replace the source-confirmed identity.
            self.goal_state = "ambiguous" if handle is not None else "absent"
        elif handle is not None and self.valid[1]:
            self.values[:2] = handle["xy"]
            self.valid[0] = True
            self.sources[0] = "current_handle_below_fingers_at_cup"
            self.ages[0] = 0
            delta = handle["xy"] - self.cup["xy"]
            normalized = delta / np.array([self.cup_bbox[2], self.cup_bbox[3]])
            lower = np.asarray(self.calibration["goal_normalized_min"])
            upper = np.asarray(self.calibration["goal_normalized_max"])
            mouth, _ = cup_handle(image, self.cup, initial_image=reference, purpose="association")
            self.goal_state = (
                "associated"
                if mouth is not None and np.all(normalized >= lower) & np.all(normalized <= upper)
                else "approaching"
                if handle["metric_body_valid"]
                else "unknown"
            )
        elif self.initial_tool is not None:
            self.sources[0] = "historical_identity_current_geometry_invalid"
            # Interaction can move the tool. An aged source anchor remains a
            # grasp reference and does not become a fresh current detection.
            if self.source_state == "absent":
                self.goal_state = "unknown"
        self.current = {
            "vector": self.values.copy(),
            "tool_current_valid": bool(self.valid[0]),
            "tool_metric_valid": bool(handle is not None and handle["metric_body_valid"]),
            "tool_coordinate_semantics": "centroid of the currently visible identified region",
            "tool_geometry_scope": "full visible body"
            if handle is not None and handle["metric_body_valid"]
            else "partial visible region, centroid insufficient for strong metric contradiction",
            "cup_current_valid": bool(self.valid[1]),
            "source_status": self.source_state,
            "goal_status": self.goal_state,
            "source_template_ncc": source_score,
            "source_empty_fraction": empty_fraction,
            "source_photometric_error": photometric,
            "source_presence_score": presence_score,
            "cup_template_ncc": self.cup_score,
            "tool_shape": None if handle is None else handle["bbox"].tolist(),
            "tool_axis": None if handle is None else handle["axis"].tolist(),
            "regional_candidates": len(candidates),
            "method": "source_template_and_regional_handle",
        }
        return self.current

    def descriptor(self, measured=None):
        if self.initial_tool is None or self.cup is None:
            return None
        return np.r_[self.initial_tool, self.cup["xy"]]

    def precision_descriptor(self):
        if (
            self.current is None
            or not self.current["tool_current_valid"]
            or not (
                self.current["tool_metric_valid"] or self.current["goal_status"] == "associated"
            )
            or self.sources[0] != "current_handle_below_fingers_at_cup"
        ):
            return None
        return self.values[:2] - self.values[2:]

    def debug(self):
        return {
            "values": [float(v) if np.isfinite(v) else None for v in self.values],
            "age_observations": self.ages.tolist(),
            "valid": self.valid.copy(),
            "source": self.sources.copy(),
            "observation_count": self.observation_count,
            "tool_initial": None if self.initial_tool is None else self.initial_tool.tolist(),
            "source_status": self.source_state,
            "goal_status": self.goal_state,
            "current_measurement": None
            if self.current is None
            else {k: v for k, v in self.current.items() if k != "vector"},
        }
