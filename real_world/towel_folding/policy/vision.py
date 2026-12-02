"""Classical, fitted head-camera foreground geometry and causal feature memory."""
import cv2
import numpy as np


GEOMETRY_NAMES = ["center_x", "center_y", "width", "height", "tl_x", "tl_y", "tr_x", "tr_y", "br_x", "br_y", "bl_x", "bl_y", "area", "axis_x", "axis_y"]


def fit_color(images, method):
    seeds = []
    for image in images:
        height, width = image.shape[:2]
        patch = image[int(height * .40):int(height * .52), int(width * .41):int(width * .53)]
        seeds.append(patch.reshape(-1, 3))
    rgb = np.concatenate(seeds).astype(np.uint8).reshape(1, -1, 3)
    if method == "hsv":
        colors = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(float)
        low, q1, q3, high = np.quantile(colors, [.001, .25, .75, .999], axis=0)
        spread = np.maximum(q3 - q1, [2, 6, 5])
        lower = low - 2 * spread
        upper = high + 2 * spread
        lower[1] = max(20., lower[1])
        lower[2] = 0.
        upper[1] = 255.
        return {"method": method, "lower": lower.tolist(), "upper": upper.tolist(), "roi": [.04, .24, .96, .92]}
    colors = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(float)
    mean = np.median(colors, axis=0)
    covariance = np.cov(colors.T) + np.eye(3) * 4.
    inverse = np.linalg.inv(covariance)
    distance = np.einsum('ij,jk,ik->i', colors - mean, inverse, colors - mean)
    radius = max(float(np.quantile(distance, .999)) * 2, 16.)
    return {"method": method, "mean": mean.tolist(), "inverse": inverse.tolist(), "radius": radius, "roi": [.04, .24, .96, .92]}


def extract(image, config):
    if image is None:
        return None
    image = np.asarray(image, dtype=np.uint8)
    height, width = image.shape[:2]
    if config["method"] == "hsv":
        colors = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        mask = np.all((colors >= np.asarray(config["lower"])) & (colors <= np.asarray(config["upper"])), axis=2)
    else:
        colors = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(float)
        centered = colors - np.asarray(config["mean"])
        distance = np.einsum('...i,ij,...j->...', centered, np.asarray(config["inverse"]), centered)
        mask = distance <= config["radius"]
    x0, y0, x1, y1 = config["roi"]
    roi = np.zeros((height, width), dtype=np.uint8)
    roi[int(y0 * height):int(y1 * height), int(x0 * width):int(x1 * width)] = 1
    mask = (mask.astype(np.uint8) * roi) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return None
    component = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    component_mask = (labels == component).astype(np.uint8)
    contours, _ = cv2.findContours(component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    if area < 9:
        return None
    hull = cv2.convexHull(contour)
    hull_area = max(float(cv2.contourArea(hull)), 1.)
    rect = cv2.minAreaRect(hull)
    points = cv2.boxPoints(rect).astype(float)
    # Sort corners in image coordinates, independently of OpenCV's angle convention.
    order = np.argsort(points[:, 1])
    upper = points[order[:2]][np.argsort(points[order[:2], 0])]
    lower = points[order[2:]][np.argsort(points[order[2:], 0])]
    corners = np.stack([upper[0], upper[1], lower[1], lower[0]])
    axis = corners[1] - corners[0]
    axis /= max(np.linalg.norm(axis), 1e-9)
    center = np.mean(corners, axis=0)
    dimensions = [np.linalg.norm(corners[1] - corners[0]) / width, np.linalg.norm(corners[3] - corners[0]) / height]
    normalized = corners / [width, height]
    geometry = np.r_[center / [width, height], dimensions, normalized.ravel(), area / (width * height), axis]
    purity = float(stats[component, cv2.CC_STAT_AREA]) / max(float(np.count_nonzero(mask)), 1.)
    solidity = area / hull_area
    return {"geometry": geometry, "quality": float(purity * solidity), "purity": purity, "solidity": solidity, "pixels": int(stats[component, cv2.CC_STAT_AREA])}


class FeatureMemory:
    def __init__(self, config):
        self.config = config
        self.geometry = None
        self.initial = None
        self.age = 0
        self.confidence = 0.
        self.pending = None
        self.source = "unobserved"
        self.contradictions = 0
        self.fresh = False

    def update(self, detection):
        self.age += 1
        self.fresh = False
        if detection is None or detection["quality"] < self.config["quality_min"]:
            self.source = "historical_occluded" if self.geometry is not None else "unobserved"
            return False
        candidate = np.asarray(detection["geometry"], dtype=float)
        if candidate[12] < self.config["area_min"]:
            self.source = "historical_small_fragment" if self.geometry is not None else "unobserved"
            return False
        if self.geometry is not None:
            shift = float(np.linalg.norm(candidate[:2] - self.geometry[:2]))
            if shift > self.config["max_center_update"]:
                if self.pending is None or np.linalg.norm(candidate[:2] - self.pending[:2]) > self.config["confirmation_distance"]:
                    self.pending = candidate.copy()
                    self.source = "contradiction_pending"
                    self.contradictions += 1
                    return False
                self.source = "corroborated_new_geometry"
            else:
                self.source = "current_detection"
        else:
            self.source = "current_detection"
        self.geometry = candidate.copy()
        if self.initial is None:
            self.initial = candidate.copy()
        self.pending = None
        self.age = 0
        self.confidence = float(detection["quality"])
        self.fresh = True
        return True

    def vector(self, measured):
        xyz = np.asarray(measured)[[0, 1, 2, 8, 9, 10]]
        return np.r_[self.geometry, self.initial, xyz]

    def debug(self):
        return {"source": self.source, "age_decisions": int(self.age), "confidence": self.confidence, "fresh": self.fresh, "contradictions": self.contradictions, "geometry": None if self.geometry is None else self.geometry.tolist()}
