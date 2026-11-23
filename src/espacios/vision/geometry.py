"""ROI rectification, optional lens undistortion and camera-displacement check.

Hito 2, section 3.1: each seat is a region seeded once by its four vertices and
rectified geometrically before extracting descriptors, so seats seen with
different perspective give comparable crops.
"""
from __future__ import annotations

from typing import Optional, Sequence

import cv2
import numpy as np


class Undistorter:
    """Applies a one-time chessboard calibration (optional; useful for wide lenses)."""

    def __init__(self, camera_matrix, dist_coeffs, size: Sequence[int]):
        K = np.asarray(camera_matrix, dtype=np.float64)
        D = np.asarray(dist_coeffs, dtype=np.float64)
        w, h = int(size[0]), int(size[1])
        self.map1, self.map2 = cv2.initUndistortRectifyMap(K, D, None, K, (w, h), cv2.CV_16SC2)

    def __call__(self, img: np.ndarray) -> np.ndarray:
        return cv2.remap(img, self.map1, self.map2, cv2.INTER_LINEAR)


class SeatGeometry:
    def __init__(self, vertices: Sequence[Sequence[float]], out_size: Sequence[int]):
        self.vertices = np.asarray(vertices, dtype=np.float32)
        self.w, self.h = int(out_size[0]), int(out_size[1])
        dst = np.array([[0, 0], [self.w - 1, 0], [self.w - 1, self.h - 1], [0, self.h - 1]],
                       dtype=np.float32)
        self.M = cv2.getPerspectiveTransform(self.vertices, dst)

    def rectify(self, img: np.ndarray) -> np.ndarray:
        return cv2.warpPerspective(img, self.M, (self.w, self.h), flags=cv2.INTER_AREA)

    def polygon(self) -> np.ndarray:
        return self.vertices.astype(np.int32).reshape(-1, 1, 2)


class DisplacementChecker:
    """Has the camera moved since calibration? (Hito 2, sections 10.1 and 11.4).

    ORB features of the reference frame are matched against the current frame and a
    similarity transform is fitted with RANSAC; the result is the largest
    displacement of the four image corners under that transform. People moving
    inside the scene are outliers for RANSAC, and unlike phase correlation the
    estimate is not fooled by periodic floors (tiles), where a shift of one tile
    period looks identical. Few inliers => the check is inconclusive (None).
    """

    def __init__(self, reference_bgr: np.ndarray, work_width: int = 480, n_features: int = 1500,
                 min_inliers: int = 25):
        self.scale = work_width / reference_bgr.shape[1]
        self.size = (work_width, int(round(reference_bgr.shape[0] * self.scale)))
        self.orb = cv2.ORB_create(nfeatures=n_features)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.min_inliers = int(min_inliers)
        ref = self._prep(reference_bgr)
        self.kp_ref, self.des_ref = self.orb.detectAndCompute(ref, None)
        w, h = self.size
        self.corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
        self.last_inliers = 0

    def _prep(self, img: np.ndarray) -> np.ndarray:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        return cv2.resize(g, self.size, interpolation=cv2.INTER_AREA)

    def shift_px(self, img: np.ndarray):
        """Largest corner displacement in ORIGINAL pixels, or None if inconclusive."""
        if self.des_ref is None or len(self.kp_ref) < self.min_inliers:
            return None
        kp, des = self.orb.detectAndCompute(self._prep(img), None)
        if des is None or len(kp) < self.min_inliers:
            return None
        matches = self.matcher.match(self.des_ref, des)
        if len(matches) < self.min_inliers:
            return None
        src = np.float32([self.kp_ref[m.queryIdx].pt for m in matches])
        dst = np.float32([kp[m.trainIdx].pt for m in matches])
        M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        self.last_inliers = int(inl.sum()) if inl is not None else 0
        if M is None or self.last_inliers < self.min_inliers:
            return None
        moved = self.corners @ M[:, :2].T + M[:, 2]
        return float(np.max(np.linalg.norm(moved - self.corners, axis=1)) / self.scale)
