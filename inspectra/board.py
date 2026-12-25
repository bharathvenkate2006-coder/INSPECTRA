"""Overview camera: find the board, its size and its rotation, in machine mm."""
from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class BoardPose:
    """Board coordinates start at the board's top-left corner, x along the long side."""
    x: float
    y: float
    angle_deg: float
    width: float
    height: float

    def matrix(self):
        a = np.deg2rad(self.angle_deg)
        return np.array([[np.cos(a), -np.sin(a), self.x], [np.sin(a), np.cos(a), self.y]])

    def to_machine(self, pts):
        pts = np.atleast_2d(np.asarray(pts, float))
        m = self.matrix()
        return pts @ m[:, :2].T + m[:, 2]

    def to_board(self, pts):
        pts = np.atleast_2d(np.asarray(pts, float))
        m = self.matrix()
        return (pts - m[:, 2]) @ m[:, :2]


class BoardNotFound(RuntimeError):
    pass


def overview_homography(cfg):
    o = cfg["overview"]
    return cv2.getPerspectiveTransform(np.float32(o["image_points"]), np.float32(o["machine_points"]))


def find_board(image, homography, min_area_mm2=200):
    """The bed is dark and neutral, so the board is the largest bright or coloured shape."""
    blur = cv2.GaussianBlur(image, (5, 5), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    signal = cv2.max(hsv[..., 1], hsv[..., 2])
    # Compare with the bed itself, sampled along the picture border.
    border = np.concatenate([signal[:8].ravel(), signal[-8:].ravel(), signal[:, :8].ravel(), signal[:, -8:].ravel()])
    bed = float(np.median(border))
    otsu, _ = cv2.threshold(signal, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    level = max(bed + 20, min(otsu, bed + 60))
    mask = (signal > level).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, k)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise BoardNotFound("No board found on the bed")
    c = max(contours, key=cv2.contourArea)
    h, w = mask.shape
    x, y, bw, bh = cv2.boundingRect(c)
    if x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1:
        raise BoardNotFound("The board touches the edge of the overview picture; move it inside")
    mm = cv2.perspectiveTransform(c.astype(np.float32), homography)
    if cv2.contourArea(mm) < min_area_mm2:
        raise BoardNotFound("Only a very small object was found; is a board on the bed?")
    return pose_from_corners(cv2.boxPoints(cv2.minAreaRect(mm)))


def pose_from_corners(corners):
    corners = np.asarray(corners, float)
    e1, e2 = corners[1] - corners[0], corners[2] - corners[1]
    long_edge = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
    angle = np.degrees(np.arctan2(long_edge[1], long_edge[0]))
    angle = (angle + 90) % 180 - 90          # long side points right; 180 deg is solved by matching
    a = np.deg2rad(angle)
    ux, uy = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    px, py = corners @ ux, corners @ uy
    origin = ux * px.min() + uy * py.min()
    return BoardPose(origin[0], origin[1], float(angle), float(np.ptp(px)), float(np.ptp(py)))


def flip_pose(p):
    """The same rectangle, read upside down (board inserted rotated by 180 degrees)."""
    corner = p.to_machine([[p.width, p.height]])[0]
    return BoardPose(corner[0], corner[1], p.angle_deg + 180, p.width, p.height)
