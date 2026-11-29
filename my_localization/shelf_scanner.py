"""Read QR shelf labels from camera images. numpy + OpenCV, no ROS."""
import numpy as np


def _transforms(gray):
    """Original image plus mirrored versions (texture orientation in a
    simulator can be flipped; real QR codes are never mirrored)."""
    yield gray
    yield gray[:, ::-1]
    yield gray[::-1, :]
    yield gray[::-1, ::-1]


def decode_label(rgb):
    """Return the QR payload in an HxWx3 (or HxW) uint8 image, or None."""
    import cv2
    img = np.ascontiguousarray(rgb)
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    if float(gray.std()) < 8.0:               # blank wall / sensor noise only
        return None
    for g in _transforms(gray):
        g = np.ascontiguousarray(g)
        for scale in (1.0, 1.6):
            h = g if scale == 1.0 else cv2.resize(
                g, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            try:
                # a fresh detector per attempt: reusing one crashed some
                # OpenCV builds after failed detections
                data, _, _ = cv2.QRCodeDetector().detectAndDecode(h)
            except cv2.error:
                continue
            if data:
                return data
    return None


def image_from_msg(msg):
    """sensor_msgs/Image (rgb8) -> HxWx3 uint8 array."""
    arr = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    return arr.reshape(msg.height, msg.width, -1)[:, :, :3]
