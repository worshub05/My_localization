#!/usr/bin/env python3
"""Save the mission as a video: chase camera, with overview and arm insets.

Started by scripts/record_mission.sh. Frames follow simulated time, so the
video plays at SPEED times real robot speed however slow the computer is.
"""
import os
import re
import signal
import time

import cv2
import numpy as np
import rclpy
from rcl_interfaces.msg import Log
from rclpy.node import Node
from sensor_msgs.msg import Image

SPEED = 3                       # cameras run at 10 Hz, video at 30 fps
W, H = 1280, 720
OUT = os.path.join(os.path.dirname(__file__), '..', 'results', 'video')
FONT = cv2.FONT_HERSHEY_SIMPLEX


def caption(text):
    """A log line from audit_node -> a short caption, or None to ignore it."""
    m = re.match(r'Arrived at \S+ scanning (.*)', text)
    if m:
        return f'Scanning shelf {m.group(1)}'
    m = re.match(r'(\S+): read .* -> (\w+)', text)
    if m:
        verdict = {'OK': 'correct', 'WRONG_ITEM': 'WRONG ITEM',
                   'NO_LABEL': 'MISSING LABEL'}.get(m.group(2), m.group(2))
        return f'{m.group(1)}: {verdict}'
    m = re.match(r'Delivery: finished: .*placed=True placement error ([\d.]+)', text)
    if m:
        return f'Parcel delivered, {1000 * float(m.group(1)):.0f} mm from target'
    for start, short in (('Delivery: going to fetch', 'Fetching a parcel'),
                         ('Delivery: camera found', 'Arm camera located the parcel'),
                         ('Delivery: gripper joint attached', 'Parcel picked up'),
                         ('Delivery: before release', 'Placing at the packing station')):
        if text.startswith(start):
            return short
    m = re.match(r'Audit complete in \d+ s: (.*)', text)
    if m:
        return f'Mission complete: {m.group(1)}'
    return None


def label(img, text, x, y, scale=0.8):
    """White text on a dark box; (x, y) is the left end of the baseline."""
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, 2)
    cv2.rectangle(img, (x - 8, y - th - 10), (x + tw + 8, y + 10), (25, 25, 25), -1)
    cv2.putText(img, text, (x, y), FONT, scale, (255, 255, 255), 2, cv2.LINE_AA)


def inset(frame, img, x, y, w, h, title):
    if img is None:
        return
    frame[y:y + h, x:x + w] = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    cv2.rectangle(frame, (x, y), (x + w - 1, y + h - 1), (255, 255, 255), 2)
    label(frame, title, x + 10, y + 24, 0.5)


def compose(chase, overview, arm, text, found):
    frame = cv2.resize(chase, (W, H))
    inset(frame, overview, W - 400, 16, 384, 216, 'Overview')
    inset(frame, arm, W - 304, H - 232, 288, 216, 'Arm camera')
    label(frame, 'Warehouse mobile manipulator  |  ROS 2 + Gazebo', 20, 40)
    label(frame, f'Discrepancies flagged: {found}', 20, 80, 0.6)
    label(frame, f'{SPEED}x speed', 20, 116, 0.6)
    if text:
        label(frame, text, 20, H - 30, 0.9)
    return frame


def to_bgr(msg):
    a = np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.width, 3)
    return a[:, :, ::-1].copy() if msg.encoding == 'rgb8' else a.copy()


class Recorder(Node):

    def __init__(self):
        super().__init__('video_recorder')
        os.makedirs(OUT, exist_ok=True)
        self.path = os.path.join(OUT, 'mission_raw.mp4')
        self.video = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*'mp4v'),
                                     30, (W, H))
        self.overview = self.arm = self.last = None
        self.text = 'Shelf audit starting'
        self.flagged = set()
        self.stamp = None
        self.frames = 0
        self.seen = time.time()
        self.done = False
        self.create_subscription(Image, '/overview/image', self.on_overview, 5)
        self.create_subscription(Image, '/ee_camera/image', self.on_arm, 5)
        self.create_subscription(Image, '/chase/image', self.on_chase, 50)
        self.create_subscription(Log, '/rosout', self.on_log, 200)

    def on_overview(self, msg):
        self.overview = to_bgr(msg)

    def on_arm(self, msg):
        self.arm = to_bgr(msg)

    def on_log(self, msg):
        if msg.name != 'audit_node':
            return
        m = re.match(r'(\S+): read .* -> (WRONG_ITEM|NO_LABEL)', msg.msg)
        if m:
            self.flagged.add(m.group(1))
        self.text = caption(msg.msg) or self.text
        if msg.msg.startswith(('Audit complete', 'Audit stopped')):
            self.done = True

    def on_chase(self, msg):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        repeat = 1 if self.stamp is None else max(1, min(50, round((t - self.stamp) * 10)))
        self.stamp, self.seen = t, time.time()
        self.last = compose(to_bgr(msg), self.overview, self.arm, self.text,
                            len(self.flagged))
        for _ in range(repeat):              # dropped frames keep the speed even
            self.video.write(self.last)
        self.frames += repeat

    def close(self):
        if self.last is not None:
            end = self.last.copy()
            label(end, self.text, 20, H - 30, 0.9)
            for _ in range(90):              # hold the result for 3 s
                self.video.write(end)
        self.video.release()
        print(f'Video: {self.frames / 30:.0f} s, {os.path.normpath(self.path)}')


def main():
    stop = []
    rclpy.init()
    node = Recorder()
    signal.signal(signal.SIGTERM, lambda *a: stop.append(1))
    try:
        while not (stop or node.done):
            rclpy.spin_once(node, timeout_sec=0.5)
            if node.last is not None and time.time() - node.seen > 60:
                break
        for _ in range(5):
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.close()


if __name__ == '__main__':
    main()
