"""Camera-based marker sensor: reads ArUco tags in the front camera image.

Replaces marker_sensor_node when the launch argument markers:=camera is
used. It publishes the same message, so the particle filter is unchanged:

    /landmark_obs  std_msgs/Float64MultiArray  [id, range, bearing, ...]

The true pose is not used at all; range and bearing come only from the
image (planar PnP on the tag corners, tag size known).
"""
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Float64MultiArray

from my_localization import fiducials as fid
from my_localization import manipulator as mp
from my_localization.shelf_scanner import image_from_msg
from my_localization.warehouse import MARKERS


class FiducialDetectorNode(Node):

    def __init__(self):
        super().__init__('fiducial_detector_node')
        self.declare_parameter('hfov', mp.FRONT_CAMERA_HFOV)
        self.declare_parameter('max_range', 5.0)
        p = lambda n: self.get_parameter(n).value  # noqa: E731
        self.hfov = p('hfov')
        self.max_range = p('max_range')
        self.detector = fid.make_detector()
        self.K = None
        self.frames = 0
        self.tags_seen = 0
        self.pub = self.create_publisher(Float64MultiArray, 'landmark_obs', 10)
        self.create_subscription(Image, 'front_rgbd/image', self.on_image,
                                 qos_profile_sensor_data)
        self.create_timer(10.0, self.report)

    def on_image(self, msg):
        rgb = image_from_msg(msg)
        if self.K is None:
            self.K = fid.camera_matrix(msg.width, msg.height, self.hfov)
        obs = fid.observations(rgb, self.detector, self.K,
                               mp.FRONT_CAMERA_XYZ, mp.FRONT_CAMERA_PITCH,
                               n_tags=len(MARKERS), max_range=self.max_range)
        out = Float64MultiArray()
        out.data = [float(v) for o in obs for v in o]
        self.pub.publish(out)
        self.frames += 1
        self.tags_seen += len(obs)

    def report(self):
        if self.frames:
            self.get_logger().info(
                f'{self.tags_seen / self.frames:.2f} tags per frame over '
                f'{self.frames} frames')


def main(args=None):
    rclpy.init(args=args)
    node = FiducialDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
