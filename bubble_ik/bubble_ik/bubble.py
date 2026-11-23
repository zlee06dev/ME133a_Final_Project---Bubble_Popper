"""bubble.py

    *Reworked point_publisher class
    
    Publishes a point @ randomized (x, y, z) position at randomized scale
    
    This generates:
        Point message (PointStamped)
            header:
                stamp (timestamp)
                frame_id (coord frame)
            point:
                x, y, z

        Visualization marker array (MarkerArray)
"""

import rclpy
import numpy as np

from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from geometry_msgs.msg import Point, PointStamped, Vector3, Quaternion
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

X_RANGE = (0.3, 1.0)
Y_RANGE = (-0.5, 0.5)
Z_RANGE = (0.0, 0.8)
SCALE_RANGE = (0.1, 0.20)

class BubbleNode(Node):
    def __init__(self):
        super().__init__('bubble')

        quality = QoSProfile(
            durability=DurabilityPolicy.TRANSIENT_LOCAL, depth=1)
        self.pub_mark = self.create_publisher(
            MarkerArray, '/visualization_marker_array', quality)
        self.pub_point = self.create_publisher(
            PointStamped, '/target_point', quality)

        self.rng = np.random.default_rng()
        self.p = Point()
        self.scale = 1.0
        self.randomize()

        self.pointmsg = PointStamped()
        self.pointmsg.header.frame_id = "base"
        self.pointmsg.point = self.p

        self.markermsg = Marker()
        self.markermsg.header.frame_id = "base"
        self.markermsg.action = Marker.ADD
        self.markermsg.ns = "target"
        self.markermsg.id = 1
        self.markermsg.type = Marker.SPHERE
        self.markermsg.pose.orientation = Quaternion(w=1.0)
        self.markermsg.pose.position = self.p
        self.markermsg.scale = Vector3(x=self.scale, y=self.scale, z=self.scale)
        self.markermsg.color = ColorRGBA(r=0.7294, g=0.9725, b=0.9725, a=0.76)

        self.markerarraymsg = MarkerArray(markers=[self.markermsg])

        self.timer = self.create_timer(0.1, self.publish)

        self.get_logger().info(
            f"Bubble at ({self.p.x:.3f}, {self.p.y:.3f}, {self.p.z:.3f}), size: {self.scale:.3f}")

    def randomize(self):
        self.p.x = float(self.rng.uniform(*X_RANGE))
        self.p.y = float(self.rng.uniform(*Y_RANGE))
        self.p.z = float(self.rng.uniform(*Z_RANGE))
        self.scale = float(self.rng.uniform(*SCALE_RANGE))


    def publish(self):
        stamp = self.get_clock().now().to_msg()
        self.markermsg.header.stamp = stamp
        self.pointmsg.header.stamp = stamp
        self.pub_mark.publish(self.markerarraymsg)
        self.pub_point.publish(self.pointmsg)


def main(args=None):
    rclpy.init(args=args)
    node = BubbleNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == "__main__":
    main()
