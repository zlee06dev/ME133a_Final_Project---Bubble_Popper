import sys, csv, argparse

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from geometry_msgs.msg import Point, Vector3, Quaternion
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

GREEN = ColorRGBA(r=0.2, g=0.8, b=0.3, a=0.6)
RED = ColorRGBA(r=0.9, g=0.2, b=0.2, a=0.6)


def load_csv(path):
    results = []
    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            x = float(row['x'])
            y = float(row['y'])
            z = float(row['z'])
            radius = float(row['radius'])
            success = row['success'].strip().lower() == 'true'
            results.append((x, y, z, radius, success))
    return results


def build_markers(results):
    markers = []
    for i, (x, y, z, radius, success) in enumerate(results):
        m = Marker()
        m.header.frame_id = "base"
        m.ns = "grid"
        m.id = i
        m.type = Marker.SPHERE
        m.action = Marker.ADD
        m.pose.position = Point(x=x, y=y, z=z)
        m.pose.orientation = Quaternion(w=1.0)
        s = radius * 2
        m.scale = Vector3(x=s, y=s, z=s)
        m.color = GREEN if success else RED
        markers.append(m)
    return MarkerArray(markers=markers)


class GridNode(Node):
    def __init__(self, marker_array):
        super().__init__('show_grid')
        quality = QoSProfile(durability=DurabilityPolicy.TRANSIENT_LOCAL, depth=1)
        self.pub = self.create_publisher(MarkerArray, '/visualization_marker_array', quality)
        self.msg = marker_array
        self.create_timer(1.0, self.publish)

        ok = sum(1 for m in marker_array.markers
                 if m.color.g > m.color.r)
        total = len(marker_array.markers)
        self.get_logger().info(
            f"Publishing {total} grid markers ({ok} green, {total - ok} red)")

    def publish(self):
        stamp = self.get_clock().now().to_msg()
        for m in self.msg.markers:
            m.header.stamp = stamp
        self.pub.publish(self.msg)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('csv', help='CSV file from test_configs.py --csv')
    args = parser.parse_args()

    results = load_csv(args.csv)
    print(f"Loaded {len(results)} entries from {args.csv}")
    marker_array = build_markers(results)

    rclpy.init()
    node = GridNode(marker_array)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
