import rclpy
import signal
import sys
import threading

from math import pi

from PyQt5.QtCore import (Qt, QTimer)
from PyQt5.QtWidgets import (QApplication, QWidget, QLabel, QLineEdit,
                             QHBoxLayout, QVBoxLayout, QSlider)

from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from geometry_msgs.msg import Point, PointStamped, Vector3, Quaternion
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray


class Slider(QWidget):
    def __init__(self, name, val, minval, maxval, callback):
        super().__init__()

        self.min = minval
        self.max = maxval
        self.offset = (maxval + minval) / 2.0
        self.slope = (maxval - minval) / 2.0
        self.callback = callback

        label = QLabel(name)
        label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        label.setMinimumWidth(40)

        self.number = QLineEdit()
        self.number.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.number.setMinimumWidth(100)
        self.number.setStyleSheet("border: 1px solid black;")
        self.number.editingFinished.connect(self.numberCB)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(-100, 100)
        self.slider.setFocusPolicy(Qt.NoFocus)
        self.slider.setPageStep(5)
        self.slider.valueChanged.connect(self.sliderCB)

        hbox = QHBoxLayout()
        hbox.addWidget(label)
        hbox.addSpacing(10)
        hbox.addWidget(self.number)

        vbox = QVBoxLayout()
        vbox.addLayout(hbox)
        vbox.addWidget(self.slider)

        self.setLayout(vbox)
        self.set(val)

    def set(self, value):
        value = min(max(value, self.min), self.max)
        self.value = value
        self.percent = int(100.0 * (value - self.offset) / self.slope)
        self.number.setText("%6.3f" % self.value)
        self.slider.setValue(self.percent)

    def get(self):
        return self.value

    def numberCB(self):
        try:
            self.set(float(self.number.text()))
            self.callback(self.value)
        except:
            pass

    def sliderCB(self, percent):
        if not percent == self.percent:
            self.set(self.offset + self.slope * 0.01 * float(percent))
            self.callback(self.value)


class GUI_xyz(QWidget):
    def __init__(self, callback):
        super().__init__()

        value = [0.5, 0.5, 0.5]
        lower = [-1.5, -1.5, -0.5]
        upper = [1.5, 1.5, 2.0]
        name = ['X', 'Y', 'Z']

        self.value = value
        self.callback = callback

        self.s = [Slider(name[i], value[i], lower[i], upper[i],
                         lambda x, ch=i: self.CB(ch, x)) for i in range(3)]

        vbox = QVBoxLayout()
        vbox.addWidget(self.s[0])
        vbox.addWidget(self.s[1])
        vbox.addWidget(self.s[2])
        self.setLayout(vbox)

        self.show()

    def kill(self, signum, frame):
        self.close()

    def set(self, value):
        self.value = value
        for i in range(3):
            self.s[i].set(value[i])

    def get(self):
        return self.value

    def CB(self, ch, val):
        self.value[ch] = val
        self.callback(self.value)


class PointPublisherNode(Node):
    def __init__(self, name, rate):
        super().__init__(name)

        quality = QoSProfile(
            durability=DurabilityPolicy.TRANSIENT_LOCAL, depth=1)
        self.pub_mark = self.create_publisher(
            MarkerArray, '/visualization_marker_array', quality)
        self.pub_point = self.create_publisher(
            PointStamped, '/target_point', quality)

        self.publishrate = rate
        self.publishing = False

        self.p = Point()

        self.pointmsg = PointStamped()
        self.pointmsg.header.frame_id = "base"
        self.pointmsg.point = self.p

        self.markermsg = Marker()
        self.markermsg.header.frame_id = "base"
        self.markermsg.action = Marker.ADD
        self.markermsg.ns = "target"
        self.markermsg.id = 1
        self.markermsg.type = Marker.SPHERE
        self.markermsg.pose.orientation = Quaternion()
        self.markermsg.pose.position = self.p
        self.markermsg.scale = Vector3(x=0.1, y=0.1, z=0.1)
        self.markermsg.color = ColorRGBA(r=0.7294, g=0.9725, b=0.9725, a=0.76)

        self.markerarraymsg = MarkerArray(markers=[self.markermsg])

    def run(self):
        app = QApplication(sys.argv)
        app.setApplicationDisplayName("Target Point Publisher")

        timer = QTimer()
        timer.start(500)
        timer.timeout.connect(lambda: None)

        gui = GUI_xyz(self.CB)
        signal.signal(signal.SIGINT, gui.kill)

        self.CB(gui.get())

        self.publishing = True
        thread = threading.Thread(target=self.publisherthread)
        thread.start()

        self.get_logger().info("GUI starting...")
        app.exec_()
        self.get_logger().info("GUI ended.")

        self.publishing = False
        thread.join()

    def publisherthread(self):
        rate = self.publishrate
        timer = self.create_timer(1 / float(rate), self.publish)
        dt = timer.timer_period_ns * 1e-9
        self.get_logger().info(
            "Publishing with dt of %f seconds (%fHz)" % (dt, rate))

        while self.publishing:
            rclpy.spin_once(self)

        timer.destroy()
        self.get_logger().info("Stopped publishing")

    def publish(self):
        stamp = self.get_clock().now().to_msg()
        self.markermsg.header.stamp = stamp
        self.pointmsg.header.stamp = stamp
        self.pub_mark.publish(self.markerarraymsg)
        self.pub_point.publish(self.pointmsg)

    def CB(self, v):
        self.p.x = v[0]
        self.p.y = v[1]
        self.p.z = v[2]


def main(args=None):
    rclpy.init(args=args)
    node = PointPublisherNode('point', 10)

    node.run()

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
