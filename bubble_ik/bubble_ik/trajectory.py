'''trajectory.py

   Dual-arm bubble popping trajectory.

   For each new bubble:
     1. BaxterDualIK.solve() --> Contact angles + posture
     2. Waypoints at radii (r + standoff, r, r - squeeze) with same angles
     3. Quintic joint-space splines:
        home --> pre --> contact --> squeeze --> pre --> home

'''

import os
import numpy as np
import rclpy
import tf2_ros
from math import pi, sin, cos, acos, atan2, sqrt, fmod, exp

from asyncio            import Future
from rclpy.node         import Node
from geometry_msgs.msg  import PoseStamped, TwistStamped
from geometry_msgs.msg  import TransformStamped
from sensor_msgs.msg    import JointState
from std_msgs.msg       import Header, Float64, String

from visualization_msgs.msg import Marker, MarkerArray
from ament_index_python.packages import get_package_share_directory

from .dual_ik import BaxterDualIK
from .TrajectoryUtils import *
from .TransformHelpers import *
from .KinematicChain import KinematicChain
from .bubble import G_BUBBLE

Q_INITIAL = np.array([0.0, -0.5, 0.0, 0.8, 0.0, 0.4, 0.0]) # per arm
STANDOFF = 0.03 # pre-contact distance
SQUEEZE = 0.03

T_APPROACH_MIN = 1.0
T_CONTACT = 1.0
T_HOLD = 0.2
T_SQUEEZE = 0.4
T_RETREAT = 1.5
T_REACT = T_APPROACH_MIN + T_CONTACT

SEC_GAIN = 2.0

class TrajectoryNode(Node):
    def __init__(self, name, future):
        super().__init__(name)
        self.future = future

        urdf_path = os.path.join(
            get_package_share_directory('baxter_description'),
            'urdf', 'baxter.urdf')
        self.dual = BaxterDualIK(urdf_path)
        
        self.jointnames = [f"{side}_{n}" for side in ("left", "right") for n in self.dual.ik.JOINTS]
        self.head_pan_joint = ['head_pan']
        self.head_pan_joint_position = [0.0]

        # Set up the kinematic chain object.
        self.left_chain = KinematicChain(self, 'base', 'left_gripper', self.jointnames[:7])
        self.right_chain = KinematicChain(self, 'base', 'right_gripper', self.jointnames[7:14])

        # Initial joint positions for both arms
        self.q0 = np.concatenate((Q_INITIAL, Q_INITIAL))
        (self.p0L, _, _, _) = self.left_chain.fkin(self.q0[:7])
        (self.p0R, _, _, _) = self.right_chain.fkin(self.q0[7:14])

        # Initialize joint command position and task error
        self.lam = 20
        self.gamma = 0.01
        self.qc = self.q0.copy()
        self.qs = self.q0.copy()
        self.e = np.zeros(6)

        # Bubble plan
        self.center = None # last bubble center
        self.radius = None # last bubble radius
        self.solve_pending = False
        self.caught = True
        self.popped = True
        self.t0 = None # start time of current pop

        # Setup the logistics of the node
        self.pubjoint = self.create_publisher(JointState, '/joint_states', 10)
        self.pubevent = self.create_publisher(String, '/bubble_event', 10)
        self.pubpose  = self.create_publisher(PoseStamped, '/pose', 10)
        self.pubtwist = self.create_publisher(TwistStamped, '/twist', 10)
        self.pubcond = self.create_publisher(Float64, '/condition', 10)
        self.tfbroad  = tf2_ros.TransformBroadcaster(self)
        self.create_subscription(MarkerArray, '/visualization_marker_array', self.bubble_callback, 10)

        self.get_logger().info("Waiting for a /joint_states subscriber...")
        while(not self.count_subscribers('/joint_states')):
            pass

        self.dt = 0.01 # 100 Hz
        self.t = -self.dt # Seconds since start
        self.now = self.get_clock().now() # ROS time since 1970
        self.timer = self.create_timer(self.dt, self.update)
        self.get_logger().info("Running with dt of %f seconds (%fHz)" % (self.dt, 1/self.dt))

    def shutdown(self):
        # Destroy the timer, then shut down the node.
        self.timer.destroy()
        self.destroy_node()

    # Bubble input - receive bubble info and solve IK
    def bubble_callback(self, msg):
        sphere = next((m for m in msg.markers if m.type == Marker.SPHERE and m.ns == 'target' and m.action == Marker.ADD), None)

        if sphere is None:
            return

        center = np.array([sphere.pose.position.x, sphere.pose.position.y, sphere.pose.position.z])
        
        radius = float(sphere.scale.x) / 2.0

        if self.t0 is not None or self.solve_pending:
            return
        
        if (self.center is not None and np.allclose(center, self.center, atol=1e-5) and abs(radius - self.radius) < 1e-5):
            return

        self.center, self.radius = center.copy(), radius
        self.solve_pending = True
        self.get_logger().info(f"New bubble c={np.round(center, 3)}, r={radius:.3f}")

    def update(self):
        self.t   = self.t   + self.dt
        self.now = self.now + rclpy.time.Duration(seconds=self.dt)

        if self.solve_pending:
            self.solve_pending = False
            spawn_height = self.center[2]

            h_lower = 0.0
            h_upper = max(spawn_height - 0.5 * G_BUBBLE * T_REACT**2, h_lower)

            best = self.dual.solve(self.center, self.radius, self.qc[:7], self.qc[7:14], h_lower=h_lower, h_upper=h_upper)

            if best is None:
                self.get_logger().warn("No valid dual-arm solution for this bubble")
                self.pubevent.publish(String(data='pop'))

            else:
                fall = spawn_height - best['bubble_height']
                self.tcontact = max(sqrt(2.0 * fall / G_BUBBLE), T_REACT)

                cpop = best['center_pop']
                nL = (best['target_left']  - cpop) / self.radius
                nR = (best['target_right'] - cpop) / self.radius
                rpop = max(self.radius - SQUEEZE, 0.01)

                self.pL_pre = cpop + (self.radius + STANDOFF) * nL
                self.pR_pre = cpop + (self.radius + STANDOFF) * nR
                self.pL_contact = best['target_left']
                self.pR_contact = best['target_right']
                self.pL_pop = cpop + rpop * nL
                self.pR_pop = cpop + rpop * nR
                self.qs = best['q']
                #save position
                (self.pL_start, _, _, _) = self.left_chain.fkin(self.qc[:7])
                (self.pR_start, _, _, _) = self.right_chain.fkin(self.qc[7:14])
                self.qs_start = self.qc.copy()

                self.pubevent.publish(String(data='spawn'))
                self.caught = False
                self.popped = False
                self.t0 = self.t
                self.get_logger().info(
                    f"Pop after falling {fall:.3f} m at t = {self.tcontact:.2f} s\n"
                    f"Popped at z = {best['bubble_height']}"
                    f"cost {best['cost_before']:.2f} -> {best['cost']:.2f}")

        if self.t0 is None:
            (s, sdot) = (0.0, 0.0)
            (pL_start, _, _, _) = self.left_chain.fkin(self.qc[:7])
            (pR_start, _, _, _) = self.right_chain.fkin(self.qc[7:14])
            (pLa, pLb, pRa, pRb) = (pL_start, pL_start, pR_start, pR_start)
            qs = self.qc
        
        else:
            t = self.t - self.t0
            t2 = self.tcontact
            t1 = t2 - T_CONTACT
            t3 = t2 + T_HOLD
            t4 = t3 + T_SQUEEZE
            t5 = t4 + T_RETREAT

            if t < t1: # start position --> pre-contact
                (s, sdot) = goto5(t, t1, 0.0, 1.0)
                (pLa, pLb, pRa, pRb) = (self.pL_start, self.pL_pre, self.pR_start, self.pR_pre)
                qs = self.qs

            elif t < t2: # pre-contact --> contact
                (s, sdot) = goto5(t - t1, T_CONTACT, 0.0, 1.0)
                (pLa, pLb, pRa, pRb) = (self.pL_pre, self.pL_contact, self.pR_pre, self.pR_contact)
                qs = self.qs


            elif t < t3: # Hold before squeeze to pop; catch
                if not self.caught:
                    self.pubevent.publish(String(data='catch'))
                    self.caught = True
                (s, sdot) = (0.0, 0.0)
                (pLa, pLb, pRa, pRb) = (self.pL_contact, self.pL_contact, self.pR_contact, self.pR_contact)
                qs = self.qs

            elif t < t4: # Squeeze
                (s, sdot) = goto5(t - t3, T_SQUEEZE, 0.0, 1.0)
                (pLa, pLb, pRa, pRb) = (self.pL_contact, self.pL_pop, self.pR_contact, self.pR_pop)
                qs = self.qs

            elif t < t5: # Un-squeeze
                if not self.popped:
                    self.pubevent.publish(String(data='pop'))
                    self.popped = True
                (s, sdot) = goto5(t - t4, T_RETREAT, 0.0, 1.0)
                (pLa, pLb, pRa, pRb) = (self.pL_pop, self.pL_pre, self.pR_pop, self.pR_pre)
                qs = self.qs

            else: # done, wait for next
                (s, sdot) = (0.0, 0.0)
                (pLa, pLb, pRa, pRb) = (self.pL_pre, self.pL_pre, self.pR_pre, self.pR_pre)
                qs = self.qs
                self.t0 = None
                self.get_logger().info("Waiting for next bubble...")

        pdL = pLa + (pLb - pLa) * s
        vdL =       (pLb - pLa) * sdot
        pdR = pRa + (pRb - pRa) * s
        vdR =       (pRb - pRa) * sdot

        # Fetch last cycle's joint command and task error.
        qclast = self.qc
        elast = self.e

        # Compute the desired and the reference velocity.
        xdotd = np.concatenate((vdL, vdR))
        xdotr = xdotd + self.lam * elast

        # Compute Jacobian inverse and joint command velocity.
        (_, _, JvL, _) = self.left_chain.fkin(qclast[:7])
        (_, _, JvR, _) = self.right_chain.fkin(qclast[7:])
        J = np.zeros((6, 14))
        J[0:3, 0:7]  = JvL
        J[3:6, 7:14] = JvR
        Jinv = J.T @ np.linalg.inv(J @ J.T + self.gamma**2 * np.eye(6))

        qsdot = SEC_GAIN * (qs - qclast)
        qcdot = Jinv @ xdotr + (np.eye(14) - Jinv @ J) @ qsdot

        # Integrate the joint command position.
        qc = qclast + self.dt * qcdot
        # qc = np.clip(qclast + self.dt * qcdot, self.dual.limits[:, 0], self.dual.limits[:, 1])

        # Apply forward kinematics to find task commands.
        (pcL, _, _, _) = self.left_chain.fkin(qc[:7])
        (pcR, _, _, _) = self.right_chain.fkin(qc[7:14])

        # Compute task error for next cycle.
        e = np.concatenate((ep(pdL, pcL), ep(pdR, pcR)))

        # Compute condition number of the Jacobian.
        condition = np.linalg.cond(J)

        # Store the joint command position and task error.
        self.qc = qc
        self.e = e

        # Publish data.
        header=Header(stamp=self.now.to_msg(), frame_id='base')
        self.pubjoint.publish(JointState(
            header=header,
            name=self.jointnames + self.head_pan_joint,
            position=qc.tolist() + self.head_pan_joint_position,
            velocity=qcdot.tolist() + [0.0]))
        self.pubpose.publish(PoseStamped(
            header=header,
            pose=Pose_from_Rp(Reye(),pdL)))
        self.pubtwist.publish(TwistStamped(
            header=header,
            twist=Twist_from_vw(vdL,vzero())))
        self.pubcond.publish(Float64(data=condition))
        self.tfbroad.sendTransform(TransformStamped(
            header=header,
            child_frame_id='desired_left',
            transform=Transform_from_Rp(Reye(),pdL)))
        self.tfbroad.sendTransform(TransformStamped(
                    header=header,
                    child_frame_id='desired_right',
                    transform=Transform_from_Rp(Reye(),pdR)))

def main(args=None):
    rclpy.init(args=args)
    future = Future()

    trajectory = TrajectoryNode('trajectory', future)
    rclpy.spin_until_future_complete(trajectory, future)

    if future.done():
        trajectory.get_logger().info("Stopping: " + future.result())
    else:
        trajectory.get_logger().info("Stopping: Interrupted")

    # Shutdown the node and ROS.
    trajectory.shutdown()
    rclpy.shutdown()

if __name__ == '__main__':
    main()