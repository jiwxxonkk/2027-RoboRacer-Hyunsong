#!/usr/bin/env python3

import math

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy, qos_profile_sensor_data
from geometry_msgs.msg import PoseWithCovarianceStamped
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener
from cartographer_ros_msgs.srv import FinishTrajectory, StartTrajectory


class SetInitialPose(Node):
    def __init__(self):
        super().__init__('set_initial_pose_node')

        # Declare and get parameters
        self.declare_parameter('config_dir', '')
        self.declare_parameter('config_base', 'localization_2d.lua')

        self.config_dir = self.get_parameter('config_dir').value
        self.config_base = self.get_parameter('config_base').value

        self.get_logger().info(f'Config directory: {self.config_dir}')
        self.get_logger().info(f'Config basename: {self.config_base}')

        # Scan refinement of the clicked pose ('' = off, use the click as is)
        self.declare_parameter('pbstream', '')
        self.refiner = None
        self.laser_offset = None  # (x, y, yaw) of the laser in base_link, looked up once
        self.scan_sub = self.scan_timeout = None  # only alive while a click waits for a scan
        if self.get_parameter('pbstream').value:
            self._load_refiner(self.get_parameter('pbstream').value)

        # Create service clients for Cartographer
        self.finish_trajectory_client = self.create_client(
            FinishTrajectory, '/finish_trajectory')
        self.start_trajectory_client = self.create_client(
            StartTrajectory, '/start_trajectory')

        # Wait for services to be available
        self.get_logger().info('Waiting for Cartographer services...')
        self.finish_trajectory_client.wait_for_service(timeout_sec=5.0)
        self.start_trajectory_client.wait_for_service(timeout_sec=5.0)
        self.get_logger().info('Cartographer services available!')

        # Subscribe to initial pose from RViz. RViz's "2D Pose Estimate" tool
        # publishes /initialpose as BEST_EFFORT; a RELIABLE subscriber (the default
        # you get by passing depth=10) is QoS-incompatible and receives NOTHING
        # ("incompatible QoS ... No messages will be received ... RELIABILITY"), so
        # clicking the tool never fires the callback. A BEST_EFFORT subscriber
        # accepts a best-effort OR a reliable publisher, so it works either way.
        initialpose_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10)
        self.subscription = self.create_subscription(
            PoseWithCovarianceStamped,
            '/initialpose',
            self.initial_pose_callback,
            initialpose_qos)

        # 0 is the one we saved during mapping, so in localization we start trajectory 1
        self.trajectory_num = 1

        self.get_logger().info("Click the '2D Pose Estimate' button in RViz to set the robot's pose...")

    def _load_refiner(self, pbstream):
        try:
            from pose_refiner import PoseRefiner, load_raw_map
            self.refiner = PoseRefiner(*load_raw_map(pbstream))
        except Exception as e:  # never block localization because of this helper
            self.get_logger().warn(f'Pose refinement off, using clicks as they are: {e}')
            return
        # needed until the first click has read the (static) laser mounting
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.get_logger().info('Pose refinement on: clicks are snapped to the map with the laser scan')

    @staticmethod
    def _yaw(q):
        return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

    def _wait_for_scan(self):
        """Listen to /scan only until the click is handled: 40 scans/s in Python cost CPU all race long."""
        self._stop_waiting()
        self.scan_sub = self.create_subscription(LaserScan, '/scan', self._scan_cb, qos_profile_sensor_data)
        self.scan_timeout = self.create_timer(2.0, self._scan_missing)

    def _stop_waiting(self):
        if self.scan_sub is not None:
            self.destroy_subscription(self.scan_sub)
            self.destroy_timer(self.scan_timeout)
            self.scan_sub = self.scan_timeout = None

    def _scan_missing(self):
        self.get_logger().warn('No /scan or no laser transform within 2 s: using the clicked pose as it is')
        self._stop_waiting()
        self._restart_trajectory()

    def _scan_cb(self, scan):
        if self.scan_sub is None:
            return
        if self.laser_offset is None:
            try:
                tf = self.tf_buffer.lookup_transform('base_link', scan.header.frame_id, rclpy.time.Time()).transform
            except Exception:
                return  # try again with the next scan until the timeout
            self.laser_offset = (tf.translation.x, tf.translation.y, self._yaw(tf.rotation))
            self.tf_listener.unregister()
        self._stop_waiting()
        try:
            self._refine(self.current_pose_msg.pose.pose, scan)
        except Exception as e:
            self.get_logger().warn(f'Pose refinement failed, using the clicked pose as it is: {e}')
        self._restart_trajectory()

    def _refine(self, pose, scan):
        """Snap pose (geometry_msgs/Pose) to the map in place; leave it alone when unsure."""
        ranges = np.asarray(scan.ranges, dtype=float)
        ok = np.isfinite(ranges) & (ranges > 0.15) & (ranges < 12.0)
        angles = scan.angle_min + scan.angle_increment * np.arange(len(ranges)) + self.laser_offset[2]
        points = np.c_[self.laser_offset[0] + ranges * np.cos(angles), self.laser_offset[1] + ranges * np.sin(angles)][ok][::3]
        if len(points) < 60:
            self.get_logger().warn('Too few laser points: using the clicked pose as it is')
            return
        guess = (pose.position.x, pose.position.y, self._yaw(pose.orientation))
        (x, y, yaw), cost, cost_guess, margin, at_edge = self.refiner.refine(points, guess)
        moved = math.hypot(x - guess[0], y - guess[1])
        turned = math.degrees((yaw - guess[2] + math.pi) % (2 * math.pi) - math.pi)
        info = f'moved {moved:.2f} m, {turned:+.1f} deg, fit {cost_guess:.3f} -> {cost:.3f} m, margin {margin:.3f}'
        if cost > 0.055 or margin < 0.012 or at_edge:
            self.get_logger().warn(f'NOT refined, the scan does not fit one clear place ({info}). '
                                   'Click again closer to the real position, with nobody standing within 1.5 m of the car.')
            return
        pose.position.x, pose.position.y = x, y
        pose.orientation.x = pose.orientation.y = 0.0
        pose.orientation.z, pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.get_logger().info(f'Pose refined with the scan: {info}')

    def initial_pose_callback(self, msg):
        self.get_logger().info(f'Initial position: ({msg.pose.pose.position.x}, {msg.pose.pose.position.y}, {msg.pose.pose.position.z})')
        self.get_logger().info(f'Initial orientation: ({msg.pose.pose.orientation.x}, {msg.pose.pose.orientation.y}, {msg.pose.pose.orientation.z}, {msg.pose.pose.orientation.w})')

        # Store the pose message for later use
        self.current_pose_msg = msg
        if self.refiner is not None:
            self._wait_for_scan()  # continues in _scan_cb or _scan_missing
        else:
            self._restart_trajectory()

    def _restart_trajectory(self):
        # Finish current trajectory
        self.get_logger().info(f'Finishing trajectory {self.trajectory_num}')
        finish_req = FinishTrajectory.Request()
        finish_req.trajectory_id = self.trajectory_num

        finish_future = self.finish_trajectory_client.call_async(finish_req)
        finish_future.add_done_callback(self.finish_trajectory_callback)

    def finish_trajectory_callback(self, future):
        """Callback when finish trajectory is done"""
        try:
            result = future.result()
            if result is not None:
                self.get_logger().info('Trajectory finished successfully')
                # Schedule start_trajectory to run after a small delay (one-shot timer)
                self._start_timer = self.create_timer(0.5, self._start_trajectory_once)
            else:
                self.get_logger().warn('Failed to finish trajectory')
        except Exception as e:
            self.get_logger().error(f'Error finishing trajectory: {str(e)}')

    def _start_trajectory_once(self):
        """One-shot timer callback to start new trajectory"""
        self._start_timer.cancel()
        self.destroy_timer(self._start_timer)
        self.start_new_trajectory()

    def start_new_trajectory(self):
        """Start new trajectory with initial pose"""
        self.get_logger().info('Starting new trajectory with initial pose')
        start_req = StartTrajectory.Request()
        start_req.configuration_directory = self.config_dir
        start_req.configuration_basename = self.config_base
        start_req.use_initial_pose = True
        start_req.initial_pose.position.x = self.current_pose_msg.pose.pose.position.x
        start_req.initial_pose.position.y = self.current_pose_msg.pose.pose.position.y
        start_req.initial_pose.position.z = self.current_pose_msg.pose.pose.position.z
        start_req.initial_pose.orientation.x = self.current_pose_msg.pose.pose.orientation.x
        start_req.initial_pose.orientation.y = self.current_pose_msg.pose.pose.orientation.y
        start_req.initial_pose.orientation.z = self.current_pose_msg.pose.pose.orientation.z
        start_req.initial_pose.orientation.w = self.current_pose_msg.pose.pose.orientation.w
        start_req.relative_to_trajectory_id = 0

        start_future = self.start_trajectory_client.call_async(start_req)
        start_future.add_done_callback(self.start_trajectory_callback)

    def start_trajectory_callback(self, future):
        """Callback when start trajectory is done"""
        try:
            result = future.result()
            if result is not None:
                self.get_logger().info(f'New trajectory started with ID: {result.trajectory_id}')
                self.trajectory_num += 1
            else:
                self.get_logger().error('Failed to start new trajectory')
        except Exception as e:
            self.get_logger().error(f'Error starting new trajectory: {str(e)}')


def main(args=None):
    rclpy.init(args=args)
    node = SetInitialPose()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.get_logger().info('Shutting down set_initial_pose_node...')
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
