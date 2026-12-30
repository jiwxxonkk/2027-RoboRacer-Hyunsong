#!/usr/bin/env python3
import os
import yaml
import rclpy
from rclpy.node import Node
from f110_msgs.msg import Wpnt, WpntArray
import numpy as np
from visualization_msgs.msg import MarkerArray, Marker
from scipy.interpolate import InterpolatedUnivariateSpline as Spline
import copy
from frenet_conversion.frenet_converter import FrenetConverter
import tqdm
from tf_transformations import quaternion_from_euler

from overtaking_sector_tuner.parameter_event_handler import ParameterEventHandler


class OvertakingInterpolator(Node):
    """
    Trajectory interpolator to merge the global waypoints with the shortest path.

    Publishes:
        /global_waypoints/overtaking          : interpolated overtaking WpntArray
        /global_waypoints/overtaking/markers  : MarkerArray of the overtaking line
        /ot_sector_markers                    : MarkerArray of the sector boundaries

    Sector configuration (n_sectors, yeet_factor, spline_len, ot_sector_begin and
    the per-sector Overtaking_sectorX/ot_flag) comes from ot_sectors.yaml, loaded
    as launch parameter overrides. Setting the `save_params` parameter True writes
    the configuration back to the map's ot_sectors.yaml (unicorn-specific).
    """

    def __init__(self):
        super().__init__('ot_sector_tuner',
                         allow_undeclared_parameters=True,
                         automatically_declare_parameters_from_overrides=True)

        # sectors params
        self.glb_wpnts_og = None
        self.glb_wpnts_scaled = None
        self.glb_wpnts_sp_og = None
        self.interp_wpnt = None
        self.need_to_reinterpolate = True
        self.max_gb_speed = 10

        # get initial scaling
        self.sectors_params = self.parameters_to_dict()
        self.n_sectors = self.sectors_params['n_sectors']
        self.get_logger().info(str(self.sectors_params))
        self.yeet_factor = self.sectors_params['yeet_factor']
        self.spline_len = int(self.sectors_params['spline_len'])

        # unicorn-specific: path to the map yaml for save-back
        try:
            self.yaml_file_path = self.get_parameter('save_yaml_path').value
        except Exception:
            self.yaml_file_path = ''

        # SUBSCRIBE
        self.glb_wpnts_name = "/global_waypoints_scaled"
        self.glb_wpnts_sp_name = "/global_waypoints/shortest_path"
        # Add dynamic reconfigure
        self.handler = ParameterEventHandler(self)
        self.callback_handle = self.handler.add_parameter_event_callback(
            callback=self.dyn_param_cb,
        )
        self.glb_wpnt_scaled_sub = self.create_subscription(WpntArray, self.glb_wpnts_name, self.glb_wpnts_cb, 10)
        self.glb_wpnt_og_sub = self.create_subscription(WpntArray, "/global_waypoints", self.glb_wpnts_og_cb, 10)
        self.glb_wpnt_sp_sub = self.create_subscription(WpntArray, self.glb_wpnts_sp_name, self.glb_wpnts_sp_cb, 10)

        # new glb_waypoints
        self.ot_points_pub = self.create_publisher(WpntArray, "/global_waypoints/overtaking", 10)
        self.ot_markers_pub = self.create_publisher(MarkerArray, "/global_waypoints/overtaking/markers", 10)
        self.sector_pub = self.create_publisher(MarkerArray, '/ot_sector_markers', 10)

        timer_period = 0.5  # seconds
        self.wait_for_message_timer = self.create_timer(timer_period, self.wait_for_message_callback)
        self.get_logger().info("Waiting on first messages from global waypoints topics (og, scaled, and shortest path).")

    def parameters_to_dict(self):
        params = {}
        for key in self._parameters:
            keylist = key.split('.')
            paramit = params
            for subkey in keylist[:-1]:
                paramit = paramit.setdefault(subkey, {})
            paramit[keylist[-1]] = self.get_parameter(key).value
        return params

    def glb_wpnts_og_cb(self, data: WpntArray):
        """Saves the global waypoints (minimum curvature)."""
        if len(data.wpnts) < 1:
            self.glb_wpnts_og = None
            self.need_to_reinterpolate = True
            self.get_logger().error("Too few og waypoints", throttle_duration_sec=5.0)
            return
        if self.glb_wpnts_og is None or len(data.wpnts) != len(self.glb_wpnts_og.wpnts):
            self.need_to_reinterpolate = True
        self.waypoints = np.array([[wpnt.x_m, wpnt.y_m, wpnt.psi_rad] for wpnt in data.wpnts])
        self.glb_wpnts_og = data
        self.max_gb_speed = np.max(np.array([wpnt.vx_mps for wpnt in data.wpnts]))

    def glb_wpnts_cb(self, data: WpntArray):
        """Saves the global waypoints (scaled minimum curvature)."""
        if len(data.wpnts) < 4:
            self.glb_wpnts_scaled = None
            self.need_to_reinterpolate = True
            self.get_logger().error("Too few scaled waypoints", throttle_duration_sec=5.0)
            return
        self.glb_wpnts_scaled = data
        coords = np.array(
            [[wpnt.s_m, wpnt.x_m, wpnt.y_m] for wpnt in data.wpnts]
        )
        self.glb_spline_np = coords[:, 1:3]
        self.glb_spline_x = Spline(coords[:, 0], coords[:, 1])
        self.glb_spline_y = Spline(coords[:, 0], coords[:, 2])

    def glb_wpnts_sp_cb(self, data: WpntArray):
        """Saves the global waypoints (shortest path)."""
        if len(data.wpnts) < 4:
            self.glb_wpnts_sp_og = None
            self.need_to_reinterpolate = True
            self.get_logger().error("Too few sp_og waypoints", throttle_duration_sec=5.0)
            return
        self.glb_wpnts_sp_og = data
        coords = np.array(
            [[wpnt.s_m, wpnt.x_m, wpnt.y_m, wpnt.vx_mps] for wpnt in data.wpnts]
        )
        self.ot_spline_np = coords[:, 1:3]
        self.ot_spline_x = Spline(coords[:, 0], coords[:, 1])
        self.ot_spline_y = Spline(coords[:, 0], coords[:, 2])
        self.ot_spline_speed = Spline(coords[:, 0], coords[:, 3])

    def wait_for_message_callback(self):
        if (self.glb_wpnts_scaled is None):
            return
        if (self.glb_wpnts_og is None):
            return
        if (self.glb_wpnts_sp_og is None):
            return
        self.get_logger().info("All messages received at least once!")

        # Finish initialization that depends on message content
        self.wait_for_message_timer.destroy()
        self.converter = self.initialize_converter()
        self.get_logger().info("Entering main loop!")
        timer_period = 0.5  # seconds
        self.wait_for_message_timer = self.create_timer(timer_period, self.loop_cb)

    def dyn_param_cb(self, parameter_event):
        if (parameter_event.node == '/speed_sector_tuner'):
            self.need_to_reinterpolate = True
            self.glb_wpnts_scaled = None
            return
        if (parameter_event.node == '/ot_sector_tuner'):
            # update params
            self.sectors_params = self.parameters_to_dict()
            self.yeet_factor = self.sectors_params['yeet_factor']
            self.spline_len = int(self.sectors_params['spline_len'])

            # unicorn-specific: save params to yaml on request
            if self.sectors_params.get('save_params', False):
                self.save_yaml()
                self.set_parameters(
                    [rclpy.parameter.Parameter('save_params', rclpy.Parameter.Type.BOOL, False)])

            self.need_to_reinterpolate = True
            self.get_logger().info(str(self.sectors_params))
        return

    def save_yaml(self):
        """unicorn-specific: dump the current OT sector configuration to the map yaml."""
        if not self.yaml_file_path:
            self.get_logger().warn("No save_yaml_path configured; skipping save.")
            return
        try:
            yaml_data = {
                'save_params': False,
                'n_sectors': int(self.n_sectors),
                'yeet_factor': float(self.sectors_params['yeet_factor']),
                'spline_len': float(self.sectors_params['spline_len']),
                'ot_sector_begin': float(self.sectors_params.get('ot_sector_begin', 0.5)),
            }
            for i in range(self.n_sectors):
                sec = self.sectors_params[f"Overtaking_sector{i}"]
                yaml_data[f"Overtaking_sector{i}"] = {
                    'start': int(sec['start']),
                    'end': int(sec['end']),
                    'ot_flag': bool(sec.get('ot_flag', False)),
                }
            wrapped = {'ot_sector_tuner': {'ros__parameters': yaml_data}}
            os.makedirs(os.path.dirname(self.yaml_file_path), exist_ok=True)
            with open(self.yaml_file_path, "w") as yaml_file:
                yaml.dump(wrapped, yaml_file, default_flow_style=False, sort_keys=False)
            self.get_logger().info(f"Configuration saved to YAML file: {self.yaml_file_path}")
        except Exception as e:
            self.get_logger().error(f"Failed to save configuration to YAML: {e}")

    def initialize_converter(self) -> FrenetConverter:
        """Initialize the FrenetConverter object."""
        converter = FrenetConverter(self.waypoints[:, 0], self.waypoints[:, 1], self.waypoints[:, 2])
        self.get_logger().info("[OT Interpolator] initialized FrenetConverter object")
        return converter

    def get_interpolating_schedule(self):
        count = len(self.glb_wpnts_og.wpnts)
        if not count or self.spline_len <= 0 or self.n_sectors <= 0:
            self.get_logger().error(
                f"Invalid OT schedule: waypoints={count}, spline_len={self.spline_len}, "
                f"n_sectors={self.n_sectors}", throttle_duration_sec=5.0)
            return None

        schedule = np.zeros(count)
        for i in range(self.n_sectors):
            name = f"Overtaking_sector{i}"
            sector = self.sectors_params[name]
            start, end = sector['start'], sector['end']
            # Disabled sectors are still indexed by publish_sector_markers.
            if not 0 <= start <= end < count:
                self.get_logger().error(
                    f"Invalid {name}: start={start}, end={end}, waypoints={count}",
                    throttle_duration_sec=5.0)
                return None
            if not sector['ot_flag']:
                continue

            prev_ot = self.prev_sector_overtaking(i)
            next_ot = self.next_sector_overtaking(i)
            if prev_ot and next_ot:
                schedule[start:end + 1] = 1.0
                continue

            # End is inclusive. Reserve room for both ramps and the exit endpoint.
            width = min(self.spline_len, (end - start) // 2)
            if width < 1:
                self.get_logger().error(
                    f"{name} too short for OT transition: [{start}, {end}]",
                    throttle_duration_sec=5.0)
                return None
            if width != self.spline_len:
                self.get_logger().warning(
                    f"{name}: spline_len reduced from {self.spline_len} to {width}",
                    throttle_duration_sec=5.0)

            schedule[start:end + 1] = 1.0
            if not prev_ot:
                # The original central plateau starts at start + width - 1.
                for j in range(width - 1):
                    schedule[start + j] = self.interpolating_function(j, width, mode='sigmoid')
            if not next_ot:
                schedule[end] = 0.0
                for j in range(1, width):
                    schedule[end - j] = self.interpolating_function(j, width, mode='sigmoid')

        return schedule

    def interpolating_function(self, idx: int, schedule_len: int, mode: str = 'linear'):
        """
        Defines how we go from zero to one in the interpolation of trajectories.
        So it should be a function that goes from zero when called with idx = 0
        to one when called with idx=schedule_len.
        """
        sig_scale = 4

        if mode == 'linear':
            return idx/schedule_len
        elif mode == 'sigmoid':
            sigmoid_idx = (idx/schedule_len)*sig_scale*2 - sig_scale
            return 1/(1 + np.exp(-sigmoid_idx))
        else:
            raise NotImplementedError(f"The mode '{mode}' is not implemented")

    def prev_sector_overtaking(self, idx):
        if idx == 0:
            return self.sectors_params[f"Overtaking_sector{self.n_sectors-1}"]['ot_flag']
        else:
            return self.sectors_params[f"Overtaking_sector{idx-1}"]['ot_flag']

    def next_sector_overtaking(self, idx):
        if idx == (self.n_sectors-1):
            return self.sectors_params["Overtaking_sector0"]['ot_flag']
        else:
            return self.sectors_params[f"Overtaking_sector{idx+1}"]['ot_flag']

    def interpolate_line(self, schedule):
        """Interpolates the point between the two trajectories according to the given schedule."""
        last_point = None
        nearest_p_idx = None
        self.interp_wpnt = copy.deepcopy(self.glb_wpnts_scaled)

        for i, waypoint in tqdm.tqdm(enumerate(self.interp_wpnt.wpnts)):
            if schedule[i] > 0:
                # find direction of global
                coordinate = np.array([self.glb_wpnts_scaled.wpnts[i].x_m, self.glb_wpnts_scaled.wpnts[i].y_m])
                direction = np.array([self.glb_spline_x(i/10, 1), self.glb_spline_y(i/10, 1)])
                direction /= np.linalg.norm(direction)

                # find nearest point
                nearest_p_idx = np.argmin((np.linalg.norm((self.ot_spline_np-coordinate), axis=1)))

                # find point perpendicular
                start_idx = nearest_p_idx
                idx_fwd = start_idx
                idx_bwd = start_idx
                min_perp_fwd = None
                min_perp_bwd = None
                #  look forward
                for _ in range(50):
                    point_on_mindist = np.array([self.ot_spline_x(idx_fwd/10), self.ot_spline_y(idx_fwd/10)])
                    vector = point_on_mindist-coordinate
                    vector /= np.linalg.norm(vector)
                    perp_fwd = np.abs(np.dot(direction, vector))
                    if min_perp_fwd is None:
                        min_perp_fwd = perp_fwd
                        point_fwd = copy.deepcopy(point_on_mindist)
                    else:
                        if perp_fwd < min_perp_fwd:
                            min_perp_fwd = perp_fwd
                            point_fwd = copy.deepcopy(point_on_mindist)
                        else:
                            break
                    idx_fwd += 0.01
                # look backward
                for _ in range(50):
                    point_on_mindist = np.array([self.ot_spline_x(idx_bwd/10), self.ot_spline_y(idx_bwd/10)])
                    vector = point_on_mindist-coordinate
                    vector /= np.linalg.norm(vector)
                    perp_bwd = np.abs(np.dot(direction, vector))
                    if min_perp_bwd is None:
                        min_perp_bwd = perp_bwd
                        point_bwd = copy.deepcopy(point_on_mindist)
                    else:
                        if perp_bwd < min_perp_bwd:
                            min_perp_bwd = perp_bwd
                            point_bwd = copy.deepcopy(point_on_mindist)
                        else:
                            break

                    idx_bwd -= 0.01

                if min_perp_bwd < min_perp_fwd:
                    point_chosen = point_bwd
                    idx_chosen = idx_bwd
                else:
                    point_chosen = point_fwd
                    idx_chosen = idx_fwd

                # interpolate
                new_point = schedule[i]*point_chosen + (1-schedule[i])*coordinate
                new_point_speed = self.glb_wpnts_scaled.wpnts[i].vx_mps*self.yeet_factor

                last_point = copy.deepcopy(new_point)
                waypoint.x_m = last_point[0]
                waypoint.y_m = last_point[1]
                waypoint.vx_mps = new_point_speed

    def recalculate_ot_s(self):
        # fit spline to whole new track, speed included
        # for s and d we take them relative to the global mincurv
        coords = np.inf*np.ones((len(self.interp_wpnt.wpnts), 4))
        s = 0
        i = 0
        for wpnt in self.interp_wpnt.wpnts:
            if i > 0:
                # for points different from the first we should not add if they're the same
                dist_from_previous = np.linalg.norm([wpnt.x_m - coords[i-1, 1], wpnt.y_m - coords[i-1, 2]])
                if dist_from_previous > 0:
                    s += dist_from_previous
                    coords[i, 0] = s
                    coords[i, 1] = wpnt.x_m
                    coords[i, 2] = wpnt.y_m
                    coords[i, 3] = wpnt.vx_mps
                    i += 1
            else:
                # default action for first point
                coords[i, 0] = s
                coords[i, 1] = wpnt.x_m
                coords[i, 2] = wpnt.y_m
                coords[i, 3] = wpnt.vx_mps
                i += 1
        tot_len = s + np.linalg.norm([coords[0, 1] - coords[i-1, 1], coords[0, 2] - coords[i-1, 2]])

        spline_x = Spline(coords[:i, 0], coords[:i, 1])
        spline_y = Spline(coords[:i, 0], coords[:i, 2])
        spline_speed = Spline(coords[:i, 0], coords[:i, 3])

        # rewrite whole array
        self.interp_wpnt = WpntArray()
        for i in range(0, int(tot_len*10)):
            new_wpnt = Wpnt()
            new_wpnt.id = i
            new_wpnt.x_m = float(spline_x(i/10))
            new_wpnt.y_m = float(spline_y(i/10))
            new_wpnt.vx_mps = float(spline_speed(i/10))
            # curvature
            x_d = float(spline_x(i/10, 1))
            x_dd = float(spline_x(i/10, 2))
            y_d = float(spline_y(i/10, 1))
            y_dd = float(spline_y(i/10, 2))
            curvature = (
                np.abs(x_d * y_dd - y_d * x_dd)/pow((x_d**2 + y_d ** 2), 1.5)
            )
            new_wpnt.kappa_radpm = float(curvature)
            # frenet components
            # get_frenet returns np.array([s, d]) where s, d are length-1 arrays
            # (x/y passed as arrays); ravel before float() -- newer numpy rejects
            # float() on a 1-element array.
            frenet_newpoint = self.converter.get_frenet(np.array([new_wpnt.x_m]), np.array([new_wpnt.y_m]))
            new_wpnt.s_m = float(np.ravel(frenet_newpoint[0])[0])
            new_wpnt.d_m = float(np.ravel(frenet_newpoint[1])[0])

            self.interp_wpnt.wpnts.append(copy.deepcopy(new_wpnt))

    def interpolate_points(self):
        """Scales / interpolates the global waypoints."""
        # we need to wait the global waitpoint scaled, otherwise we might use old ones
        if self.glb_wpnts_scaled is None or self.glb_wpnts_og is None or self.glb_wpnts_sp_og is None:
            return False
        if len(self.glb_wpnts_scaled.wpnts) != len(self.glb_wpnts_og.wpnts):
            self.get_logger().error("Original and scaled waypoint counts differ",
                                    throttle_duration_sec=5.0)
            self.need_to_reinterpolate = True
            return False
        if self.need_to_reinterpolate:
            schedule = self.get_interpolating_schedule()
            if schedule is None:
                return False
            self.interpolate_line(schedule)
            self.recalculate_ot_s()

            self.need_to_reinterpolate = False
        return True

    def publish_spline_markers(self):
        max_vx_mps = self.max_gb_speed
        global_markers = MarkerArray()

        for i, wpnt in enumerate(self.interp_wpnt.wpnts):
            global_marker = Marker()
            global_marker.header.frame_id = 'map'
            global_marker.type = global_marker.CYLINDER
            global_marker.scale.x = 0.1
            global_marker.scale.y = 0.1
            global_marker.scale.z = wpnt.vx_mps / max_vx_mps
            global_marker.color.a = 1.0
            global_marker.color.r = 0.0
            global_marker.color.g = 0.0
            global_marker.color.b = 1.0

            global_marker.id = i
            global_marker.pose.position.x = wpnt.x_m
            global_marker.pose.position.y = wpnt.y_m
            global_marker.pose.position.z = wpnt.vx_mps / max_vx_mps / 2
            global_marker.pose.orientation.w = 1.0
            global_markers.markers.append(global_marker)

        self.ot_markers_pub.publish(global_markers)

    def publish_sector_markers(self):
        global_waypoints_vis = []
        for waypoint in self.glb_wpnts_og.wpnts:
            global_waypoints_vis.append([waypoint.x_m, waypoint.y_m, waypoint.s_m])
        # one needs to set the overtaking_map_params rosparams
        sec_markers = MarkerArray()

        for i in range(self.n_sectors):
            s = self.sectors_params[f"Overtaking_sector{i}"]['start']
            if s == (len(global_waypoints_vis) - 1):
                theta = np.arctan2((global_waypoints_vis[0][1] - global_waypoints_vis[s][1]), (global_waypoints_vis[0][0] - global_waypoints_vis[s][0]))
            else:
                theta = np.arctan2((global_waypoints_vis[s+1][1] - global_waypoints_vis[s][1]), (global_waypoints_vis[s+1][0] - global_waypoints_vis[s][0]))
            quaternions = quaternion_from_euler(0, 0, theta)
            marker = Marker()
            marker.header.frame_id = "map"
            marker.header.stamp = self.get_clock().now().to_msg()
            marker.type = marker.ARROW
            marker.scale.x = 0.5
            marker.scale.y = 0.05
            marker.scale.z = 0.15
            marker.color.r = 1.0
            marker.color.g = 0.0
            marker.color.b = 0.0
            marker.color.a = 1.0
            marker.pose.position.x = global_waypoints_vis[s][0]
            marker.pose.position.y = global_waypoints_vis[s][1]
            marker.pose.position.z = 0.0
            marker.pose.orientation.x = quaternions[0]
            marker.pose.orientation.y = quaternions[1]
            marker.pose.orientation.z = quaternions[2]
            marker.pose.orientation.w = quaternions[3]
            marker.id = i
            sec_markers.markers.append(marker)

            marker_text = Marker()
            marker_text.header.frame_id = "map"
            marker_text.header.stamp = self.get_clock().now().to_msg()
            marker_text.type = marker_text.TEXT_VIEW_FACING
            marker_text.text = f"Start Overtaking Sector {i}"
            marker_text.scale.z = 0.4
            marker_text.color.r = 0.1
            marker_text.color.g = 0.1
            marker_text.color.b = 1.2
            marker_text.color.a = 1.0
            marker_text.pose.position.x = global_waypoints_vis[s][0]
            marker_text.pose.position.y = global_waypoints_vis[s][1]
            marker_text.pose.position.z = 1.5
            marker_text.pose.orientation.x = 0.0
            marker_text.pose.orientation.y = 0.0
            marker_text.pose.orientation.z = 0.0436194
            marker_text.pose.orientation.w = 0.9990482
            marker_text.id = i + self.n_sectors
            sec_markers.markers.append(marker_text)
        self.sector_pub.publish(sec_markers)

    def loop_cb(self):
        if not self.interpolate_points():
            return
        self.ot_points_pub.publish(self.interp_wpnt)
        self.publish_spline_markers()
        self.publish_sector_markers()


def main():
    rclpy.init()
    node = OvertakingInterpolator()
    rclpy.spin(node)
    rclpy.shutdown()


if __name__ == '__main__':
    main()
