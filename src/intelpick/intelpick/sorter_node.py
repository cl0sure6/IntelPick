"""The task logic: wait for a stable detection, pick it, drop it in the bin for its label, repeat.

The arm hides part of the table while it moves, so detections are only trusted once the arm is
back home and `settle_time` has passed, and only if the same object shows up in `stable_frames`
consecutive frames.
"""

import math
import os
import threading
import time

import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_srvs.srv import Trigger

from intelpick_interfaces.msg import DetectionArray
from intelpick_interfaces.srv import MoveTo, SetGripper

from .calibration import TableCalibration
from .grasp import (StuckHolding, is_empty_grip, lift_point, pick_steps,
                    place_steps, run_pick_place)
from .tracking import StableTargets


class SorterNode(Node):

    def __init__(self):
        super().__init__('sorter')
        labels = self.declare_parameter('bin_labels', ['red', 'green', 'blue', 'yellow']).value
        flat = self.declare_parameter(  # x0, y0, x1, y1, ... metres
            'bin_positions', [0.05, 0.25, 0.15, 0.25, 0.05, -0.25, 0.15, -0.25]).value
        if not labels or len(set(labels)) != len(labels):
            raise ValueError('bin_labels must be nonempty and unique')
        if len(flat) != 2 * len(labels):
            raise ValueError('bin_positions must hold one (x, y) pair per bin label')
        self.bins = {lbl: (flat[2 * i], flat[2 * i + 1]) for i, lbl in enumerate(labels)}

        calib_file = self.declare_parameter('calibration_file', '').value
        table_z = self.declare_parameter('table_z', -0.05).value
        if calib_file and os.path.exists(calib_file):
            table_z = TableCalibration.load(calib_file).table_z
        else:
            self.get_logger().warn(f'no calibration, using table_z={table_z}')
        # Heights are relative to the table surface.
        self.z_grasp = table_z + self.declare_parameter('grasp_height', 0.015).value
        self.z_place = table_z + self.declare_parameter('place_height', 0.06).value
        self.z_hover = table_z + self.declare_parameter('hover_height', 0.10).value
        self.min_reach = self.declare_parameter('min_reach', 0.12).value
        self.max_reach = self.declare_parameter('max_reach', 0.40).value
        self.stable_frames = self.declare_parameter('stable_frames', 5).value
        self.stable_tol = self.declare_parameter('stable_tol', 0.01).value
        self.settle_time = self.declare_parameter('settle_time', 1.0).value
        self.detection_max_age = self.declare_parameter('detection_max_age', 1.0).value
        min_confidence = self.declare_parameter('min_confidence', 0.5).value
        self.max_picks = self.declare_parameter('max_picks', 0).value  # 0 = run forever
        self.max_failures = self.declare_parameter('max_failures', 3).value  # in a row, then stop
        self.approach = self.declare_parameter('approach', 'radial').value  # radial | vertical
        self.standoff = self.declare_parameter('standoff', 0.04).value
        self.grasp_offset = self.declare_parameter('grasp_offset', 0.0).value
        # Subtracted from every detected (x, y), metres. The camera sees an object's top, not its
        # base, so with an angled camera tall objects appear shifted. Measure it once: put an
        # object on a calibration cross (known arm position) and read where the camera puts it.
        self.detection_offset = list(self.declare_parameter('detection_offset', [0.0, 0.0]).value)
        if len(self.detection_offset) != 2:
            raise ValueError('detection_offset must be [dx, dy] in metres')
        # Fixed pick station [x, y] (metres; [0, 0] = off). When set, the camera still decides
        # whether an object is there and which colour it is, but the arm always picks at the
        # station: objects are placed on a marked spot whose arm position is known exactly, which
        # removes the camera's position error. Only detections within station_radius count.
        self.pick_station = list(self.declare_parameter('pick_station', [0.0, 0.0]).value)
        self.station_radius = self.declare_parameter('station_radius', 0.05).value
        if len(self.pick_station) != 2:
            raise ValueError('pick_station must be [x, y] in metres, or [0, 0] for off')
        self.use_station = any(self.pick_station)
        self.step_pause = self.declare_parameter('step_pause', 0.0).value  # seconds after each step
        self.fast = self.declare_parameter('speed', 0.0).value  # 0 = arm_node default
        self.slow = self.declare_parameter('approach_speed', 0.1).value
        # After closing, a clamp angle within this margin of fully closed means nothing is held.
        self.check_grasp = self.declare_parameter('check_grasp', True).value
        self.empty_margin = self.declare_parameter('empty_grip_margin', 0.08).value
        self.gripper_closed = self.declare_parameter('gripper_closed', 3.1).value
        if self.settle_time < 0 or self.max_picks < 0 or self.max_failures < 1:
            raise ValueError('settle_time and max_picks must be >= 0; max_failures must be >= 1')
        self.targets = StableTargets(
            self.bins, stable_frames=self.stable_frames, stable_tol=self.stable_tol,
            max_age=self.detection_max_age, min_reach=self.min_reach, max_reach=self.max_reach,
            approach=self.approach, standoff=self.standoff, offset=self.grasp_offset,
            min_confidence=min_confidence)
        for lbl, (bx, by) in self.bins.items():
            if not self.min_reach <= math.hypot(bx, by) <= self.max_reach:
                raise ValueError(f'bin {lbl!r} at ({bx}, {by}) is outside the reach limits')

        self.move_cli = self.create_client(MoveTo, 'arm/move_to')
        self.grip_cli = self.create_client(SetGripper, 'arm/set_gripper')
        self.home_cli = self.create_client(Trigger, 'arm/home')

        self._lock = threading.Lock()
        self._accept_after = 0.0
        self._accept_stamp_ns = 0
        self._last_stamp_ns = 0
        self.create_subscription(DetectionArray, 'detections', self.on_detections, 10)

    # --- perception -------------------------------------------------------------------------

    def on_detections(self, msg):
        with self._lock:
            now = time.monotonic()
            stamp_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
            age = (self.get_clock().now().nanoseconds - stamp_ns) / 1e9
            if now < self._accept_after:
                return
            if stamp_ns <= self._accept_stamp_ns or not 0 <= age <= self.detection_max_age:
                self.targets.clear()
                return
            if stamp_ns <= self._last_stamp_ns:
                return  # a duplicated / out-of-order frame cannot add evidence of stability
            self._last_stamp_ns = stamp_ns
            unknown = sorted({d.label for d in msg.detections if d.label not in self.bins})
            if unknown:
                self.get_logger().warn(
                    f'No bin configured for labels: {unknown}. Match bin_labels to model classes '
                    'or use yolo_label_mode: color for HSV colour bins.', throttle_duration_sec=5.0)
            detections = msg.detections
            if self.use_station:  # only objects lying on the station
                sx, sy = self.pick_station
                detections = [d for d in detections if math.hypot(
                    d.x - self.detection_offset[0] - sx,
                    d.y - self.detection_offset[1] - sy) <= self.station_radius]
            self.targets.update(detections, now)

    def pickable(self, d):
        return self.targets.pickable(d)

    def stable_target(self):
        """Closest object to the arm that appears in every one of the last N frames."""
        with self._lock:
            return self.targets.target(time.monotonic())

    def ignore_detections_for(self, seconds):
        with self._lock:
            self.targets.clear()
            self._accept_after = time.monotonic() + seconds
            self._accept_stamp_ns = self.get_clock().now().nanoseconds + int(seconds * 1e9)
            self._last_stamp_ns = 0

    # --- motion -----------------------------------------------------------------------------

    def call(self, client, request, timeout=20.0):
        if not client.wait_for_service(timeout_sec=5.0):
            raise RuntimeError(f'service {client.srv_name} not available')
        future = client.call_async(request)
        deadline = time.monotonic() + timeout
        while not future.done():
            if time.monotonic() > deadline:
                future.cancel()
                raise RuntimeError(f'{client.srv_name} timed out')
            if not rclpy.ok():
                future.cancel()
                raise RuntimeError('ROS shut down while waiting for the arm')
            time.sleep(0.02)
        res = future.result()
        if res is None:
            raise RuntimeError(f'{client.srv_name}: no response')
        if not res.success:
            raise RuntimeError(f'{client.srv_name}: {res.message}')
        return res

    def move(self, x, y, z, slow=False, tol=0.0):
        speed = self.slow if slow else self.fast
        self.call(self.move_cli, MoveTo.Request(x=float(x), y=float(y), z=float(z),
                                                speed=float(speed), tolerance=float(tol)))

    def grip(self, open_):
        return self.call(self.grip_cli, SetGripper.Request(open=open_)).angle

    def home(self):
        self.ignore_detections_for(1e9)
        self.call(self.home_cli, Trigger.Request())
        self.ignore_detections_for(self.settle_time)

    def pick_and_place(self, d):
        bx, by = self.bins[d.label]
        x, y = d.x - self.detection_offset[0], d.y - self.detection_offset[1]
        if self.use_station:
            x, y = self.pick_station
        self.get_logger().info(
            f'{d.label} at ({x:.3f}, {y:.3f}) m -> bin ({bx:.3f}, {by:.3f})')
        self.ignore_detections_for(1e9)
        pick = pick_steps(x, y, self.z_grasp, self.z_hover, self.approach,
                          self.standoff, self.grasp_offset)
        lift = lift_point(pick)
        run_pick_place(
            self.run_step, pick,
            place=place_steps(bx, by, self.z_place, self.z_hover),
            put_back=place_steps(lift.x, lift.y, self.z_grasp, self.z_hover),
            grip_is_empty=lambda a: self.check_grasp and is_empty_grip(
                a, self.gripper_closed, self.empty_margin),
            log=self.get_logger().warn)

    def run_step(self, step):
        """Execute one grasp.Step; returns the measured clamp angle for open/close."""
        if step.kind == 'move':
            self.move(step.x, step.y, step.z, step.slow, step.tol)
            result = None
        else:
            result = self.grip(step.kind == 'open')
        # The arm reports "arrived" while still settling; in grasp_trial the operator's ENTER
        # between steps gave it time, and soft objects time to spring back.
        if self.step_pause > 0:
            time.sleep(self.step_pause)
        return result

    def run(self):
        self.home()
        picks = failures = 0
        while rclpy.ok() and (not self.max_picks or picks < self.max_picks):
            target = self.stable_target()
            if target is None:
                time.sleep(0.1)
                continue
            try:
                self.pick_and_place(target)
                picks, failures = picks + 1, 0
            except StuckHolding as e:
                self.get_logger().fatal(f'{e}. Stopping with the object still in the gripper.')
                return
            except RuntimeError as e:
                failures += 1
                self.get_logger().error(f'pick failed ({failures}/{self.max_failures}): {e}')
                if failures >= self.max_failures:
                    self.home()
                    self.get_logger().fatal(f'{failures} failures in a row, stopping. Check the '
                                            'bins are reachable and the objects in the pick zone.')
                    return
            self.home()
        self.get_logger().info(f'done, {picks} objects sorted')


def main():
    rclpy.init()
    node = SorterNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        spin_thread.join()
        node.destroy_node()
        rclpy.try_shutdown()
