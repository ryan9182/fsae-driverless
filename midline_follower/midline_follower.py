import math

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy

from nav_msgs.msg import Odometry
from fs_msgs.msg import Track, Cone, ControlCommand


def order_cones(cones, start=(0.0, 0.0)):
    unsorted = [list(c) for c in cones]
    if len(unsorted) < 2:
        return np.array(unsorted, dtype=float).reshape(-1, 2)

    sx, sy = start
    first = min(range(len(unsorted)),
                key=lambda k: (unsorted[k][0] - sx) ** 2 + (unsorted[k][1] - sy) ** 2)

    out = np.empty((len(unsorted), 2))
    out[0] = unsorted.pop(first)

    for i in range(1, len(out)):
        cx, cy = out[i - 1]
        idx = min(range(len(unsorted)),
                  key=lambda k: (unsorted[k][0] - cx) ** 2 + (unsorted[k][1] - cy) ** 2)
        out[i] = unsorted.pop(idx)

    # Car starts facing +x. If the ordering walks backwards, reverse it
    if out[1, 0] < out[0, 0]:
        out = np.vstack([out[:1], out[1:][::-1]])
    return out


def densify_loop(loop, ds=0.25):
    closed = np.vstack([loop, loop[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    q = np.arange(0, s[-1], ds)
    return np.c_[np.interp(q, s, closed[:, 0]), np.interp(q, s, closed[:, 1])]


def build_midline(blue, yellow):
    blue, yellow = densify_loop(blue), densify_loop(yellow)
    d = np.linalg.norm(blue[:, None, :] - yellow[None, :, :], axis=2)
    nearest_yellow = yellow[np.argmin(d, axis=1)]
    mid = 0.5 * (blue + nearest_yellow)

    # Drop near-duplicate points
    keep = [0]
    for i in range(1, len(mid)):
        if np.linalg.norm(mid[i] - mid[keep[-1]]) > 0.5:
            keep.append(i)
    return mid[keep]


def yaw_from_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class MidlineFollower(Node):
    def __init__(self):
        super().__init__('midline_follower')

        self.declare_parameter('target_speed', 10.0)
        self.declare_parameter('min_speed', 5.0)
        self.declare_parameter('lookahead_base', 1.5)
        self.declare_parameter('lookahead_gain', 0.25)
        self.declare_parameter('wheelbase', 1.55)
        self.declare_parameter('max_steer', 0.75)
        self.declare_parameter('steer_sign', -1.0)
        self.declare_parameter('speed_kp', 0.3)

        self.midline = None
        self.pose = None
        self.speed = 0.0
        self.idx = None

        track_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )

        self.create_subscription(Track, '/testing_only/track', self.track_callback, track_qos)
        self.create_subscription(Odometry, '/testing_only/odom', self.odom_callback, 10)
        self.cmd_pub = self.create_publisher(ControlCommand, '/control_command', 10)

        self.create_timer(0.05, self.control_loop)

    def p(self, name):
        return self.get_parameter(name).value

    def track_callback(self, msg: Track):
        blue, yellow = [], []
        for c in msg.track:
            if c.color == Cone.BLUE:
                blue.append([c.location.x, c.location.y])
            elif c.color == Cone.YELLOW:
                yellow.append([c.location.x, c.location.y])

        if len(blue) < 2 or len(yellow) < 2:
            self.get_logger().warn('Track has too few blue/yellow cones')
            return

        blue = order_cones(blue)
        yellow = order_cones(yellow)
        self.midline = build_midline(blue, yellow)
        self.idx = None
        self.get_logger().info(
            f'Midline built: {len(self.midline)} pts from {len(blue)} blue / {len(yellow)} yellow')

    def odom_callback(self, msg: Odometry):
        p = msg.pose.pose
        self.pose = (p.position.x, p.position.y, yaw_from_quat(p.orientation))
        v = msg.twist.twist.linear
        self.speed = math.hypot(v.x, v.y)

    def closest_index(self, x, y):
        n = len(self.midline)
        if self.idx is None:
            cand = np.arange(n)
        else:
            cand = (self.idx + np.arange(-5, 30)) % n
        d = np.hypot(self.midline[cand, 0] - x, self.midline[cand, 1] - y)
        return int(cand[np.argmin(d)])

    def lookahead_point(self, start, ld):
        n = len(self.midline)
        dist = 0.0
        i = start
        for _ in range(n):
            j = (i + 1) % n
            dist += np.linalg.norm(self.midline[j] - self.midline[i])
            i = j
            if dist >= ld:
                break
        return self.midline[i]

    def control_loop(self):
        if self.midline is None or self.pose is None:
            return

        x, y, yaw = self.pose
        v = self.speed

        self.idx = self.closest_index(x, y)
        ld = self.p('lookahead_base') + self.p('lookahead_gain') * v
        tx, ty = self.lookahead_point(self.idx, ld)

        # Target point in the vehicle frame
        dx, dy = tx - x, ty - y
        lx = math.cos(yaw) * dx + math.sin(yaw) * dy
        ly = -math.sin(yaw) * dx + math.cos(yaw) * dy

        # Pure pursuit
        alpha = math.atan2(ly, lx)
        delta = math.atan2(2.0 * self.p('wheelbase') * math.sin(alpha), ld)
        steer = float(np.clip(self.p('steer_sign') * delta / self.p('max_steer'), -1.0, 1.0))

        # Slow down in proportion to how hard we're steering
        vmax, vmin = self.p('target_speed'), self.p('min_speed')
        target = vmax - (vmax - vmin) * min(abs(steer), 1.0)
        err = target - v

        cmd = ControlCommand()
        cmd.steering = steer
        if err >= 0:
            cmd.throttle = float(np.clip(self.p('speed_kp') * err, 0.0, 1.0))
            cmd.brake = 0.0
        else:
            cmd.throttle = 0.0
            cmd.brake = float(np.clip(-self.p('speed_kp') * err, 0.0, 1.0))
        self.cmd_pub.publish(cmd)


def main():
    rclpy.init()
    node = MidlineFollower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()