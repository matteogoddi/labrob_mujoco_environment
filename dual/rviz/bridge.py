"""Translate live dual-G1 simulation observations into ROS 2 display topics."""
import math
import os
import time
from collections import deque

from geometry_msgs.msg import Point, Quaternion, TransformStamped
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, String
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray


ROLES = ('follower', 'leader')
SIDES = ('left', 'right')
ROBOT_COLORS = ((.12,.73,1.), (1.,.51,.19))


def xyz(field, values):
    field.x, field.y, field.z = map(float, values)


def point(values):
    result = Point()
    xyz(result, values)
    return result


def marker(ns, idx, kind, color, size):
    m = Marker()
    m.header.frame_id = 'world'
    m.ns, m.id, m.type = ns, idx, kind
    m.pose.orientation.w = 1.
    m.color.r, m.color.g, m.color.b = color
    m.color.a = 1.
    xyz(m.scale, size)
    return m


class Bridge(Node):
    def __init__(self, models):
        super().__init__('dual_transport_observer', namespace='/dual')
        self.tf = TransformBroadcaster(self)
        self.states = [self.create_publisher(JointState, role+'/joint_states', 1) for role in ROLES]
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.box_urdf = self.create_publisher(String, 'payload/robot_description', qos)
        self.box_urdf.publish(String(data=models[2]))
        self.markers = self.create_publisher(MarkerArray, 'diagnostics', 1)
        self.course = self.create_publisher(MarkerArray, 'footsteps', qos)
        self.history = self.create_publisher(Marker, 'payload/path', qos)
        self.headings = self.create_publisher(MarkerArray, 'follower/waist_axes', qos)
        axes = MarkerArray()
        for i,(frame,color) in enumerate((('r1_pelvis',(.98,.98,.98)), ('r1_waist_yaw_link',(.71,.43,1.)))):
            axis = marker(frame+'_heading', i, Marker.ARROW, color, (.008,.020,.030))
            axis.header.frame_id, axis.frame_locked = frame, True
            height = .12+.035*i
            axis.points = [point((.105,0.,height)), point((.33,0.,height))]
            axes.markers.append(axis)
        self.headings.publish(axes)
        self.samples = self.create_publisher(Float64MultiArray, 'plot_samples', 2)
        self.points = deque(maxlen=12000)
        self.next_path = -1.
        self.last_plan = None
        self.last_time = -1.
        self.camera_xy = None
        self.frames = 0
        self.last_report = time.monotonic()
        self.report_frames = 0
        self.fresh_intervals = [] if os.getenv('G1_REPORT_FPS') == '1' else None
        self.last_packet = None

    @staticmethod
    def transform(name, data, stamp):
        tf = TransformStamped()
        tf.header.frame_id, tf.header.stamp, tf.child_frame_id = 'world', stamp, name
        xyz(tf.transform.translation, data[:3])
        tf.transform.rotation = Quaternion(x=float(data[3]), y=float(data[4]),
                                           z=float(data[5]), w=float(data[6]))
        return tf

    def publish(self, row):
        now = time.monotonic()
        if self.fresh_intervals is not None and self.last_packet is not None:
            self.fresh_intervals.append(now-self.last_packet)
        self.last_packet = now
        t = row['t']
        stamp = self.get_clock().now().to_msg()
        if t < self.last_time:  # restarted simulation in this session
            self.points.clear()
            self.last_plan, self.next_path = None, -1.
        box, robots = row['box'], row['robots']
        if self.camera_xy is None or t < self.last_time:
            self.camera_xy = box[:2]
        alpha = -math.expm1(-max(0.,t-self.last_time)/.6)
        self.camera_xy = [a+alpha*(b-a) for a,b in zip(self.camera_xy,box[:2])]
        self.last_time = t
        # The orbit follows translation in world axes; filter camera motion only.
        camera = self.camera_xy + [0.,0.,0.,0.,1.]
        transforms = [self.transform('carry_box', box, stamp), self.transform('dual_camera', camera, stamp)]
        diag = MarkerArray()
        plot = [float(t), float(row['crg']), float(row['crg_yaw']),
                float(robots[0]['waist']), float(robots[1]['waist'])]
        for idx, robot in enumerate(robots):
            role, color = ROLES[idx], ROBOT_COLORS[idx]
            prefix = f'r{idx+1}_'
            transforms.append(self.transform(prefix+'pelvis', robot['base'], stamp))
            js = JointState()
            js.header.stamp = stamp
            js.name = [prefix+n for n in robot['joints']]
            js.position = list(map(float, robot['joints'].values()))
            self.states[idx].publish(js)
            qx,qy,qz,qw = robot['base'][3:]
            # Offset the force arrows sideways so the lower leg cannot hide
            # them. The short connector starts at the true centre of pressure.
            yaw = math.atan2(2*(qw*qz+qx*qy),1-2*(qy*qy+qz*qz))
            for h, foot in enumerate(robot['feet']):
                vec = marker(role+'_foot_force', h, Marker.ARROW, color, (.012,.030,.045))
                # World-axis ground reaction vector. 500 N is drawn as 0.5 m.
                p, f = foot['p'], foot['f']
                direction = 1 if h == 0 else -1
                anchor = [p[0]-.105*direction*math.sin(yaw),
                          p[1]+.105*direction*math.cos(yaw), max(.010, p[2])]
                source = marker(role+'_force_origin', h, Marker.LINE_LIST, color, (.005,0.,0.))
                if math.hypot(*f) > .05:
                    vec.points = [point(anchor), point([x+.001*load for x,load in zip(anchor,f)])]
                    source.points = [point(p), point(anchor)]
                else:
                    source.action = vec.action = Marker.DELETE
                diag.markers.extend((source,vec))
                plot.extend(map(float, robot['hands'][h]))
            zmp = marker(role+'_measured_zmp', 0, Marker.SPHERE, color, (.073,.073,.018))
            if robot['zmp'] is None:
                zmp.action = Marker.DELETE
            else:
                x,y,z = robot['zmp']
                xyz(zmp.pose.position, (x,y,z+.012))
            diag.markers.append(zmp)
        self.tf.sendTransform(transforms)
        plot.extend(box[:2])
        self.samples.publish(Float64MultiArray(data=plot))
        self.markers.publish(diag)
        plans = [r['plan'] for r in robots]
        if plans != self.last_plan:
            self.publish_plan(plans)
            self.last_plan = plans
        current = box[:3]
        if not self.points or math.dist(current,self.points[-1]) >= .002:
            self.points.append(current)
        if t >= self.next_path and len(self.points) > 1:
            path = marker('payload_center', 0, Marker.LINE_STRIP, (.23,1.,.53), (.008,0.,0.))
            path.points = [point(p) for p in self.points]
            self.history.publish(path)
            self.next_path = t+.20
        self.frames += 1
        elapsed = time.monotonic()-self.last_report
        if elapsed >= 5.:
            self.get_logger().info('Fresh telemetry %.1f Hz (wall clock), simulation t = %.2f s'
                                   % ((self.frames-self.report_frames)/elapsed,t))
            self.last_report = time.monotonic()
            self.report_frames = self.frames

    def report_timing(self):
        if not self.fresh_intervals:
            return
        intervals = sorted(self.fresh_intervals)
        elapsed = sum(intervals)
        p95 = intervals[int(.95*(len(intervals)-1))]
        late = sum(dt>1/60. for dt in intervals)
        self.get_logger().info('Received %d fresh states, %.1f Hz, interval p95 %.2f ms, '
                               '>16.67 ms %d/%d; simulator %.3fx wall time'
                               % (self.frames,len(intervals)/elapsed,1000*p95,late,
                                  len(intervals),self.last_time/elapsed))

    def publish_plan(self, plans):
        markers = MarkerArray()
        # A replan can shorten or reverse the old preview. Clear only this
        # dedicated topic and then replace it with the current planned soles.
        delete = Marker()
        delete.action = Marker.DELETEALL
        markers.markers.append(delete)
        for role, steps, color in zip(ROLES, plans, ROBOT_COLORS):
            for i,(side,x,y,z,yaw) in enumerate(steps):
                m = marker(role+'_'+SIDES[int(side)]+'_plan', i, Marker.LINE_STRIP,
                           color, (.005,0.,0.))
                xyz(m.pose.position, (x,y,z+.004))
                m.pose.orientation.z, m.pose.orientation.w = math.sin(yaw/2.), math.cos(yaw/2.)
                m.points = [point((u,v,0.)) for u,v in
                            ((-.07,-.034),(.08,-.034),(.10,0.),(.08,.034),(-.07,.034),(-.07,-.034))]
                markers.markers.append(m)
        self.course.publish(markers)
