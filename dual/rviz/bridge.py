"""Translate live dual-G1 simulation observations into ROS 2 display topics."""
import math
import os
import re
import time
from collections import deque

from geometry_msgs.msg import Point, PointStamped, Quaternion, TransformStamped
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, String
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray


ROLES = ('follower', 'leader')
SIDES = ('left', 'right')
ROBOT_COLORS = ((.35,.80,1.), (1.,.64,.33))
SOLE_COLORS = ((.15,.68,1.), (1.,.48,.15))
CONTACT = (.95,.28,.68)
WBC = (.30,.87,1.)
ESTIMATED = (.69,.46,1.)
PLANNED_ZMP = (1.,.84,.12)
MEASURED_ZMP = (.15,.9,.95)
PLANNED_COM = (.18,1.,.53)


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


def dot(role, name, position, color, size, elevation=0.):
    m = marker(role + '_' + name, 0, Marker.SPHERE, color, (size,size,size))
    if position is None:
        m.action = Marker.DELETE
    else:
        x,y,z = position
        xyz(m.pose.position,(x,y,z+elevation))
    return m


def horizon(role, name, positions, color, elevation=0.):
    m = marker(role + '_' + name, 0, Marker.LINE_STRIP, color, (.009,0.,0.))
    if len(positions) < 2:
        m.action = Marker.DELETE
    else:
        m.points = [point((x,y,z+elevation)) for x,y,z in positions]
    return m


def force_arrow(role, name, foot, position, force, color, shaft):
    m = marker(role + '_' + name, foot, Marker.ARROW, color, (shaft,shaft*2.7,.030))
    if position is None or force is None or math.hypot(*force) < .05:
        m.action = Marker.DELETE
    else:
        m.points = [point(position), point([p+.001*f for p,f in zip(position,force)])]
        m.scale.z = min(.030,.0003*math.hypot(*force))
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
        self.ground_markers = self.create_publisher(MarkerArray, 'ground_diagnostics', 1)
        self.gait = self.create_publisher(String, 'gait_phase', qos)
        self.previous_gait = None
        self.course = self.create_publisher(MarkerArray, 'footsteps', qos)
        self.previews = [self.create_publisher(MarkerArray,role+'/mpc_preview',1) for role in ROLES]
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
        self.zmp_samples = self.create_publisher(Float64MultiArray, 'zmp_samples', 2)
        self.zmp_topics = [{source: self.create_publisher(PointStamped,role+'/'+source,1)
                            for source in ('feedback/contact_zmp','desired/zmp')} for role in ROLES]
        self.points = deque(maxlen=12000)
        self.last_path_xyz = None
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
            self.last_path_xyz = None
            self.last_plan, self.next_path = None, -1.
        box, robots = row['box'], row['robots']
        if self.frames == 0 and any('zmp_plan' not in robot for robot in robots):
            self.get_logger().warning(
                'This simulator binary does not publish MPC previews. Rebuild the dual_transport target '
                'to see planned ZMP and CoM in RViz.')
        if self.camera_xy is None or t < self.last_time:
            self.camera_xy = box[:2]
        alpha = -math.expm1(-max(0.,t-self.last_time)/.6)
        self.camera_xy = [a+alpha*(b-a) for a,b in zip(self.camera_xy,box[:2])]
        self.last_time = t
        # The orbit follows translation in world axes; filter camera motion only.
        camera = self.camera_xy + [0.,0.,0.,0.,1.]
        transforms = [self.transform('carry_box', box, stamp), self.transform('dual_camera', camera, stamp)]
        diag = MarkerArray()
        labels = []
        phases = []
        zmp_plot = [float(t)]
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
            for h, foot in enumerate(robot['feet']):
                diag.markers.extend((
                    force_arrow(role,'foot_force',h,foot['p'],foot['f'],CONTACT,.010),
                    force_arrow(role,'wbc_force',h,foot.get('wbc_p'),foot.get('wbc_f'),WBC,.007),
                    force_arrow(role,'estimated_force',h,foot.get('estimated_p'),foot.get('estimated_f'),ESTIMATED,.006)))
                plot.extend(map(float, robot['hands'][h]))
            measured = robot['zmp']
            desired = robot.get('zmp_command')
            # Display point sizes and tiny ground offsets keep both visible when
            # the measured CoP and MPC command agree. The ROS values are exact.
            diag.markers.append(dot(role,'measured_zmp',measured,MEASURED_ZMP,.043,.018))
            preview = MarkerArray()
            for field,command,preview_color,raise_z in (('zmp',desired,PLANNED_ZMP,.024),
                                                ('com',robot.get('com_command'),PLANNED_COM,0.)):
                planned = robot.get(field+'_plan',[])
                start = robot.get(field+'_mpc_origin')
                positions = [start]+planned if start is not None and planned else planned
                preview.markers.append(horizon(role,'mpc_'+field,positions,preview_color,raise_z))
                preview.markers.append(dot(role,'desired_'+field,command,preview_color,.033,raise_z))
            self.previews[idx].publish(preview)
            label = marker(role+'_phase',0,Marker.TEXT_VIEW_FACING,color,(0.,0.,.062))
            x,y,z = robot['base'][:3]
            xyz(label.pose.position,(x,y,z+.77))
            label.text = role.capitalize()
            phase = robot.get('phase')
            if phase:
                label.text += '  ·  ' + phase + '\nSupport: ' + robot.get('support','unknown')
            labels.append(label)
            readable = re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', phase or 'Unknown').lower()
            phases.append(f"{role.capitalize()}   {readable}   ·   support: {robot.get('support','unknown')}")
            for source, pos in (('feedback/contact_zmp',measured),('desired/zmp',desired)):
                if pos is not None:
                    msg = PointStamped(point=point(pos))
                    msg.header.frame_id, msg.header.stamp = 'world',stamp
                    pub = self.zmp_topics[idx][source]
                    if pub.get_subscription_count():
                        pub.publish(msg)
                zmp_plot.extend(map(float, pos[:2]) if pos is not None else (math.nan,math.nan))
        self.tf.sendTransform(transforms)
        plot.extend(box[:2])
        self.samples.publish(Float64MultiArray(data=plot))
        self.zmp_samples.publish(Float64MultiArray(data=zmp_plot))
        self.ground_markers.publish(diag)
        if self.markers.get_subscription_count():
            # The full ROS diagnostic stream includes optional world text. The
            # standard view shows gait status in a fixed panel at every zoom.
            diag.markers.extend(labels)
            self.markers.publish(diag)
        if phases != self.previous_gait:
            self.gait.publish(String(data='\n'.join(phases)))
            self.previous_gait = phases
        plans = [r['plan'] for r in robots]
        if plans != self.last_plan:
            self.publish_plan(plans)
            self.last_plan = plans
        current = box[:3]
        if self.last_path_xyz is None or math.dist(current,self.last_path_xyz) >= .002:
            self.points.append(point(current))
            self.last_path_xyz = current
        if t >= self.next_path and len(self.points) > 1:
            path = marker('payload_center', 0, Marker.LINE_STRIP, (.83,.90,.97), (.008,0.,0.))
            path.points = list(self.points)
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
        for role, steps in zip(ROLES, plans):
            for i,(side,x,y,z,yaw) in enumerate(steps):
                m = marker(role+'_'+SIDES[int(side)]+'_plan', i, Marker.LINE_STRIP,
                           SOLE_COLORS[int(side)], (.008,0.,0.))
                xyz(m.pose.position, (x,y,z+.009))
                m.pose.orientation.z, m.pose.orientation.w = math.sin(yaw/2.), math.cos(yaw/2.)
                m.points = [point((u,v,0.)) for u,v in
                            ((.10,.035),(.10,-.035),(-.10,-.035),(-.10,.035),(.10,.035))]
                markers.markers.append(m)
        self.course.publish(markers)
