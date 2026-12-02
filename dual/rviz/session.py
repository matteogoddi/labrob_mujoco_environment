#!/usr/bin/env python3
"""Show MuJoCo and the dual G1 RViz observer side by side."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
import select
import signal
import socket
import subprocess
import sys
import tempfile

from ament_index_python.packages import get_package_prefix
import rclpy
import yaml

from bridge import Bridge
from models import make_models


def executable(package, name):
    return str(Path(get_package_prefix(package)) / 'lib' / package / name)


def x11_work_area():
    """Return the primary monitor's usable rectangle in X11 desktop pixels.

    With fractional scaling GLFW can report native mode dimensions while Qt
    places windows in the larger XRandR desktop. Only the paired launcher
    needs this correction. Other desktops can use their toolkit geometry.
    """
    if not os.getenv('DISPLAY'):
        return None
    try:
        monitors = subprocess.check_output(['xrandr', '--listactivemonitors'], text=True,
                                           stderr=subprocess.DEVNULL, timeout=1)
        properties = subprocess.check_output(['xprop','-root','_NET_WORKAREA','_NET_CURRENT_DESKTOP'],
                                             text=True, stderr=subprocess.DEVNULL, timeout=1)
    except (OSError, subprocess.SubprocessError):
        return None
    screens = re.findall(r'^\s*\d+:\s+(\S+)\s+(\d+)/\d+x(\d+)/\d+([+-]\d+)([+-]\d+)', monitors, re.M)
    area = re.search(r'_NET_WORKAREA\(CARDINAL\) = ([\d, ]+)', properties)
    current = re.search(r'_NET_CURRENT_DESKTOP\(CARDINAL\) = (\d+)', properties)
    if not screens or not area:
        return None
    _, w, h, x, y = next((s for s in screens if '*' in s[0]), screens[0])
    x, y, w, h = map(int,(x,y,w,h))
    values = [int(v) for v in area[1].split(',')]
    start = int(current[1]) * 4 if current else 0
    if start + 4 > len(values):
        return None
    ax, ay, aw, ah = values[start:start+4]
    left, top = max(x, ax), max(y, ay)
    width, height = min(x+w, ax+aw)-left, min(y+h, ay+ah)-top
    return f'{left},{top},{width},{height}' if width>0 and height>0 else None


def stop(p):
    if p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=3)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def run(args, sim_args):
    folder = Path(__file__).resolve().parent
    sim = args.binary.resolve()
    scene = args.scene.resolve()
    cache = sim.parent / 'dual-rviz-meshes'
    try:
        import vtk
    except ImportError:
        cache = None
    descriptions = make_models(scene,cache)
    rclpy.init(args=[])
    try:
        with ExitStack() as stack:
            temp = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix='g1-dual-')))
            server = stack.enter_context(socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM))
            address = str(temp / 'live.sock')
            server.bind(address)
            server.setblocking(False)
            bridge = Bridge(descriptions)
            stack.callback(bridge.destroy_node)
            def process(command, **kwargs):
                child = subprocess.Popen(command, **kwargs)
                stack.callback(stop, child)
                return child

            state = []
            for name, description in zip(('follower','leader'), descriptions):
                namespace = '/dual/'+name
                params = temp / (name+'.yaml')
                params.write_text(yaml.safe_dump({'/**': {'ros__parameters': {
                    'robot_description': description, 'publish_frequency': 200.}}}))
                state.append(process([executable('robot_state_publisher','robot_state_publisher'),
                                      '--ros-args','-r','__ns:='+namespace,'--params-file',str(params),
                                      '--log-level','warn'], stdout=subprocess.DEVNULL))
            paired = args.windows == 'both'
            view = None
            if args.windows != 'none':
                env = os.environ.copy()
                env['G1_DUAL_SIDE_BY_SIDE'] = '1' if paired else '0'
                env.setdefault('QT_FONT_DPI', '96')
                env.setdefault('QT_ENABLE_HIGHDPI_SCALING','0')
                env.setdefault('QT_SCALE_FACTOR','1')
                env.setdefault('QT_AUTO_SCREEN_SCALE_FACTOR', '0')
                env.setdefault('QT_SCREEN_SCALE_FACTORS', '1')
                env.setdefault('__GL_THREADED_OPTIMIZATIONS','1')
                env.setdefault('__GL_SYNC_TO_VBLANK','0')
                view = process([executable('rviz2','rviz2'),'-d',str(folder/'transport.rviz')], env=env)
            # Do not let ROS overlay libraries override the simulation's SDK libraries.
            env = os.environ.copy()
            prefixes = [Path(p).resolve() for p in os.getenv('AMENT_PREFIX_PATH','').split(':') if p]
            original = (p for p in env.get('G1_SIM_LIBRARY_PATH','').split(':') if p)
            env['LD_LIBRARY_PATH'] = ':'.join(p for p in original
                if not any(root in Path(p).resolve().parents for root in prefixes))
            env.setdefault('OPENBLAS_NUM_THREADS','1')
            env.setdefault('OMP_THREAD_LIMIT','1')
            env['G1_DUAL_SIDE_BY_SIDE'] = '1' if paired else '0'
            env['G1_DUAL_HOLD_FINAL'] = '1' if paired and not args.close_on_finish else '0'
            if paired:
                work_area = x11_work_area()
                if work_area:
                    env['G1_DUAL_WORK_AREA'] = work_area
            command = [str(sim), '--scene', str(scene), '--telemetry-socket',address] + sim_args
            if paired:
                command.append('--viewer')
            simulation = process(command, env=env)
            while rclpy.ok():
                if select.select([server],[],[],.016)[0]:
                    packet = None
                    while True:
                        try:
                            packet = server.recv(65535)
                        except BlockingIOError:
                            break
                    if packet:
                        row = json.loads(packet)
                        if row.get('v') != 1:
                            raise ValueError('Unsupported telemetry protocol version')
                        bridge.publish(row)
                rclpy.spin_once(bridge, timeout_sec=0)
                for child in state:
                    if child.poll() is not None:
                        raise RuntimeError('A robot_state_publisher exited prematurely')
                if view and view.poll() is not None:
                    return view.returncode
                if simulation.poll() is not None:
                    bridge.report_timing()
                    if paired and simulation.returncode == 3:
                        # The native viewer returns 3 when closed during a run.
                        return 0
                    if simulation.returncode or not bridge.frames:
                        return simulation.returncode or 1
                    if paired or not view or args.close_on_finish:
                        return 0
                    # Keep rendering the completed path and the last robot pose
                    # until its RViz window is closed.
                    while rclpy.ok() and view.poll() is None:
                        rclpy.spin_once(bridge,timeout_sec=.15)
                    return view.poll() or 0
            return 0
    finally:
        if rclpy.ok():
            rclpy.shutdown()


def main():
    def interrupted(*unused):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        prog='dual_transport_rviz', description=__doc__, allow_abbrev=False,
        epilog='Simulator options include --course s|arc, --crg on|off, --duration SEC, '
               '--output CSV and --render-hz HZ.')
    windows = parser.add_mutually_exclusive_group()
    parser.set_defaults(windows='both')
    windows.add_argument('--no-gui', dest='windows', action='store_const', const='none',
                         help='Run the simulation and publish ROS topics with neither window open')
    windows.add_argument('--rviz-only', dest='windows', action='store_const', const='rviz',
                         help='Show the RViz observer with the native simulator running headless')
    windows.add_argument('--viewer', dest='windows', action='store_const', const='both',
                         help=argparse.SUPPRESS)  # Existing paired-view commands remain valid.
    parser.add_argument('--close-on-finish',action='store_true',help='Close all windows when the simulation finishes')
    parser.add_argument('--binary',type=Path,default=root/'build/dual_transport')
    parser.add_argument('--scene',type=Path,default=root/'build/g1_mj_description/dual_g1_transport.xml')
    args, extra = parser.parse_known_args()
    if '--telemetry-socket' in extra:
        parser.error('The RViz session manages its own telemetry socket')
    if '--output' not in extra:
        extra += ['--output','/tmp/g1-dual-transport.csv']
    try:
        return run(args, extra)
    except KeyboardInterrupt:
        return 130


if __name__ == '__main__':
    sys.exit(main())
