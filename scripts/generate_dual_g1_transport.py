#!/usr/bin/env python3
"""Build a dual-floating-G1 MJCF using the same body, motors and soles as the single-G1 experiment."""
import argparse
from copy import deepcopy
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET


MODELS = Path(__file__).resolve().parents[1] / "g1_mj_description"
BASE_Z = 0.7246
BASE_X = 0.52
# FK of the selected pregrasp posture, including a 95 mm wrist-to-grasp-center offset.
GRIP_X = 0.20898260
GRIP_Y = 0.146752
GRIP_Z = 0.69368948 + (BASE_Z - 0.72)
JAW_AT_CONTACT = 0.008


def pose(side):
    sign = 1 if side == "left" else -1
    return {"hip_pitch": -0.44, "hip_roll": sign * 0.04, "knee": 0.95,
            "ankle_pitch": -0.49, "ankle_roll": -sign * 0.07,
            "shoulder_pitch": -0.30, "shoulder_roll": sign * 0.05, "elbow": 0.8}


def gripper(wrist, side, actuators, trim_color):
    sign = 1 if side == "left" else -1
    # The hand frame is horizontal at the initial arm configuration. A real slider
    # on either side presses a pad against one vertical face of a rectangular rail.
    for child in list(wrist):
        if child.tag == "body" or "_palm_" in child.get("mesh", ""):
            wrist.remove(child)
    hand = ET.SubElement(wrist, "body", name=side + "_gripper", pos="0.095 0 0",
                         quat=f"0.96674661 {-sign * 0.03745426} -0.25173224 {sign * 0.02508077}")
    # A passive two-axis mounting through the grip center lets the vertical
    # contact faces align during stepping. Yaw remains coupled to the wrist.
    for angle, axis in (("roll", "1 0 0"), ("pitch", "0 1 0")):
        ET.SubElement(hand, "joint", name=f"{side}_gimbal_{angle}", type="hinge", axis=axis,
                      range="-.7 .7", damping=".04", stiffness="0", armature=".001")
    ET.SubElement(hand, "site", name=side + "_grip_center", size="0.003", rgba="1 .7 0 1")
    ET.SubElement(hand, "geom", type="box", pos="-.040 0 0", size=".016 .032 .014",
                  mass=".095", contype="0", conaffinity="0", rgba=trim_color)
    for jaw, direction in (("plus", 1), ("minus", -1)):
        name = f"{side}_jaw_{jaw}"
        slider = ET.SubElement(hand, "body", name=name, pos=f"0 {direction * 0.023} 0")
        ET.SubElement(slider, "joint", name=name, type="slide", range="0 .017",
                      axis=f"0 {-direction} 0", damping="4", armature="0.008")
        ET.SubElement(slider, "geom", name=name + "_pad", type="box", size=".023 .006 .014",
                      mass=".030", contype="4", conaffinity="2", friction=".9 .002 .0001",
                      condim="4", solref=".008 1", solimp=".90 .98 .0008", priority="2",
                      rgba=".17 .20 .17 1")
        ET.SubElement(actuators, "position", joint=name, name=name,
                      kp="1800", ctrlrange="0 .017", forcerange="-18 18")


def add_robot(root, source, prefix, direction):
    robot = deepcopy(source.find("worldbody/body"))
    quat = "1 0 0 0" if direction == 1 else "0 0 0 1"
    robot.set("pos", f"{-direction * BASE_X} 0 {BASE_Z}")
    robot.set("quat", quat)
    actuator = ET.Element("actuator")
    joint_angles = {}
    trim_color = ".12 .54 .85 1" if direction == 1 else ".87 .30 .13 1"
    torso = robot.find(".//body[@name='torso_link']")
    for geom in torso.findall("geom"):
        if geom.get("mesh") == "torso_link":
            geom.set("rgba", trim_color)
    for side in ("left", "right"):
        wrist = robot.find(f".//body[@name='{side}_wrist_yaw_link']")
        gripper(wrist, side, actuator, trim_color)
        joint_angles.update({f"{side}_{joint}_joint": q for joint, q in pose(side).items()})
    for motor in source.find("actuator"):
        if "_hand_" not in motor.get("joint"):
            actuator.append(deepcopy(motor))
    sensor = deepcopy(source.find("sensor"))
    qpos = []
    for joint in robot.iter("joint"):
        name = joint.get("name")
        if joint.get("type") == "free":
            qpos.extend((robot.get("pos"), quat))
        else:
            if "_jaw_" not in name and "_gimbal_" not in name:
                # Simplified reflected motor inertia (kg m²), used consistently
                # by the simulated plant and the armature map passed to the WBC.
                joint.set("armature", ".015")
                if any(part in name for part in ("elbow", "shoulder", "wrist")):
                    joint.set("damping", ".3")
            qpos.append(str(JAW_AT_CONTACT if "_jaw_" in name else joint_angles.get(name, 0)))
    # Mesh and default-class names are shared. Bodies, joints, actuators, sensors
    # and their references are unique even when using two instances of one MJCF.
    for section in (robot, actuator, sensor):
        for node in section.iter():
            for attr in ("name", "joint", "site"):
                if attr in node.attrib:
                    node.set(attr, prefix + node.get(attr))
    root.find("worldbody").append(robot)
    root.find("actuator").extend(actuator)
    root.find("sensor").extend(sensor)
    return qpos


def generate(path, payload_mass):
    if not math.isfinite(payload_mass) or payload_mass <= 0:
        raise ValueError("payload mass must be positive and finite")
    source = ET.parse(MODELS / "g1_29dof_with_hand.xml").getroot()
    root = ET.Element("mujoco", model="dual_g1_transport")
    ET.SubElement(root, "compiler", angle="radian", meshdir=os.path.relpath(MODELS / "meshes", path.parent))
    ET.SubElement(root, "option", timestep=".001", integrator="implicitfast", solver="Newton",
                  cone="elliptic", iterations="60", impratio="5", noslip_iterations="2")
    ET.SubElement(root, "statistic", extent="1.8", center="0 0 0.65")
    root.append(deepcopy(source.find("default")))
    assets = deepcopy(source.find("asset"))
    for mesh in list(assets):
        if "_hand_" in mesh.get("name", ""):
            assets.remove(mesh)
    root.append(assets)
    ET.SubElement(assets, "texture", type="2d", builtin="checker", name="tiles", width="160", height="160",
                  rgb1=".36 .39 .42", rgb2=".52 .55 .57")
    ET.SubElement(assets, "material", name="ground", texture="tiles", texrepeat="2 2", texuniform="true")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0 0 3", dir="0 0 -1", directional="true")
    ET.SubElement(world, "geom", type="plane", name="floor", size="0 0 .05", material="ground",
                  contype="1", conaffinity="3")
    ET.SubElement(root, "actuator")
    ET.SubElement(root, "sensor")
    qpos = add_robot(root, source, "r1_", 1) + add_robot(root, source, "r2_", -1)
    box = ET.SubElement(world, "body", name="carry_box", pos=f"0 0 {GRIP_Z}")
    ET.SubElement(box, "freejoint", name="carry_box_free")
    # The four horizontal, rectangular rails have vertical
    # contact faces. With open jaws the freely suspended payload falls under gravity.
    # Bit 2 is the load, bit 4 the gripper pads. Floor accepts bit 2; all
    # robot meshes other than the pads cannot support the load in this experiment.
    ET.SubElement(box, "geom", name="carry_box_geom", type="box", size=".169 .19 .048",
                  mass=str(payload_mass * 13 / 15), contype="2", conaffinity="4", rgba=".74 .45 .17 1")
    rails = []
    for rid, direction in (("r1", 1), ("r2", -1)):
        for side, sign in (("left", 1), ("right", -1)):
            name = f"{rid}_{side}"
            rail_x, rail_y = -direction * GRIP_X, direction * sign * GRIP_Y
            pos = f"{rail_x} {rail_y} 0"
            ET.SubElement(box, "geom", name=name + "_rail", type="box", pos=pos, size=".041 .009 .020",
                          mass=str(payload_mass / 75), contype="2", conaffinity="4", friction=".9 .002 .0001",
                          rgba=".32 .36 .38 1")
            rails.append((name, rail_x, rail_y))
            ET.SubElement(box, "site", name=name + "_rail_center", pos=pos, size=".003", rgba="0 .7 1 1")
    # End collars extend sideways only. A 6 mm nominal axial clearance lets
    # the pad slide before touching a physical stop. Neither collar extends
    # above or below the rail to catch a falling load.
    for name, rail_x, rail_y in rails:
        for i, end in enumerate((-1, 1)):
            collar_pos = f"{rail_x + end * .032} {rail_y} 0"
            ET.SubElement(box, "geom", name=f"{name}_rail_flange_{i}", type="box",
                          pos=collar_pos, size=".003 .023 .018", mass=str(payload_mass * .01),
                          contype="2", conaffinity="4", rgba=".35 .36 .38 1")
    # Zero-mass paint faces the top camera and points along the load's +X axis.
    for x, y, half_length, angle in ((-.008, 0, .108, 0), (.077, .015, .029, -.58),
                                      (.077, -.015, .029, .58)):
        ET.SubElement(box, "geom", type="box", pos=f"{x} {y} .0482", mass="0", group="1",
                      size=f"{half_length} .006 .00025", euler=f"0 0 {angle}",
                      contype="0", conaffinity="0", rgba=".97 .95 .78 1")
    qpos.extend((box.get("pos"), "1 0 0 0"))
    ET.SubElement(ET.SubElement(root, "keyframe"), "key", name="pregrasp", qpos=" ".join(qpos))
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--payload-mass", type=float, default=.4, metavar="KG",
                        help="mass of the free box including its four rails and collars (default: 0.4 kg)")
    args = parser.parse_args()
    generate(args.output.resolve(), args.payload_mass)
