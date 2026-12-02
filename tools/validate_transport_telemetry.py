"""Cross-check observer snapshots against independent 500 Hz physical telemetry."""
import csv
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile


def finite_point(point):
    return isinstance(point, list) and len(point) == 3 and all(math.isfinite(x) for x in point)


def check_mpc(robot):
    assert abs(robot["zmp_plan_dt"] - .1) < 1e-10
    if robot["mpc_status"] != 0:
        assert robot["zmp_command"] is None and robot["com_command"] is None
        assert robot["zmp_mpc_origin"] is None and robot["com_mpc_origin"] is None
        assert not robot["zmp_plan"] and not robot["com_plan"]
        return False
    for field in ("zmp", "com"):
        assert finite_point(robot[field + "_command"])
        assert finite_point(robot[field + "_mpc_origin"])
        path = robot[field + "_plan"]
        assert len(path) == 20 and all(finite_point(p) for p in path)
    # The first optimal input is held over 100 ms. Its 2 ms WBC ZMP
    # command must be 2% of the displacement to that first horizon point.
    for start, command, first in zip(robot["zmp_mpc_origin"], robot["zmp_command"], robot["zmp_plan"][0]):
        assert abs(command - (start + .02*(first-start))) < 3e-8
    return True


def validate(binary):
    frames = []
    with tempfile.TemporaryDirectory(prefix="g1-observer-test-") as tmp, socket.socket(
            socket.AF_UNIX, socket.SOCK_DGRAM) as receiver:
        path = str(Path(tmp) / "live.sock")
        receiver.bind(path)
        receiver.settimeout(.1)
        log = Path(tmp) / "physics.csv"
        with (Path(tmp) / "run.log").open("w+") as output:
            proc = subprocess.Popen([binary, "--course", "arc", "--duration", "5", "--output",
                                     str(log), "--telemetry-socket", path], stdout=output,
                                    stderr=subprocess.STDOUT, cwd=tmp,
                                    env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_THREAD_LIMIT="1"))
            try:
                while True:
                    try:
                        frames.append(json.loads(receiver.recv(65536)))
                    except socket.timeout:
                        if proc.poll() is not None:
                            break
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
            if proc.returncode:
                output.seek(0)
                raise RuntimeError(output.read()[-1500:])
        with log.open() as f:
            recorded = {round(float(row["time"]), 5): row for row in csv.DictReader(f)}
    assert frames and frames[-1]["t"] > 4.9
    previous = -1
    plan_seen = [False, False]
    moving_preview = [False, False]
    phases = [set(), set()]
    for frame in frames:
        assert frame["v"] == 1 and frame["t"] > previous
        previous = frame["t"]
        row = recorded[round(previous, 5)]
        assert abs(float(row["box_x"]) - frame["box"][0]) < 1e-6
        assert abs(float(row["follower_crg_yaw_ref"]) - frame["crg_yaw"]) < 1e-7
        for r, (name, robot) in enumerate(zip(("follower", "leader"), frame["robots"])):
            phases[r].add(robot["phase"])
            assert robot["support"] in (("left", "right") if robot["phase"] == "SingleSupport" else ("both",))
            if check_mpc(robot):
                start, end = robot["zmp_mpc_origin"], robot["zmp_plan"][-1]
                moving_preview[r] |= abs(start[1] - end[1]) > .05
                # Both plans are in the same world frame as each floating base.
                assert abs(robot["com_command"][0] - robot["base"][0]) < .2
                assert .55 < robot["com_command"][2] < .95
                assert abs(robot["zmp_command"][0] - robot["base"][0]) < .3
            assert abs(float(row[name + "_waist_yaw"]) - robot["waist"]) < 1e-7
            assert len(robot["joints"]) == 37 and abs(robot["joints"]["waist_yaw_joint"] - robot["waist"]) < 1e-7
            for side, prefix in enumerate(("fl", "fr") if r == 0 else ("ll", "lr")):
                assert abs(float(row[prefix + "_foot_load"]) - robot["feet"][side]["f"][2]) < 1e-3
                foot = robot["feet"][side]
                wbc_ok = int(row[name + "_qp"]) == 0
                for field in ("wbc_f", "wbc_p", "estimated_f", "estimated_p"):
                    assert finite_point(foot[field]) if wbc_ok else foot[field] is None
                if wbc_ok:
                    # WBC swing wrench is constrained to zero in SingleSupport.
                    if robot["phase"] == "SingleSupport" and robot["support"] != ("left", "right")[side]:
                        assert max(map(abs, foot["wbc_f"])) < 1e-5
                    assert abs(foot["wbc_p"][0] - float(row[prefix + "_foot_x"])) < .08
                for axis, force in zip(("x", "y", "z"), robot["hands"][side]):
                    assert abs(float(row[prefix + "_f" + axis]) - force) < 1e-5
            if min(foot["f"][2] for foot in robot["feet"]) > 1:
                total = sum(foot["f"][2] for foot in robot["feet"])
                for axis in (0, 1):
                    cop = sum(foot["p"][axis]*foot["f"][2] for foot in robot["feet"]) / total
                    assert abs(cop - robot["zmp"][axis]) < 1e-6
            expected_course_center = -.52 if r == 0 else .52
            for side, x, y, z, yaw in robot["plan"]:
                assert side in (0, 1) and abs(x - expected_course_center) < .3
                assert abs(y) < .25 and abs(z) < .05 and math.isfinite(yaw)
                plan_seen[r] = True
    assert all(plan_seen), "Expected actual upcoming landings for both G1s"
    assert all(moving_preview), "Expected distinct optimized ZMP predictions during walking"
    assert all({"Standing", "Starting", "SingleSupport"} <= robot_phases for robot_phases in phases)
    print(f"Verified {len(frames)} dual-robot frames with physical contact and optimized 2 s MPC previews")


if __name__ == "__main__":
    validate(str(Path(sys.argv[1]).resolve()))
