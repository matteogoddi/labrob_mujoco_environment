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
    for frame in frames:
        assert frame["v"] == 1 and frame["t"] > previous
        previous = frame["t"]
        row = recorded[round(previous, 5)]
        assert abs(float(row["box_x"]) - frame["box"][0]) < 1e-6
        assert abs(float(row["follower_crg_yaw_ref"]) - frame["crg_yaw"]) < 1e-7
        for r, (name, robot) in enumerate(zip(("follower", "leader"), frame["robots"])):
            assert abs(float(row[name + "_waist_yaw"]) - robot["waist"]) < 1e-7
            assert len(robot["joints"]) == 37 and abs(robot["joints"]["waist_yaw_joint"] - robot["waist"]) < 1e-7
            for side, prefix in enumerate(("fl", "fr") if r == 0 else ("ll", "lr")):
                assert abs(float(row[prefix + "_foot_load"]) - robot["feet"][side]["f"][2]) < 1e-3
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
    print(f"Verified {len(frames)} measured frames against MuJoCo telemetry")


if __name__ == "__main__":
    validate(str(Path(sys.argv[1]).resolve()))
