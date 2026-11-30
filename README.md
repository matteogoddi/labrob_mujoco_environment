# Portable Control Framework for G1 Algorithm Development and Hardware Validation

> Docker deployment tests: the development laptop (13th Gen Intel Core i7 + RTX 3070 Ti) and workstation (AMD Ryzen 5 7500F + RTX 5060) both sustained 60 Hz. The integrated-graphics laptop ran at about 20 Hz and Windows with WSL2 at about 40 Hz. For deployment, use a laptop or desktop with a dedicated NVIDIA GPU and its driver installed.

MuJoCo and the physical G1 share a ROS 2 Foxy RViz interface and a Linux x86-64 Docker image, `g1-experiment:foxy`. The image includes MuJoCo, ROS and the Unitree SDK. The repository includes HPIPM and BLASFEO.

## 1. Install Docker and configure NVIDIA support

On Ubuntu, install Docker Engine from its official APT repository. If Docker is already installed, start with the `hello-world` check. [Install using the apt repository](https://docs.docker.com/engine/install/ubuntu/#install-using-the-apt-repository)

```bash
# Add the Docker signing key
sudo apt update
sudo apt install ca-certificates curl
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc

# Register the repository
sudo tee /etc/apt/sources.list.d/docker.sources <<EOF
Types: deb
URIs: https://download.docker.com/linux/ubuntu
Suites: $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}")
Components: stable
Architectures: $(dpkg --print-architecture)
Signed-By: /etc/apt/keyrings/docker.asc
EOF
sudo apt update
```

```bash
# Install Docker Engine and its plugins
sudo apt install docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin

# Verify the installation
sudo docker run hello-world
```

```bash
# Clone the experiment branch
git clone --b dai-Experiment https://github.com/matteogoddi/labrob_mujoco_environment.git
cd labrob_mujoco_environment

# On native Linux with an NVIDIA GPU
./scripts/setup-docker-nvidia
```

When setup finishes without errors, continue to section 2. On the first simulation launch, an `OpenGL renderer:` line naming your NVIDIA GPU confirms that the simulation uses GPU acceleration.

## 2. Build and run the MuJoCo simulation

Open two terminals on the graphical desktop, both at the same repository root.

```bash
# Terminal 1 (host) — build the image and enter the container
./scripts/g1-docker build
./scripts/g1-docker run sim
```

```bash
# Terminal 1 (container) — compile the source and launch RViz
build && rviz
```

```bash
# Terminal 2 (host) — join the same container
./scripts/g1-docker run sim
```

```bash
# Terminal 2 (container)
sim
```

After editing the planner or whole-body controller (WBC) on the host, press `Ctrl+C` in terminal 2 to stop MuJoCo, then rebuild and restart it. RViz can stay open.

```bash
build && sim
```

Terminal 1 reports the active device under `OpenGL renderer`. A value of `llvmpipe` or `softpipe` indicates software rendering. Stop both programs before exiting the first container shell.

## 3. Connect and test a physical G1

After building the source in section 2, connect the G1 to a native Linux host over Ethernet. Configure the wired interface on the robot's subnet.

```bash
# Run in both host terminals
./scripts/g1-docker run robot

# If several wired interfaces are active, identify the robot-facing interface
# and specify it in both terminals (replace enp3s0 with its name).
# ip -br addr
# ./scripts/g1-docker run robot enp3s0
```

```bash
# Terminal 1 (container) — observe Mode 5 feedback
rviz
```

Confirm that the joint motion in RViz matches the robot and that the status reads `Dex3 left live, right live`. RViz uses Mode 5 feedback mapping by default and displays the Model 13 mesh. The `pelvis` frame shows relative pose. To interpret foot height above the ground, verify the base transform and confirm physical foot contact.

**Mode 5 suspended arm test.** Keep the robot fully supported by the hoist. Start with the firmware in its zero-torque state, clear the area around both arms, stop other controllers and station an operator at the physical emergency stop. Releasing the motion service can remove whole-body support.

```bash
# Terminal 2 (container)
robot
```

| Key in the controller | Action |
| --- | --- |
| `d`, then `y` separately | Request Develop mode. |
| `1` | Wait for `Develop verified. Arms idle.` before pressing this key. The four-second arm movement completes the current Mode 5 test. |
| Space, `x`, `Esc` or `Ctrl+C` | Request a software stop. Use the physical emergency stop in an emergency or if communication is lost. |
| `r`, then `y` separately | Hand back control while ready or holding. Keep the hoist loaded and verify the restored service and posture at the robot. If the robot started in Develop mode, use its remote to recover. |

For the hardware handoff procedure, see the [Unitree deployment guide](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/deploy/deploy_real/README.md#startup-process).

**Mode 13 hardware only.** Keep the hoist loaded and confirm the Develop mode handoff for the installed firmware at the robot before starting this WBC experiment. The controller checks the machine mode and verifies that the motion service has released control.

```bash
# Terminal 1 (container)
rviz hardware_mode:=13
```

```bash
# Terminal 2 (container)
robot --mode13
```

On the gamepad, press `A` for initial IMU calibration, `X` for center-of-mass feedback, `B` to change walking state and `Y` to exit.

## 4. Six staged actions in MuJoCo

Focus the **MuJoCo window**, press the key shown in its title and wait for the next prompt. The full sequence below runs in simulation.

| Key | Action | What to check |
| --- | --- | --- |
| 1 | Open both arms slightly. | The palms clear the hips before the fingers move. |
| 2 | Close both Dex3 hands. | Both sets of fingers curl into fists. |
| 3 | Raise both forearms slowly. | The forearms finish pointing forward and level. |
| 4 | Enter PD standing with both feet planted. | Inspect sole placement relative to the ground before switching control. |
| 5 | Switch to WBC standing. | Check balance, support forces and desired versus measured positions. |
| 6 | Shift weight and walk forward. | Follow the support change, planned footprints and lateral ZMP tracking. |

## 5. Read the RViz simulation display

Simulation uses the `world` fixed frame. Toggle groups under **Displays → Walking diagnostics → Namespaces**. Force arrows start at the application point and point along the force. **100 N = 10 cm**.

| Marker | Namespace | Meaning |
| --- | --- | --- |
| Pink arrows | `contact` | MuJoCo contact forces. One sole can have several contact points. |
| Cyan arrows | `wbc` | Resultant support force commanded by WBC for each foot. |
| Purple arrows | `estimated` | Foot support force estimated by the residual estimator. |
| Red arrows | `external` | External force applied to a simulated body, such as a torso push. |
| Large translucent orange dots | `desired_com`, `desired_left_foot`, `desired_right_foot` | Desired center of mass (CoM) and sole positions. |
| Small cyan dots | `feedback_com`, `feedback_left_foot`, `feedback_right_foot` | Measured positions. The gap to each orange dot shows tracking error. |
| Green dot and line | `current_com`, `mpc_com` | Filtered CoM used by MPC and its predicted trajectory. |
| Yellow dot and line | `current_zmp`, `mpc_zmp` | Filtered zero moment point (ZMP) and its predicted trajectory. |
| Blue and orange rectangles | `planned_left`, `planned_right` | Planned sole placement and orientation. Blue is left, orange is right. |

The white label gives gait phase, support side and simulation time. **Compare TF frames** overlays the `wbc_*` frames. On hardware, the orange skeleton shows commanded joint positions and purple cubes mark available foot targets relative to the pelvis.

**Right-hand plots** show the last 10 seconds. Select a signal and, for joint data, a motor. Orange dashed is the reference or command. Cyan solid is feedback. For `ZMP Y`, compare the lateral reference with the ZMP from simulated ground contact (net normal force above 1 N). For `Joint torque`, compare WBC torque with applied actuator torque. Joint angle and velocity show measured state in simulation. A dash means the sample is unavailable.
