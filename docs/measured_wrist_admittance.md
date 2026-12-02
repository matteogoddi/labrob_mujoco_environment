# 实际双腕反馈版 CRG

`--torso-compliance-wbc-test` 现在使用实际手腕的平移位置和速度，不再把内部虚拟弹簧积分状态作为手腕控制命令。当前仅接入 MuJoCo，拒绝 `--robot`；手腕姿态导纳、真实传感器接入和双手刚性搬运物体约束不在本次修改范围内。

## 控制关系

每只手均在世界坐标系计算：

```text
e     = p_wrist_actual - p_wrist_nominal
edot  = v_wrist_actual - v_wrist_nominal
F     = [S * (wrench - wrench_ref)].head(3)
a_rel = M^-1 * (F - D * edot - K * e)
a_cmd = a_nominal + a_rel
```

这里的位置来自 `left/right_wrist_yaw_joint` 的正运动学，速度来自该帧的 `LOCAL_WORLD_ALIGNED` 雅可比乘实际 `qdot`。不使用手腕位置指令差分来代替实际速度，也不要求测量实际加速度。

饱和时，先将力对应的平衡位移 `K^-1 F` 限制在原来的位移范围内，再计算反馈；相对加速度另有默认每轴 ±2 m/s² 的限幅。实际误差不被裁剪，因此被推到范围外仍会得到回位反馈。位移范围是平衡点/预测值限制，不是保证机器人绝不越过的硬工作空间约束。

## 名义位置从哪里来

柔顺启动、力参考冻结时，用当前双腕位置校准一次名义腕点。保存的是腕点相对“计划重心位置＋未叠加柔顺的计划躯干朝向”的固定偏置。

之后：

- 名义腕点随计划重心平移和计划躯干旋转移动。
- 名义速度包含 `omega × r`；名义加速度包含角加速度和向心项。
- 实际躯干摇摆、实际手臂偏移都保留在总手腕误差中，不会被每拍重设名义位置抵消。
- 沿用原有循环时序：WBC 更新、物理步进、采集状态、CRG 更新，命令在下一控制拍使用。计划参考向前推进一个采样周期，与物理步进后的状态对齐。

因此外力卸载后，仍有保留的回位基准；正常计划行走本身不是柔顺误差。

## CRG 分配与 WBC 接口

CRG 每拍从实际误差出发作一步预测，用于原有躯干角度 QP 和步态输入。滤波仅作用于这条分配/步态分支，不过滤直接反馈加速度，也不将预测状态带入下一拍的手腕动力学。

躯干角度 QP、`rho`、角度边界及躯干参考滤波保留。`rho` 是躯干运动的分配偏好，不保证真实运动严格按比例分配。

WBC 使用完整手腕雅可比和完整 `Jdot*qdot` 跟踪 `a_cmd`，躯干任务同时提供上述分配目标。不能再减去一次躯干贡献，也不能再次叠加旧手臂残差 PD，否则会重复分配/反馈。实际导纳的实现精度仍受 WBC 软任务权重、模型误差和约束影响。

完整手腕任务会占用基座/腿部自由度。测量反馈模式单独提高重心任务权重，系数为 `WholeBodyControllerParams::measured_wrist_com_weight_scale`，当前为 100；旧的手臂残差模式不变。这不是严格的任务优先级或稳定性证明。

步行验证还修正了 WBC 的一个接触约束问题：腾空脚的接触力已有等式约束固定为零，不再同时添加冗余的零裕量摩擦不等式。支撑脚仍有完整摩擦约束，关节限制与浮动基动力学等式不变；求解器仍使用原始收敛精度，不接收未收敛结果。测试覆盖双支撑、左右单支撑和无支撑，以及新旧手腕接口。

| 输出 | 测量反馈模式中的含义 |
| --- | --- |
| `left/right_wrist_acceleration_world` | 实际发送给 WBC 的世界系加速度 |
| `delta_ddxc_left/right` | 实际误差算出的相对加速度 |
| `delta_xc_left/right` | 从本拍测量出发的一步相对位移预测，经过边界限制 |
| `delta_xc_*_filtered` | 用于躯干分配和步态输入的滤波预测 |
| `delta_x_*_arm` | 保留的位置分解诊断，不再作为手腕控制目标 |
| `delta_dx_*_arm` / `delta_ddx_*_arm` | 测量反馈模式置零，防止误用预测值差分 |
| `x_*_ref_world.head(3)` | 世界系一步位置预测，仅用于诊断 |

`computeQuasiStaticCompliance` 和旧的 `computeArmCompliance` 保留给数值对照；库参数 `use_measured_wrist_state=false` 维持旧调用兼容。主程序的 WBC 实验明确启用测量反馈，缺失或无效状态会报错，不会偷偷退回虚拟积分。

## 验证与使用

```bash
cmake --build build -j2
ctest --test-dir build --output-on-failure

# 站立：双手各 4 N，4 秒开始，3 秒作用窗口，之后观察卸载。
./build/main --sim --use-mujoco-step \
  --torso-compliance-wbc-test --wbc-use-interaction-wrench \
  --crg-rho 0.5 --external-left-fx 4 --external-right-fx 4 \
  --external-force-start 4 --external-force-ramp 0.5 \
  --external-force-duration 3 --stop-time 10
```

测试覆盖：固定真实手腕时不累积虚拟位移、相同外力下实际位置/速度改变输出、力参考扣除、理想执行下的平衡与卸载回位、名义平移/旋转、限幅、无效输入拒绝、躯干分配不重复扣除、真实 WBC 的加速度接口及完整运动学。理想执行测试不等同于物理机器人性能测试。

站立实验可用分段世界系 X 方向外力，每手每段支持 `[-8, 8] N`；启用步态测试时仍只允许 `[0, 8] N`。例如先站立 4 秒，再双手各向后施力 10 秒，卸载恢复 3 秒，再向前施力 10 秒，最后观察卸载 4 秒：

```bash
./build/main --sim --use-mujoco-step \
  --torso-compliance-wbc-test --wbc-use-interaction-wrench \
  --crg-rho 0 --external-force-start 4 --external-force-ramp 0 \
  --external-fx-segment 10 -4 -4 \
  --external-fx-segment 3 0 0 \
  --external-fx-segment 10 4 4 --stop-time 31
```

每段参数依次为“持续秒数、左手 Fx、右手 Fx”，不能同时使用 `--external-force-duration` 或 `--external-left/right-fx`。默认朝向下负 X 向后、正 X 向前；分段边界直接切换，`--external-force-ramp` 只影响整个序列首次加载和最终卸载。`rho=0` 取消躯干柔顺分配，不是硬锁定腰关节。

上述时序为 4–14 秒后拉、14–17 秒零外力、17–27 秒前推、27–31 秒卸载观察。去掉 `--use-mujoco-step` 可打开窗口：左手蓝色、右手橙色细箭头表示外力，箭尾的小圆点标明实际施力点（手腕刚体质心）；箭头长度随力大小变化，零外力且零力矩时箭头和圆点隐藏。中间增加的是完整的零外力等待段，加载和卸载仍为阶跃。

窗口默认使用 `--robot-opacity 0.15`，降低机器人本体对力箭头的遮挡。该参数为不透明度倍率：`0` 隐藏本体，`0.1` 更透明，`0.5` 更实，`1` 恢复模型原始不透明度；地面、箭头和施力点标记不受影响。力箭头宽度已从 0.004 m 调至 0.008 m，力矩箭头从 0.003 m 调至 0.006 m。

施力点使用半径 0.014 m 的不透明亮黄色圆球，与蓝/橙箭头区分。左右拇指尖端的红/绿抓取位置小球隐藏（`r1_left_hand_grasp`、`r1_right_hand_grasp` 的 site 不透明度设为 0）；左右拇指、食指和中指的橙色碰撞显示层也设为透明。手指本身的外观模型、接触点/接触力显示、site 定义及实际碰撞计算保留。

2026-09-09 验证结果：编译通过，CTest 8/8 通过，原有独立躯干 QP 验证通过；零外力、双手各 4 N、左右 4/2 N 的 10 秒站立仿真正常结束。以下 40 秒直行仿真完成 8 步及卸载观察，无 WBC 求解失败，双腕相对名义位置的最大误差范数约 7.52 mm：

```bash
./build/main --sim --use-mujoco-step --gait-from-crg \
  --torso-compliance-wbc-test --wbc-use-interaction-wrench \
  --crg-rho 0.5 --crg-admittance-scale 0.25 \
  --external-force-start 4 --external-force-ramp 2 \
  --external-fx-segment 24 5 5 --stop-time 40
```

这些是上述参数下的仿真结果，不代表转弯、任意外力、刚性协同搬运物体或真机都已经验证。不能用原先虚拟轨迹版的步行图表替代新版验证。测量版在连续 20 拍 WBC 求解失败、实际腕点误差超过 15 cm 或状态无效时停止实验并返回失败；不要绕过这些检查上真机。

默认命令不保存或覆盖旧实验日志。需要保存时可显式添加 `--auto-save-logs`：沿用项目既有 `/tmp` 日志行为，**会覆盖同名旧日志**，其中新增 `crg_measured_wrist_state.txt`，按列名记录每只手的实际位置/速度、名义位置/速度/加速度和最终加速度命令。`compliance_test_metadata.txt` 记录控制模式；测量模式下 WBC 手腕位置日志是绝对世界坐标，不再是旧版的手臂残差坐标。
