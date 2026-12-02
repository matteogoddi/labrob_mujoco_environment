# 双 G1 的 S 弯搬运与实时 RViz

在版本 2 的仿真仓库根目录执行以下命令。蓝色 G1 是使用 CRG 的 follower，橙色 G1 是使用常规 WBC 的 leader。两台机器人面对面，沿同一条路线分别前进和后退。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target dual_transport -j4
./scripts/dual_transport_rviz
```

启动脚本会加载本机 ROS 2 Foxy，首次运行构建右侧绘图面板，并打开 RViz。RViz 所需组件包括 ros-foxy-rviz2、robot_state_publisher、rviz_common、pluginlib、ROS Python 消息包与 Qt5 开发库。仿真本体使用原有 MuJoCo/WBC 环境。下面几个入口可以分别启动原生窗口、同时观察两个窗口，或做 CRG 对照。

```bash
./build/dual_transport --course s --viewer --crg on --output /tmp/g1-s.csv
./scripts/dual_transport_rviz --viewer --output /tmp/g1-s-rviz.csv
python3 scripts/compare_dual_transport.py --course s --output build/dual-s-comparison
```

`--course arc` 运行原先的 18 秒单弯。原生窗口接受 `--render-hz`，`--duration` 可以截短实验。RViz 在完整仿真结束后可保留最终画面和轨迹，添加 `--close-on-finish` 会随仿真退出。`--no-gui` 启动同样的 ROS 数据发布，适合无桌面的工具订阅。仿真输出的 CSV 保留 500 Hz 控制数据。`--poses` 可另存 S 弯的 125 Hz 实测位姿。

## 观察量

- 两机模型、夹爪开度、腰关节角与箱体位姿都来自当前 MuJoCo 状态。四手夹持由夹爪对把手的有限法向力和摩擦产生。箱体有六个自由度，仿真启动时检查机器人与箱体的等式约束数量为零。
- 四根足力箭头显示地面对脚的三维合力，两个 ZMP 标记分别从对应机器人的足底接触合力与对地面原点的总力矩计算。无有效竖直载荷时隐藏该机 ZMP。折线足印取自此刻步行控制器已经规划的后续落脚，会随重规划更新。
- 箱体轨迹绘制实测位置。质心随左右换脚叠加横摆；配对报告的俯视图同时保留瞬时轨迹与一个步态周期内的平均路径，两轴使用相同长度比例。
- 右侧腕力曲线显示箱体作用在两台 G1 各自左右手上的合力，可在合力大小和世界系 Fx/Fy/Fz 间切换。腰部图把两台实测腰关节角与 follower 的 CRG 附加偏航角分开绘制，角度单位为度。图形时间轴为仿真时间。
- 本地观测使用非阻塞 Unix 数据报，慢速观察者可以跳帧。物理积分仍为每 1 ms 一步，WBC 每 2 ms 更新。原生窗口的绘图频率、新姿态频率与仿真时间推进倍率分别统计。桌面显示器自身的刷新率决定最终可见的刷新上限。

## 路线与配对实测

默认实验持续 55 秒。两机从把手已对齐的抓姿建立接触，2.2 s 启动，12 s 和 36 s 切换转向方向，最后 10 s 的行走命令逐步减小，49.3 s 发出停车命令。在换脚过程中，两机的落脚目标围绕同一个箱体中心和各自的支撑脚计算。S 工况使用 0.270 m 的名义站宽，两台 WBC 都提高了质心跟踪权重。右机始终使用常规姿态控制，左机用实际腕部接触反力生成 CRG 参考。两组对照的步态命令、WBC 权重与初始状态相同。旧单弯的足步与控制参数由 `--course arc` 保留。

| 0.40 kg 箱体 | 关闭 follower CRG | 开启 follower CRG |
|---|---:|---:|
| 箱体前进 | 75.74 cm | 75.77 cm |
| 一个步态周期平均后的航向上升 / 回转幅度 | 14.72° / 21.61° | 14.91° / 22.38° |
| 平均路线向两侧行进的最大幅度 | 9.42 cm / 4.74 cm | 9.18 cm / 4.73 cm |
| 实际腰关节角峰峰值 | 12.28° | 8.19° |
| CRG 附加躯干偏航参考最大绝对值 | 0° | 1.27° |
| 对抗偏航力矩 RMS | 0.909 N·m | 0.657 N·m |
| 对抗偏航力矩瞬时峰值 | 4.666 N·m | 4.785 N·m |
| 四手同时双侧受压比例 | 99.95% | 99.99% |
| 最大把手相对偏移 | 8.71 mm | 6.50 mm |

每台 G1 都记录到 22 次实际摆脚。两组均完成停车，箱体全程离地，WBC 失败采样数为零。原 18 s 单弯中开启 CRG 时的腰关节峰峰值为 3.70°。在较长的 S 路线上，匹配对照显示开启 CRG 降低了对抗偏航力矩 RMS（27.7%）和腰部总摆幅，瞬时力矩峰值增大约 2.6%。这些量分别反映整个转向窗口的对抗载荷、单个尖峰和实际关节运动。

离线曲线的平均路径使用居中 4.2 秒窗口；实时 RViz 使用过去 4.2 秒的实测位置。实时平均线在第一个完整窗口后出现，转向响应比瞬时轨迹慢约半个窗口。足印、力矢量、ZMP 和腕力曲线显示实时样本。

[关闭/开启 CRG 的配对曲线](../reports/dual_g1_s/comparison.png) · [完整指标](../reports/dual_g1_s/summary.json) · [500 Hz 腕力、偏航、夹持与轨迹记录](../reports/dual_g1_s/transport_trace.csv.gz)

## 画面刷新与仿真时间

在本机 RTX 3070 Ti、活动显示器 60 Hz 上，默认 RViz 单窗口完成了整段 55 s。1440 × 800 窗口每个完整的 5 s 墙钟区间测得 RViz 绘制 **154.0–166.7 FPS**，右侧图表重绘 **100.9–110.7 次/s**。观察程序平均接收 **114.6 个新物理状态/s**。24,491 个渲染间隔中有 19 个超过 16.67 ms。整个运行耗时约 151 s，仿真时间推进倍率为 **0.364×**。

另一次同时显示 MuJoCo 和 RViz 的 10 s 单弯测试中，MuJoCo 平均绘制 **99.94 FPS**，其中每秒有 **92.88** 个画面使用了新物理姿态。桌面窗口标题会显示这两项指标与时间推进倍率。用以下命令可以在自己的机器上记录 RViz 帧率、间隔尾部和图表刷新率。

```bash
G1_REPORT_FPS=1 ./scripts/dual_transport_rviz --course s --close-on-finish
```

[55 秒实测位姿回放，60 FPS](../reports/dual_g1_s/s_carry_60fps.mp4) · [第 46.52 秒的实际 RViz 窗口](../reports/dual_g1_s/rviz_s_curve.png) · [逐窗口性能记录](../reports/dual_g1_s/rviz_frame_rates.json)
