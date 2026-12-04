# Isaac SETTLE 学生策略 → 本机 MuJoCo

此入口使用原生 MuJoCo CPU 物理与 ONNX Runtime CPU 推理，不导入 Isaac、TorchRL 或 PyTorch。
目标是运行已训练的 Isaac finetune/adapt 学生策略；不是将策略放到 mjlab 重新训练。
代码位于 `new_settle`，不依赖 `sb_mjlab` 分支。

## 安装和运行

在仓库根目录执行（Python 3.10+，建议 3.10–3.12）：

```bash
bash scripts/setup_sim2sim.sh
```

脚本默认用 `/usr/bin/python3`，创建 `$HOME/.local/share/gentle-sim2sim/venv`，安装
`requirements-sim2sim.txt`，首次转换机器人资产，并安装 `$HOME/.local/bin/gentle-sim2sim` 快捷命令。
不需要 sudo，不更改已有 Conda 环境。可用 `SIM2SIM_PYTHON` 和 `SIM2SIM_ENV` 指定其他路径。
如果本机尚未安装系统 Python 的 venv 支持，需要先安装对应的 `python3-venv`。
如果 `gentle-sim2sim` 不在 PATH，使用 `bash scripts/run_sim2sim.sh`，参数相同。

本次用户提供的模型目录：

```bash
MODEL='/home/sbb/文档/训练日志/gentle/export/G1SETTLE-2026-12-02_13-45-44-798656'

# GUI：默认无预设外力，持续运行；在窗口里用鼠标施加外力
# 关闭窗口或按Q停止运行并保存日志。
gentle-sim2sim --export-dir "$MODEL"

# 左手施加25 N世界系+x恒力；蓝箭头显示力的方向
gentle-sim2sim --export-dir "$MODEL" \
  --force-mode stable --force 25 --safe 15 \
  --direction 1 0 0 --force-bodies left_hand_mimic

# 无窗口、无图形渲染、CPU快速运行
gentle-sim2sim --export-dir "$MODEL" --headless \
  --force-mode stable --force 25 --output-dir outputs/sim2sim/left25

# 录制视频：小型OpenGL/EGL渲染上下文，无RTX光追要求
gentle-sim2sim --export-dir "$MODEL" --headless \
  --force-mode stable --force 25 \
  --video outputs/sim2sim/left25-video/replay.mp4 \
  --output-dir outputs/sim2sim/left25-video
```

普通桌面 GUI 需要可用的 OpenGL 和 DISPLAY；纯 `--headless` 不创建图形上下文。
启动器会为 `--headless --video` 默认选择 EGL。直接运行 Python 时可加 `MUJOCO_GL=egl`；
显卡驱动不支持 EGL 的机器可尝试 `MUJOCO_GL=osmesa`，前提是系统已安装 OSMesa。
策略推理始终使用 `CPUExecutionProvider`，没有 CUDA 执行依赖。

## 在窗口中直接拖拽机器人

正常运行无需 `--force-mode` 或 `--force`；模型一直在闭环推理。
GUI 默认持续运行到关窗/Q；若需要限时，添加 `--duration 30`。无窗口运行仍默认15秒。

1. **双击鼠标左键**，选中手、手臂或身体上的一个link。
2. 按住 **Ctrl + 鼠标右键拖动**，在点击点施加平移扰动力。
3. 同时按住 **Shift** 可切换拖拽平面；试拉手时可用 **Ctrl + Shift + 右键** 做水平方向拖拽。
4. 松开鼠标即撤掉鼠标扰动力，观察策略恢复。
5. **Ctrl + 左键拖动**是旋转扰动，施加力矩；单独左右拖动通常是调整相机。
6. **空格**暂停/继续，**R**恢复初始站姿并清空观测历史、滤波与动作缓存，**Q**退出。

运行中通过 `mjv_applyPerturbForce` 每物理子步重新计算鼠标弹簧/阻尼力，
与脚本预设力相加，不会在清空外力缓冲时丢失。
窗口橙色箭头表示鼠标平移力，蓝色箭头表示预设力；顶部显示选中link、实际鼠标力N和力矩Nm。
实际力会随拖拽位移、刚体运动/速度变化，拖动距离不是固定N值。
GUI跌倒后自动暂停，按R重新开始；headless仍按跌倒终止。
这是对选中刚体点击点施加外力/力矩，不是直接修改关节角。
右侧 Joint/Control 滑块属于状态/控制编辑，不用它来代替受力测试。

鼠标作用点与固定手部COM加载不同，加载力矩可能不同。
建议先在手和前臂小幅拖拽，再检查大力、侧向及撤力响应。
鼠标合力和每步扰动状态记录到 `motion.csv` 的 `mouse_fx/fy/fz`、`mouse_body`、
`mouse_active`、`mouse_force_last_N`、`mouse_torque_last_Nm`；
`fx/fy/fz` 包含鼠标和预设力的控制区间开始合力。
按R后 `time` 从零重计，`episode` 加一，`elapsed_simulation` 连续累计。

## 窗口交互恒力

正常启动即可使用，不需要额外命令行参数。默认目标为 `left_hand_mimic`，
幅值10N、世界+x方向，初始为OFF。先等机器人站稳，再按F开启。

| 按键 | 功能 |
|---|---|
| F | 开启/关闭恒力；松开按键后仍持续施力 |
| 0（数字零） | 撤掉交互恒力 |
| 1 / 2 / 3 / 4 | 设置5 / 10 / 15 / 25 N |
| U / I | 减少/增加1N，可调范围0–60N |
| X / Y / Z | 设置世界坐标+x / +y / +z方向 |
| V | 反转当前方向 |
| B | 依次切换六个训练施力点；不需要鼠标选中不可见的hand_mimic |
| J | 将恒力目标绑定为当前鼠标双击选中的连杆 |
| R | 重置机器人，同时关闭交互恒力 |

例如，默认左手点按 **4 → X → F**，会持续施加世界+x方向25N。
机器人移动、转向、手臂让位后仍保持同一世界力矢量，不随与鼠标的距离衰减。
按0或F撤力。先按Y再V可设为世界-y。
点击可见手部后J绑定的是选中连杆，不会自动映射到hand_mimic；要精确测试训练点，用B切换。

窗口顶部显示目标link、ON/OFF、设定幅值、世界方向以及最后物理子步的实际恒力。
绿色箭头表示交互恒力，橙色箭头表示鼠标弹簧力，蓝色箭头表示命令行预设力。
恒力作用于目标刚体的COM，没有点击位置的附加力矩或弹簧阻尼。
开启交互恒力时停用鼠标弹簧扰动，关闭后可继续Ctrl+鼠标拖拽。
若显式使用命令行预设力，预设力仍会与交互恒力相加；普通交互请不传预设力参数。

可在暂停状态调节设置，恢复仿真后应用；暂停时Applied显示上一次物理步的值。
`motion.csv` 新增 `constant_active`、`constant_body` 和 `constant_fx/fy/fz`，
`fx/fy/fz` 合力包含交互恒力。恒力保持不是力控制器性能证明，它是施加给机器人的测试输入。

## 根部轨迹与移动距离

GUI和录制视频默认在地面画出pelvis link origin的水平投影轨迹：
青色线为路径，黄色球为本次重置后的起点，粉色球为当前位置。
轨迹固定在世界坐标中，不会随跟随相机移动。

窗口右下角显示：

- `Displacement`：距起点的水平直线距离，单位m。
- `Path length`：每个20ms控制步的水平位移长度累加，单位m。
- `dX / dY`：相对起点沿世界x/y方向的带符号位移。

**R会同时清空路径、起点和所有距离读数**，从重置后的站姿重新累计。
暂停不增加距离。所有读数从启动或最近一次R开始计算，包括无外力时的漂移和撤力后的移动；
不会在每次F开关时自动重计。因此可以按R、站稳、再施力来比较不同实验。
这些距离描述仿真root位置，不是仅靠步数估计的路程，也不能单凭它判断脚滑。
累计路程按原始控制步测量；显示路径约每1cm取点，长时间运行时逐渐简化，保留起点和当前点，
避免耗尽渲染几何数量。简化仅影响显示，不改变距离统计。

`motion.csv`新增 `root_dx`、`root_dy`、`root_displacement_m`、`root_path_length_m`；
`summary.json`记录最后一回合的 `last_episode_displacement_m` 和 `last_episode_path_length_m`。

## 模型与部署接口

2026-12-04起新导出的 `policy.json` 包含 `root_velocity_point`：`link` 表示连杆原点，
缺省/`com` 表示旧版质心速度。回放日志的实际根速度和跟踪误差遵循该字段；
326维学生仍不读取根速度。不要修改旧导出的字段来冒充新训练结果。

导出目录必须包含 `policy.onnx` 与同次导出的 `policy.json`；TorchScript `policy.pt` 可留作交叉验证。
当前 profile 按导出 `policy.json` 的精确观测顺序区分两种学生输入：旧版 `[batch,344]`（含根速度），新版 `[batch,326]`（不含根速度）；动作均为 `[batch,29]`。新模型必须由新的 teacher → adapt → finetune 训练得到，不能修改旧模型的 metadata 冒充新模型。
教师需要特权输入，当前单机器人入口会拒绝它。其他观测顺序、缺失关节或不一致的维数也会报错。

- ONNX 内部包含归一化；输入必须是原始观测，不能重复归一化。
- 观测和动作分别按 `joint_names`、`action_joint_names` 映射，不假设 MJCF 的深度优先顺序等于 Isaac 顺序。
- 新版观测由 safe、相对回合初始朝向的 cos/sin、默认关节角、默认重力、角速度/重力历史、绝对关节角历史和过去3次裁剪后的原始动作拼接。
  旧版另有世界速度 EMA 转身体坐标和线速度历史。新版不会更新或读取这些速度特征；MuJoCo 真实根速度仍用于日志和跟踪评估。
- joint history 是最后两个物理子步关节角的均值，再抽取 `[0,1,2,3,4,8]`。
  没有减去默认关节角；独立 motor offset 取0。
- 已核对 Isaac Lab 2.2 数据接口：`root_lin_vel_w/b` 是根部刚体 **COM** 的速度；
  与 `root_pos_w` 的 link origin 不同。旧版策略输入显式计算这一 COM 速度；新版只把它用于仿真评估，不送入策略。
- 首次推理输入全零，对齐原 `Env._reset()` 返回零观测的行为；后续按实际状态构造。
- 输出是动作均值。按源实现裁剪到 `[-10,10]`、保存动作历史、应用子步延迟和 alpha 滤波，
  再按每关节 scale 生成默认角偏移。MuJoCo position actuator 使用相同 kp/kd、armature 和力矩限制。
- 默认控制20ms、物理5ms。此 profile 拒绝随意改变物理步长，因为 EMA、两子步均值、
  延迟和滤波都依赖子步时序。未来换步长需明确重采样这些机制。
- 默认关闭观测噪声，延迟0、alpha=0.9。`--observation-noise --randomize-action --seed 1`
  启用源噪声分布、随机通信延迟和 alpha random walk；也可用 `--delay 2` 指定物理步延迟。
  NumPy 和 PyTorch 使用不同随机序列，因此相同 seed 不意味着逐元素噪声相同。

`sim2sim/isaac_settle.yaml` 是源提交 `0e173fb` 的名义参数快照。
用户导出目录未提供完整训练 cfg，因此不能从 ONNX 猜测额外的训练覆盖项。
如果 checkpoint 修改过 actuator、delay 或其他执行器参数，必须同步更新 profile 并重新验证。
当前代码不读取/修改用户原始模型文件。

## 机器人资产来源和物理差异

首次运行从仓库自带的 `active_adaptation/assets/G1/g1_29dof_rev_1_0_flat.usd` 生成模型，
缓存到 `$HOME/.cache/gentle-sim2sim/<fingerprint>/`。指纹覆盖源USD、profile和转换器版本。
缓存中的 `asset.json` 记录来源、质量、惯量、关节和碰撞数量；新机器能自行重建。
无需其他项目的XML或mesh，也不需要下载另一个G1模型。

保留源29个驱动关节、关节框架、link质量/COM/主惯量、35个可视mesh、左右手固定施力link，
以及两脚共8个5mm碰撞球。源USD本身没有全身碰撞，所以也不额外添加。
所有普通link静态坐标误差小于微米；两个hand的USD prim初始位置与其固定关节框架相差约0.023mm，
转换时以关节框架为准。

三个5g mimic link没有显式惯量，转换时采用半径1cm实心球惯量；主机器人link使用USD原始惯量。
MuJoCo和PhysX的接触/积分器数值不相同，不能由资产或推理一致性推出动力学完全等价。
摩擦取名义值1.0，无独立静/动摩擦与PhysX restitution的逐项等价；
源速度上限记录在profile中，但未复刻PhysX的关节速度上限机制。
第一轮测试不随机化COM、摩擦、PD、armature或motor offset。

## 载荷实验和日志

`--force-mode off|stable|spring`，默认无力。
默认0–3s无力，3–4s加力，4–11s保持，11–12s撤力，12–15s恢复；
用 `--start`、`--end`、`--ramp`、`--duration` 修改。

```bash
for F in 10 15 25; do
  gentle-sim2sim --export-dir "$MODEL" --headless \
    --force-mode stable --force "$F" --safe 15 \
    --output-dir "outputs/sim2sim/left_${F}N"
done

# 右手世界系侧向拉力
gentle-sim2sim --export-dir "$MODEL" --force-mode stable --force 25 \
  --force-bodies right_hand_mimic --direction 0 1 0

# 两手同向，各10N，总20N
gentle-sim2sim --export-dir "$MODEL" --force-mode stable --force 10 \
  --force-bodies left_hand_mimic right_hand_mimic

# root坐标定义的弹簧锚点，与源settle一致
gentle-sim2sim --export-dir "$MODEL" --force-mode spring \
  --spring-k 100 --spring-offset .2 --direction 1 0 0
```

stable 的幅值是 **每个选中link** 的力，不是总力。方向固定于世界系，机器人转向不会改变力方向。
载荷通过 `xfrc_applied` 施于该刚体的 COM；hand link origin 与其 COM 分别记录。
不添加躯干反向补偿力矩。spring 逐物理子步更新，单点/合力限60N，stable不应用该限幅。
当前统一方向接口不包含双手反向独立施力；若需要这项验收应扩展载荷配置。

每次运行生成：

- `motion.csv`：位置、根部COM速度、朝向、倾角、控制区间开始的水平合力和身体参考速度、
  实际速度误差、每点最后物理子步外力、手部link/COM位置、手部相对root位置、足部位置/接触力、
  足COM速度、承重接触点的最大水平滑速、最大动作/力矩和跌倒标志。
- `run.json`：模型哈希、ONNX元数据、执行器profile、软件版本和运行参数。
- `summary.json`：完整运行时间、跌倒、最低高度、倾角、CPU耗时、保持/稳态跟踪及撤力后速度。

身体参考仅用于日志和评价，**没有输入学生策略**。稳定25N/safe15N的理论终值约0.222m/s，
记录的保持阶段平均参考值较低，因为包含导纳加速过程。`steady` 取保持开始3秒后到撤力渐减开始前。
接触点滑速只在法向力>1N时统计，不等于整个足底的完整接触估计。
根部高度<0.5m或水平重力投影范数>0.8时触发跌倒；GUI暂停等待R重置，headless结束；`--allow-fall` 可继续诊断。
退出程序不代表任务验收通过，必须检查 `summary.json` 的 `fallen` 和运行时长。

## 本次真实模型验证

本机CPU已用用户导出目录实际运行以下15秒条件，全部完成、未跌倒：
无外力、左手10/15/25N、右手+y 25N、左手-x/-y 25N、双手各10N、100N/m弹簧，
以及两组含观测噪声/随机延迟的25N测试（seed1/2）。GUI、EGL视频均已实际运行。

左手25N的7–11秒平均vx约0.226m/s，参考约0.222m/s，
撤力后的最后1秒平均水平速度约0.009m/s。无外力15秒平均水平速度约0.003m/s。
无渲染时ONNX推理约0.10ms/步，15秒仿真约0.7–0.8秒墙钟时间（不含首次资产转换/模型加载）。
25N测试中承重接触点最大水平滑速的时间均值约左0.063m/s、右0.068m/s，
需要结合视频进一步验收步态；不能仅凭速度跟踪/未跌倒推断没有脚滑。
这些是当前单一导出模型的本机测试结果，不是所有模型或实机的保证。

```bash
SETTLE_EXPORT_DIR="$MODEL" \
  "$HOME/.local/share/gentle-sim2sim/venv/bin/python" \
  -m unittest discover -s tests -p test_sim2sim.py
```

回归覆盖12项：关节动作映射、子步延迟/启动保护、EMA/历史/cos-sin符号、
观测schema拒绝、载荷时序/双手总力、USD质量/惯量/碰撞、执行器/COM速度、
静态关节运动学、真实ONNX站立、鼠标扰动力与脚本力相加/撤力、重置历史、交互恒力按键/目标绑定、平移旋转后保持世界恒力及撤力（部分项目合并在同一测试方法）。
不设置 `SETTLE_EXPORT_DIR` 时跳过真实模型检查。

## mjlab导出模型是否通用

MuJoCo主循环、ONNX Runtime、视频、日志和加载器可以复用；
**ONNX扩展名和344维输入本身不构成兼容保证。**
要直接换模型，必须同时匹配观测语义/顺序、关节名与动作顺序、归一化位置、
动作缩放、默认姿态、延迟/滤波、kp/kd及身体状态参考点。

当前 `sb_mjlab` 学生的观测布局设计接近Isaac版，但使用root link速度而不是Isaac别名的COM速度，
EMA子步更新时间也存在差异；机器人参考资产/hand点和训练网络亦有区别。
网络层结构不同不妨碍ONNX Runtime调用，输入输出和物理契约不同则需要单独profile/adapter。
此外当前mjlab训练入口保存的是 `student_policy.pt`，还没有与本入口一致的ONNX+完整部署元数据导出流程。

因此未来应共用这套runner，增加经过验证的mjlab profile和导出元数据，
不必重写另一套MuJoCo程序；本次没有修改mjlab分支，也没有声称mjlab模型可直接替换运行。
