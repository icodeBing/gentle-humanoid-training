# G1SETTLE：阈值下柔顺，阈值上全身跟随

## 2026-12-07：回放中的腿部姿态和步态记录

在 `new_settle` 上用 `scripts/eval.py --settle-force-mode off|stable|spring|pulse` 回放时，
自动额外保存 `gait-<时间戳>.csv` 与同名 `.json`。不需要新参数，`--headless` 不录像也会记录。
文件与原有 `motion-*.csv` / `force-*.csv` 同目录、同时间戳，`step` 和 `time_s` 对齐。
这一功能属于 Isaac 回放诊断，不改变策略输入、奖励、动作、训练或旧checkpoint结构。
交互窗口 `-p/--play`、导出与独立sim2sim入口不使用此记录器。

CSV每个控制周期一行（通常20ms/50Hz），记录选中的单个环境，首次终止/时间截断前的最后状态也保留：

| 字段前缀/后缀 | 含义 |
|---|---|
| `left/right_*_joint_pos_rad` | 双腿髋、膝、踝实际关节角，按资产关节名写列 |
| `*_joint_target_rad` | 经过动作延迟、滤波、启动保护后，最后一个物理子步送入仿真的位置目标 |
| `*_joint_default_rad` | 默认关节角，便于判断膝屈曲、髋后坐等偏离 |
| `*_joint_vel_rad_s` / `*_joint_applied_torque_Nm` | 关节速度与最后物理子步的仿真施加力矩，不是实机测量 |
| `left/right_foot_pos_w_*_m` / `*_pos_pelvis_*_m` | 足部连杆原点在世界/当前骨盆坐标系的位置 |
| `left/right_foot_w_roll/pitch/yaw_rad` | 足部在世界系的姿态；同时保存wxyz四元数 |
| `left/right_foot_pelvis_roll/pitch/yaw_rad` | 足部相对骨盆姿态，判断内外八；同时保存四元数 |
| `*_foot_lin_vel_w_*_m_s` / `*_lin_vel_fd_w_*_m_s` | 连杆原点瞬时线速度 / 控制周期位置差分速度 |
| `*_foot_ang_vel_w_*_rad_s` | 足部世界角速度 |
| `*_foot_contact_force_w_*_N` / `*_contact_force_norm_N` | ContactSensor报告的足部接触合力向量/模长 |
| `*_foot_contact` / `*_touchdown` / `*_liftoff` | 接触状态与本周期触地/离地事件 |
| `*_foot_current_contact_time_s` / `*_current_air_time_s` | 当前持续支撑/腾空时间 |
| `*_foot_last_contact_time_s` / `*_last_air_time_s` | 上一段支撑/腾空时长，用于计算步态周期 |
| `double_support` / `single_support` / `flight` | 双脚/单脚支撑/双脚均离地标志 |
| `left_minus_right_foot_pelvis_*_m` | 左脚减右脚的骨盆系相对位置，可看步宽、前后错开程度 |
| `pelvis_w_*` / `torso_w_*` | 骨盆/躯干世界位置、姿态、连杆速度和角速度 |
| `torso_pelvis_*` | 躯干相对骨盆姿态，可分辨骨盆倾斜与腰部弯曲 |

角度单位为rad，`R=Rz(yaw)Ry(pitch)Rx(roll)`，yaw会在±π处折返。
足部取点是 `left/right_ankle_roll_link` 原点：其z不是鞋底净空，不能直接拿它当抬脚高度。
记录的接触力不是足底压力分布、压力中心或驱动力。
瞬时速度/力矩/接触力与20ms差分平均速度不必逐点相等。
事件优先使用传感器的 `compute_first_contact/compute_first_air`；后端无这些方法时使用接触状态转换，
具体方式写在JSON中。控制周期内很短的接触切换仍可能漏记，不能用50Hz日志推导物理子步的冲击峰值。
JSON还记录checkpoint路径、seed、策略阶段、施力设置、采样周期、坐标系和字段语义。

建议用同一seed和受力时序对比checkpoint，同时看：静止时关节偏差/脚部运动；
大力跟随时双脚支撑时序、足端轨迹、步宽、内外八、落地力及骨盆/躯干摆动。
`safe15/force10`的目标根速度为0，适合看站姿，不能独自证明行走步态是否自然。

## 2026-12-04：速度取点、续训与受力点奖励

新配置启用 `link_velocity_tracking: true`。Isaac Lab 2.2 的 `body_pos_w` 是连杆原点，
`body_lin_vel_w` 却是质心速度；上肢位置参考和它的差分速度不能与质心速度混用。
现在上肢速度奖励、根速度奖励/特权观测、评估使用对应连杆原点的速度；mjlab 采用同一约定。
这不会把根速度重新加入学生输入，学生仍为326维、教师priv仍为487维。
旧配置默认保留旧速度语义，避免改变旧checkpoint按保存配置回放的含义。

保留原六点协调位置/速度奖励和身体跟随奖励，新增三个独立受力点项。
设执行区间的身体坐标参考位移为 `d_ref=x_ref_b−nominal_b`，实际位移为
`d=x_actual_b−nominal_b`，`e=norm(d−d_ref)`；只对启用施力点和仍有>5mm参考偏移的恢复点求平均：

```
active_point_position = mean_active(exp(-e / 0.02))                         # weight 3
active_point_velocity = mean_active(exp(-norm(v_link-v_ref) / 0.15))       # weight 1
z = e / max(norm(d_ref), 0.01)
active_point_displacement_error = -mean_active(min(Huber(z), 4))           # weight 1
Huber(z) = 0.5*z*z if z < 1 else z-0.5
```

最后一项在目标位移超过1cm时，使完全不让位产生约−0.5、同幅反向让位约−1.5、准确让位为0，
不再被其他五个准确点稀释。它跟踪导纳参考，不直接把恒力大小作为学生输入。
未施力且无恢复偏移的环境屏蔽新增三项；多点各自计算后平均，双手反向也不会被合力抵消掉上肢奖励。
safe仍为5–15N，身体导纳和上肢Kp/Kd的公式不变；这次不通过放大参考让位量制造视觉效果。

新增条件日志：`below_safe_point_error_m`、`below_safe_point_velocity_error_m_s`、
`below_safe_displacement_gain`、`below_safe_reverse_fraction`、`focused_point_error_m`，
均在 `settle/` 前缀下。条件分母为零时数值为0，需要同时看 `below_safe_point_samples` 和
`below_safe_direction_samples`，不能把没有样本解释为通过。gain约1是跟上，约0是不让位，负数是反向。

`force-*.csv` 新增 `hand_vel_link_*`、`hand_vel_com_*`、`hand_vel_fd_*` 和身体坐标下的
`hand_displacement_b_*` / `hand_displacement_ref_b_*`。`hand_vel_actual_*` 明确使用本配置指定的速度点。
`motion-*.csv` 另外保留根部COM速度和区间位置差分速度。差分是20ms区间均值，后端速度是区间末端瞬时值，
瞬态中不应要求二者逐样本完全相等。MuJoCo导出metadata注明根速度取点，新旧导出按各自取点评估。

### 修正后如何继续训练

`resume=false`（默认）只读取网络/归一化，以本次配置重新初始化优化器和调度；用于这次奖励迁移。
`resume=true` 只接受同阶段、任务未变且含新版优化器/训练进度的checkpoint，恢复四个Adam的动量、真实lr、
全局更新/交互步数和调度进度。`total_frames` 表示本次追加预算，完成过的课程不会从0重来。
仿真环境仍重新reset，这不是恢复物理轨迹的逐样本快照。

旧checkpoint没有保存Adam状态，无法补造；不要对旧模型使用 `resume=true`。
无根速度版旧教师可以作为新奖励的权重起点，建议明确小学习率并保留成熟课程：

```bash
CKPT=/实际的无根速度版teacher目录/files/checkpoint_final.pt
CUDA_VISIBLE_DEVICES=1 python scripts/train.py \
  task=G1/G1_settle +exp=train checkpoint_path="$CKPT" \
  resume=false warm_start_progress=1.0 algo.lr=0.00001 \
  task.num_envs=4096 total_frames=500000000 wandb.mode=offline \
  exp_name=G1SETTLE-focused-teacher
```

`warm_start_progress=1.0` 保留全强度载荷、末端熵/隐特征正则设置；想重新安排课程时可设0到1的其他值。
新版checkpoint随后真正同阶段续训用 `resume=true`，不要覆盖噪声或改奖励。
日志 `lr/teacher_actual`、`lr/student_actual`、`lr/critic_actual`、`lr/estimator_actual` 来自优化器本身。
教师修好后再跑adapt和finetune，不把旧学生测试结果当作新教师的验收。

```bash
CKPT=/实际的本版teacher目录/files/checkpoint_final.pt
CUDA_VISIBLE_DEVICES=1 python scripts/train.py \
  task=G1/G1_settle +exp=train checkpoint_path="$CKPT" resume=true \
  task.num_envs=4096 total_frames=500000000 wandb.mode=offline

CUDA_VISIBLE_DEVICES=1 python scripts/eval.py \
  --checkpoint "$CKPT" --num-envs 1 --video --show-force --duration 25 --seed 0 \
  --settle-force-mode stable --settle-force-magnitude 10 \
  --settle-force-direction 1 0 0 --settle-force-bodies left_hand_mimic \
  --settle-safe-force 15 --settle-force-start 2 --settle-force-end 20 --settle-force-ramp 4 \
  --output-dir outputs_eval/focused_left10_safe15
```

10N/safe15：参考局部让位约3.33cm，身体低速；25N/safe15：身体稳态参考约0.222m/s。
回放含20–25s完全撤力后的恢复观察。正/负X、正/负Y、左右手与多个seed都需复测；本补丁的CPU测试不代表策略已收敛。

实现位于 `new_settle`。这是 GentleHumanoid 上新增的站姿／随力移动任务，不是原论文实验的复现。
本版保留 safe=5–15 N，复用已有 teacher → adapt → finetune，不新增显式外力估计头。
代码和 CPU 张量测试不能证明已学会走路，仍需实际训练与 Isaac 回放验收。

## 身体参考与上肢参考

新配置启用 `threshold_following: true`。普通策略观测的 `command` 只有 safe；默认关节姿态、默认重力方向和本体历史仍保留。
柔顺参考点／参考速度、仿真力和身体参考速度仅放入 `priv`，供教师编码；学生通过现有 adapt 模块预测隐特征。
相对回合初始朝向的 cos/sin 保留在普通观测中，它由姿态状态计算，与未知外力无关，便于学生纠正持续偏航。
因此，教师可用真实仿真载荷，学生动作推理不要求力或外力派生参考作为输入。
学生观测已移除实际根部线速度及其历史，不要求部署端提供根速度估计。真实根速度的 EMA 和 5 帧历史仅留在 `priv`，供教师编码器与 critic 使用；速度奖励仍直接读取仿真真实根速度。相对初始朝向仍需要姿态估计支持。

默认学生 `policy` 由 344 维变为 326 维，教师特权 `priv` 由 472 维变为 487 维。教师/学生 actor 仍共用普通观测布局，教师多出的速度信息经 `encoder_priv` 编入隐特征；学生 `adapt_module` 只由 326 维本体历史预测该特征，不新增显式速度或力估计头。teacher → adapt 的 actor 拷贝仍保持同维度。

这是不对称观测训练，理论上可行，但运动历史不能保证在所有滑移、持续匀速或外力情形下恢复真实平移速度，因此必须重新验证学生跟随/制动性能，不能承诺与有速度输入时相同。

上肢仍然积分：

```
Kp = safe / 0.05
Kd = 2 * sqrt(0.1 * Kp)
drive = clamp_norm(Kp * (nominal - x_ref) - Kd * v_ref, safe)
M_hand * a_ref = drive + F_interact - D_hand * v_ref
```

上肢位置／速度跟踪在静止和移动阶段始终启用。参考距初始站姿上肢点最多 0.25 m，触界去除向外积分速度，撤力后可恢复。
这只是几何限幅，不是完整关节可达性或碰撞检查。

身体参考使用当前实际连杆位置计算的物理载荷，不使用虚拟上肢让位后的 `force_expected`：

```
F_xy = planar(sum_i F_actual_model_world[i])
F_follow = F_xy * max(norm(F_xy) - safe, 0) / max(norm(F_xy), 1e-6)
M_body * dv_ref/dt = F_follow - D_body * v_ref
```

载荷在控制区间开始时按实际状态计算，速度／加速度分别限幅 0.8 m/s、2 m/s²。
物理子步中弹簧力仍随实际手部位置更新，因此 CSV 最后一个物理子步的 applied 可与区间开始的 `follow_input` 略有差别。
采用连续正部函数和身体导纳过滤阈值附近变化；没有增加隐藏的阈值滞回偏置。

单手、D_body=45、safe=15 时：10 N 和 15 N 的稳态身体参考为零；25 N 为 10/45=0.222 m/s；35 N 为 20/45=0.444 m/s。
撤力后参考平滑减速，仍奖励减速阶段的速度跟踪。
阈值作用于世界系水平合力：双手同向各 10 N、safe=15 时，跟随驱动为 5 N；双手反向等力时合力为零，不要求平移。
这里 safe 同时用作上肢每点驱动力上限与身体合力阈值；不是外力硬限幅。

## 训练载荷

- 默认每次事件 50% 为弹簧，50% 为世界系恒力；`constant_load_probability` 可调。
- 弹簧保留 K=5–250 N/m、随机方向和锚点。offset 每次事件 50% 固定 0.20 m，50% 从 0.10–0.25 m 采样。
- 恒力事件的世界系方向在事件内固定，身体转向不会使其一起旋转；方向随机覆盖前、后、侧向。
- 恒力总幅值分层：1/3 为 safe 的 0.2–0.9 倍；1/3 为 0.9–1.1 倍；1/3 为 safe 加 2–20 N。
  多点同向施力时总幅值按启用点均分，不会每只手各施加完整总幅值。
- 教师训练的前 25% 进度，将恒力超阈值增量从 35% 逐渐升到 100%；adapt/finetune 从全强度开始。
  课程只作用于新采样恒力事件的超阈值增量，不改变事件中已有载荷，不改变显式 stable 回放。
- 施力部位沿用 20% 无力、40% 单手、20% 双手、20% 随机上肢多点。随机多点也可能产生单／双手，因此最终占比略有差异。
- 每个事件有渐增、保持、渐减阶段；保持 300–900 控制步（6–18 s），渐增、渐减各 40–100 步（0.8–2 s）。
  无力事件仍保持完整时长，不在下一步立即重采样。
- 新版训练与 stable 回放都直接承受真实偏心外力，不再在躯干加反向补偿力矩。
  训练／spring 回放将合力按比例限制在 60 N；stable 回放严格执行命令指定载荷，不使用这一限幅。
  `net_torque_limit` 只在旧兼容模式的补偿逻辑中生效。
- 弹簧锚点仍保留根部坐标定义；它模拟不同于世界恒力的环境，不把两种载荷混为一谈。

## 奖励

- 上肢柔顺位置／速度跟踪：权重 2/1，所有阶段保留。
- 移动速度指数奖励：`exp(-(norm(v_xy-v_ref_xy)/0.10)^2)`，权重 6；乘以高度／倾斜平衡系数，降低倾倒时的收益。
- 全阶段连续速度误差：归一化尺度 0.20 m/s 的 Huber 代价，权重 1，避免指数项饱和后无法区分改进。
- 移动停滞惩罚：`-clamp(1-dot(v,v_ref)/norm(v_ref)^2,0,2)`，权重 2；只在参考速率 >0.01 m/s 时启用。
- 参考速率 <=0.01 m/s 时奖励低速站立；极小超阈值载荷的参考仍非零，但落在静止容差内。
- 移动时下肢默认姿态正则降至静止的 10%；保留高度、直立、朝向、yaw、脚滑、冲击与动作正则。
- 腾空／落脚奖励要求沿目标方向的进展并乘平衡系数，不通过原地跳动或倾倒赚奖励。
- 只有弹簧事件启用 applied−expected 力匹配和超力惩罚；恒力事件屏蔽这两项，因为恒力不由策略改变。
  恒力下 applied=expected 不是力估计／控制成功的证据。
- 保存执行区间的参考、safe、施力掩码与载荷类型；奖励比较该区间目标，避免与下一事件错配。

## 从头训练

训练期间会同时将标量指标写入 TensorBoard。默认事件文件位于每次 Hydra 运行目录下的 `tensorboard/`，可从项目根目录启动查看：

```bash
tensorboard --logdir outputs/日期/时间-G1SETTLE-ppo/tensorboard --port 6006 --bind_all
```

把路径替换成实际训练运行目录。也可以在训练命令中用 `tensorboard.log_dir=/绝对路径` 指定事件文件目录。

344维旧版迁移到326维无根速度版时，普通/特权观测布局和归一化维数变化，必须重新训练 teacher → adapt → finetune。
本页顶部2026-12-04补丁保持326/487维度，已有无根速度版教师可warm-start；奖励迁移不能使用完整resume。
加载时会在归一化/权重加载前检查观测布局，结构错误直接报错。旧模型仍可使用自己保存的 cfg.yaml 回放。
在原本可以运行 Isaac 的训练环境执行，4096 环境按显存调整：

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train.py \
  task=G1/G1_settle +exp=train \
  task.num_envs=4096 total_frames=2000000000 \
  wandb.mode=offline exp_name=G1SETTLE-no-root-velocity-teacher
```

先验证教师在 10/15/25 N、safe=15 下的站立／跟随／平衡，再进入学生阶段：

```bash
TEACHER=/实际的新教师训练目录/files/checkpoint_final.pt
CUDA_VISIBLE_DEVICES=0 python scripts/train.py \
  task=G1/G1_settle +exp=adapt checkpoint_path="$TEACHER" \
  task.num_envs=4096 total_frames=1000000000 \
  wandb.mode=offline exp_name=G1SETTLE-no-root-velocity-adapt

ADAPTED=/实际的adapt训练目录/files/checkpoint_final.pt
CUDA_VISIBLE_DEVICES=0 python scripts/train.py \
  task=G1/G1_settle +exp=finetune checkpoint_path="$ADAPTED" \
  task.num_envs=4096 total_frames=2000000000 \
  wandb.mode=offline exp_name=G1SETTLE-no-root-velocity-student
```

沿用现有 PPO 实现：train 执行教师并训练特征预测；adapt 执行学生、训练特征预测；finetune 用 PPO 更新学生。
这些帧数是实验起点，不代表已知收敛预算。不要在教师还不会跟随时指望 adapt 自动补上行走能力。

## 固定条件回放

同一 checkpoint、seed、时序分别测试 10/15/25 N，便于判断阈值作用：

```bash
CKPT=/实际的v3训练目录/files/checkpoint_final.pt
for F in 10 15 25; do
  CUDA_VISIBLE_DEVICES=0 python scripts/eval.py \
    --checkpoint "$CKPT" --num-envs 1 --video --show-force \
    --duration 15 --seed 0 --settle-force-mode stable \
    --settle-force-magnitude "$F" --settle-force-direction 1 0 0 \
    --settle-force-bodies left_hand_mimic --settle-safe-force 15 \
    --settle-force-start 3 --settle-force-end 12 --settle-force-ramp 1 \
    --output-dir "outputs_eval/threshold_v3_left_${F}N"
done
```

0–3 s 站稳；3–4 s 渐增加力；4–11 s 恒力保持；11–12 s 渐减；12–15 s 撤力回稳。
10 N 应上肢让位而身体低速，15 N 是阈值边界，25 N 保持阶段身体参考趋于 0.222 m/s。
换右手、方向 `0 1 0`、`-1 0 0` 及 seed 1/2 复测。双手回放的 magnitude 是每只手的力，不是总力。

弹簧兼容性回放：

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/eval.py \
  --checkpoint "$CKPT" --num-envs 1 --video --show-force \
  --duration 12 --seed 0 --settle-force-mode spring \
  --settle-force-bodies left_hand_mimic \
  --settle-spring-k 100 --settle-spring-offset 0.20 \
  --settle-spring-direction 1 0 0 --settle-max-force 60 \
  --settle-safe-force 15 --output-dir outputs_eval/threshold_v3_spring_left
```

本版身体参考取实际弹簧力超阈值部分，因此不要再用 expected/45 推测参考速度。
使用 `--settle-force-mode random` 且不指定载荷覆盖参数，可以复测完整的弹簧／恒力训练混合。
旧 checkpoint 缺少 threshold_following 时继续使用旧逻辑；相同 stable 命令不会自动给旧模型增加新能力。

## 日志和验收

训练日志保留 `settle/moving_velocity_error_m_s`、`moving_tracking_fraction`、`rest_speed_m_s`、
`yaw_rate_abs_rad_s`、`heading_error_abs_rad`、`active_hand_error_m`、脚滑和单支撑统计；
新增 constant_load_fraction、over_safe_fraction、known_planar_load_N、follow_excess_N、hand_reference_bound_fraction、load_curriculum_scale。

- `motion-*.csv` 新增：follow_input_xyz_N（区间开始物理载荷水平合力）、follow_excess_xyz_N、safe_force_N、constant_load、over_safe、balance_factor、balanced_tracking_ok。
  root_vel_ref 使用实际执行区间的参考；同时记录脚部接触、速率、高度及朝向误差。
- `force-*.csv` 保留 applied/interact/expected，新增每点实际／参考位置、速度、误差及最后一个虚拟子步的 drive（世界坐标）。
  位置是连杆坐标原点；当前施力位置仍为刚体质心，不能将这些位置当作测力传感器坐标。
- balanced_tracking_ok 同时要求速度向量误差 <0.05 m/s、沿目标方向速度达到 80%、平衡系数 >0.8、朝向误差 <0.25 rad。
  仍需结合脚滑与视频确认正常迈步；单凭该指标不能排除滑动。
- 上肢柔顺要看位置／速度参考跟踪、受力后让位及撤力恢复；恒力力误差为零不算柔顺验收。

## 本地检查

```bash
python -m unittest discover -s tests -p 'test_standing*.py'
```

测试覆盖阈值上下、实际／虚拟力分离、恒力世界方向、双手合力阈值、撤力、参考限幅、奖励掩码、
区间对齐、课程采样、学生无特权输入、回放日志及旧模式兼容。它不启动 Isaac，不验证训练收敛或实机效果。
