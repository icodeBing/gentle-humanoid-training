# Isaac Lab → mjlab：移植流程与 SETTLE 实现范围

## 迁移的判断标准

复用任务定义和控制方程，通常可以迁移；复用 Isaac 实现代码，通常不行。Isaac USD/PhysX 与 mjlab 的 MJCF/MuJoCo-Warp 使用不同的资产表示、状态缓存、接触传感器和执行时序。可验收的移植至少要重建这些后端适配，并通过坐标、单位、时序、基线任务和检查点验收。能 import 或开始 PPO 不等于行为等价，更不等于策略学会了任务。

## 标准流程

| 阶段 | 必须完成的工作 | 验收证据 |
|---|---|---|
| 1. 冻结源行为 | 固定源提交、配置、方程、单位、reset/采样时序、策略与特权观测、奖励和成功指标 | 源配置和关键 tensor 测试留档；区分必要语义与 Isaac 偶然实现 |
| 2. 资产和关节映射 | 选择或转换 URDF/MJCF，检查关节顺序、自由度、root/body/site 名、惯量、质心、碰撞几何、手脚位置和初始站姿 | 打印名称/映射；单环境站立；关节逐个动作；USD/MJCF 关键点误差在容差内 |
| 3. 物理与执行器 | 对齐 gravity、子步、接触摩擦/恢复/solver、PD kp/kd、gear、armature、力矩/速度限制、动作缩放和延迟 | 零动作静态基线；关节阶跃/PD 响应；无非预期穿透、滑动或能量注入 |
| 4. 后端接口 | 重写 state/reset、实体查找、外力/力矩、接触力、first-contact、接触历史、关节 effort 读取 | 对明确方向/作用点施加已知力；牛顿-米单位、坐标轴、作用力矩与反力符号逐项检查 |
| 5. 任务时序 | 将 reset、control step、physics substep、command manager 与奖励计算放到正确生命周期；处理 auto-reset 和部分 reset | 固定 seed 的 ramp/hold/release 时序；事件边界奖励仍指向执行过的参考；部分环境 reset 不影响其他环境 |
| 6. 观测和动作 | 对齐 term 拼接顺序、历史维数/方向、滤波、噪声、延迟、归一化和教师/学生可见信息；适配 RSL-RL 或自定义 runner | 观测 shape/name 清单；actor 输入不含外力派生特权量；checkpoint 列出精确关节顺序 |
| 7. 奖励与终止 | 重写奖励公式、掩码、归一化及 episode success/fall/time-out | 由合成状态逐项对比奖励和终止；量纲和权重相同只是一致性的必要条件 |
| 8. 训练与迁移 | 确认 rollout、PPO、蒸馏、优化器、课程、随机化和存档；旧格式权重需显式转换且结构兼容 | 小批次端到端 train/adapt/finetune；loss 有限；save/load 和导出模型回归 |
| 9. 行为验收 | 固定力、方向、作用点和阶段；覆盖 safe 上下、双手同/反向、撤力；统计跟踪、平衡、脚滑并观察视频 | 通过预先定义的数值阈值和多 seed 回放；报告失败条件与尚未完成的实机验证 |

推荐顺序是先一个环境做接触/站立，再少量环境短跑通训练，最后逐渐扩大并做策略回放；不要在资产和单位未确认时直接长跑大规模训练。

## 本分支做了什么

- 固定参考实现为 [mjlab 1.6.1](https://github.com/mujocolab/mjlab/tree/v1.6.1) 的 G1 MJCF，源任务基线为 `0e173fb`。用原任务的 G1 初始姿态和执行器 kp/kd/armature 替换 mjlab G1 默认值；reset 高度为原初始 0.74 m 加 0.04 m。交互位置直接取腕部 link origin；施力通过 MuJoCo `xfrc_applied` 施于该刚体质心。它是 wrist-yaw-link 的近似手点，不是原 USD 的实体 `hand_mimic`，因此要先用可视化和坐标打印确认位置误差。
- 将原 `StandingImpedanceCommand` 的任务方程和奖励直接移入 `gentle_mjlab/standing.py`，只换掉 Isaac manager 装饰器、四元数算子与实体/传感器接口。采用 mjlab Command/Action/Observation/Reward/Termination managers，物理步 5 ms、控制步 20 ms；外力缓冲每个物理子步更新。
- 保留恒力/弹簧混合事件、阈值身体导纳、上肢 mass-chain 导纳、safe-force 分配、力和参考限幅、原奖励/观测语义及 reset 对齐。加载比例课程在教师运行中推进；adapt/finetune 使用完整载荷强度。
- RSL-RL runner 提供 train → adapt → finetune：teacher 通过 policy+privileged feature 行动；学生 estimator 仅由 policy/proprioception 预测特权 feature；adapt/finetune 的 actor 只使用 policy observation，critic 仍可读取特权量。mjlab/Isaac checkpoint 不兼容，必须重新训练；mjlab checkpoint 同时校验 joint name/order，resume 恢复优化器、环境步数和课程总步数。
- `scripts/train_mjlab.py` 是独立训练入口，避免把 Isaac 启动器或原 TorchRL 训练栈带进 mjlab 环境。

## 验证状态与已知差异

本次在本机已有 Python/Torch 环境中执行 CPU 测试，真实 mjlab 仿真和训练留给服务器执行。已通过源任务 37 项张量回归、移植 8 项 CPU 回归、Python 编译和 diff 检查。新增回归包含：10/15/25 N 源/目标方程与奖励对照、yaw 后世界方向恒力、双手同/反向合力、撤力速度衰减、腕部采样映射、四元数与状态桥接、4 个物理子步施力、动作延迟和部分 reset 的观测历史/参考时序隔离。

默认 29 关节、6 个交互点时，policy / priv / priv_critic 的预期维数为 326 / 487 / 3。学生 policy 不含实际根部线速度和线速度历史；这两项只在 priv 中供教师/critic 使用，速度奖励继续读取真实仿真速度。模型保存 `settle_schema=2`，加载时拒绝旧 schema=1 及 Isaac checkpoint，必须从新教师开始训练。

joint history 保留原实现的绝对关节角减 motor offset，包含最后两个物理步的平均值；默认姿态另有独立观测。

以下差异需要在服务器验收，不应视作 PhysX 数值等价：

- MuJoCo 接触与 PhysX 的接触求解不同。当前随机化覆盖 COM、滑动摩擦、PD、armature 和 motor offset；PhysX 独立静/动摩擦及 restitution 没有直接一比一复刻。MuJoCo 的内置位置执行器保留力矩限幅，未复刻 PhysX 的关节速度上限机制。
- mjlab 在 decimation loop 中的派生运动学数据最多滞后一个 physics substep；当前子步外力重新计算遵循 mjlab 1.6.1 的这一约定。速度 EMA 也在动作子步入口更新；若需要严格对齐源后端的 post-step 时刻，要增加 forward/后步回调并衡量成本。
- 原 TorchRL 多 reward group 的值函数改为 RSL-RL 的单标量总奖励和值函数；原任务奖励项和权重保留，训练结构和超参数是新的起点。teacher/adapt/finetune 的短训、优化器恢复与 TorchScript 导出仍须在服务器实跑。
- 腕部 link origin、刚体 COM 与 USD 手交互点之间的几何误差尚未测量，不能据当前张量测试推断加载力矩等价。

参考资产由 mjlab 包提供，不要求 Isaac 或运动数据集。服务器还必须完成以下验收：

1. 单环境/多环境 reset、默认站立、动作和无力日志。
2. 固定 world-frame 10/15/25 N 左右手恒力，验证方向在机器人转向时不随身旋转；双手同向合力与反向抵消；确认外力和力矩作用点。
3. 弹簧受力、边界抗 windup、撤力恢复，以及每个物理子步力更新。
4. CPU tensor 回归、GPU 1–4 环境 rollout、三个训练 phase 各自短迭代、phase checkpoint save/load、学生导出只接受 policy 输入。
5. 然后才开始正式教师训练，并依序跑 adapt 和 finetune；视频和固定力回放通过后才可称为策略行为验收。

本次 CPU 测试不代表已证明 MuJoCo 力矩/接触力数值等价，也不代表策略已收敛。正式训练的 num-envs 可从 256 开始，依据服务器显存和吞吐调整。

## 一套迁移通常包含的工作量

以已有可用机器人 MJCF/URDF、单个任务、单一仿真后端、能复用原奖励与控制方程为前提，工程规划可先按 8–24 人日估算；各工作包可以有重叠，等待训练收敛的墙钟时间另计。这是预算参考，实际取决于资产质量和验收要求。若要转换复杂 USD、补齐缺失碰撞/惯量、重写运动数据管线或追求接触动力学数值一致，通常是 3–8 周或更长。

| 工作包 | 常见工作量 | 完成标志 |
|---|---:|---|
| 源任务审计和基线固化 | 0.5–2 人日 | 配置、奖励、观测、动作、reset、采样时序和评价指标有记录和回归基线 |
| 资产、关节和坐标映射 | 1–4 人日 | 名称/顺序/自由度、质量惯量、关键点、限位和站姿逐项核对 |
| 仿真器和执行器适配 | 1–4 人日 | 重力、子步、PD、摩擦、力/力矩施加与接触数据能做已知输入校验 |
| 任务语义迁移 | 2–5 人日 | 命令、动作、观测、奖励、终止、课程和随机化映射后可逐项对照 |
| 训练器和模型存档 | 1–3 人日 | 短训练、继续训练、teacher/student、checkpoint 和部署导出可重复 |
| 行为验收与修正 | 2–6 人日 | 固定载荷、释放、双手、多方向、多 seed 回放通过预设指标 |

这是一套可复用的标准流程：代码可以启动只代表“接口接通”；短迭代能保存/恢复代表“训练链路跑通”；只有任务级回放满足事先约定的数值阈值，才算“移植验收完成”。当前分支已提供任务、管理器、训练器、CPU 回归和服务器验收脚本。根据本机不运行训练的要求，mjlab runtime、短训和载荷回放留给服务器执行，不能据此宣称行为等价或策略收敛。

## 安装与训练

以下命令全部在服务器、仓库根目录执行。使用 Python 3.12 建立隔离环境，不要在该环境执行原项目的 `pip install -e .`（会带入 Isaac 依赖）。GPU 安装选择与服务器驱动匹配的 PyTorch CUDA wheel；以下示例按 CUDA 12.8：

```bash
uv venv --python 3.12 .venv-mjlab
uv pip install --python .venv-mjlab/bin/python --torch-backend cu128 \
  -r requirements-mjlab.txt
```

先执行完整的服务器冒烟脚本，验证 reset、world force、部分 reset、三个 phase、checkpoint resume 和学生导出：

```bash
bash scripts/smoke_mjlab.sh
# 已有服务器环境时可指定：
# SETTLE_PYTHON=/path/to/env/bin/python SETTLE_DEVICE=cuda:0 bash scripts/smoke_mjlab.sh
```

此脚本会短暂运行 4 环境训练，但不证明策略收敛或稳定站立。通过后，再按 `train → adapt → finetune` 顺序正式训练。第二、三阶段使用前一阶段的 mjlab checkpoint；Isaac checkpoint 不兼容。

```bash
PYTHONPATH=. .venv-mjlab/bin/python scripts/train_mjlab.py \
  --phase train --device cuda:0 --num-envs 256 --iterations 30000 \
  --steps-per-env 32 --save-interval 150 \
  --log-dir outputs/mjlab/settle_teacher

PYTHONPATH=. .venv-mjlab/bin/python scripts/train_mjlab.py \
  --phase adapt --device cuda:0 --num-envs 256 --iterations 15000 \
  --steps-per-env 32 --checkpoint outputs/mjlab/settle_teacher/checkpoint_final.pt \
  --log-dir outputs/mjlab/settle_adapt

PYTHONPATH=. .venv-mjlab/bin/python scripts/train_mjlab.py \
  --phase finetune --device cuda:0 --num-envs 256 --iterations 30000 \
  --steps-per-env 32 --checkpoint outputs/mjlab/settle_adapt/checkpoint_final.pt \
  --log-dir outputs/mjlab/settle_student
```

每个阶段写出 `checkpoint_final.pt`；adapt/finetune 还写出只接受 policy 张量的 `student_policy.pt`。`args.json`、`task.yaml` 和 `versions.json` 用于追溯训练条件。继续同一阶段时加入 `--resume --checkpoint <该阶段检查点>`；`--iterations` 表示此次追加的迭代数。TensorBoard 可从 `outputs/mjlab` 读取奖励及 target_speed/actual_speed/velocity_error/load/excess/hand_error 指标。
