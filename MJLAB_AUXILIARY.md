# v6_soft 学生的外力与速度辅助监督

本实验按截图设计。尚未核对 CEER2、CompliantWBC 的原始实现和所指 PDF §1.5。COLA 公开代码中 collaboration_config.py 的 push_robot 使用 push_by_setting_velocity。这里用相同世界系力分别作用于手腕和躯干，检验受力点变化对策略的影响。该对照不能证明模型能定位受力点。

## 三组学生

| --student-variant | 学生输入 | adapt | finetune |
| --- | --- | --- | --- |
| implicit（默认） | 326 维 | 原隐向量 MSE | 原 PPO |
| oracle | 326 维，估计器额外读当前根系三轴真实线速度 | 同上，首层新增三列从零开始 | 原 PPO，仅仿真 |
| aux | 326 维 | 隐向量 MSE + λ × (Huber + BCE) | 冻结估计器与辅助头，更新动作网络和 critic |

oracle 用于检验观测根速度的收益，性能未必更高。aux 的 256 → 128 → 6 分支只在适配时提供梯度，动作网络仍读原隐向量。JIT 和 ONNX 只输出动作。要单独判断辅助损失的影响，先比较 adapt 结果，微调后还存在冻结策略差异。基线没有力输出，跨组比较应使用相同的跟随误差、跌倒率和步态指标。若要跨组比较估计精度，需另训同协议的冻结特征探针。

### 标签和尺度

- 取控制周期最后一个物理子步施加的交互合力，按当前根姿态旋转到根系。速度用当前根链接原点的身体系线速度前两轴。合力不含地面反力，两手相反的力可能抵消。
- 沿用任务的超阈定义，世界水平合力模长严格大于执行周期的 safe。参考指令已为下一周期更新，不能直接拿下一拍参考力作标签。
- 回归五轴分别除以 10 N、10 N、10 N、0.5 m/s、0.5 m/s，取平均 Huber，δ=1。分类用 BCEWithLogits。默认 --aux-weight 0.1、上述尺度和 0.5 概率阈值均为待验证的实验初值。训练分布中若正样本过少，应先检查类别比例与分轴误差。
- 身体系可消除共同偏航旋转的影响。仅靠本体感知难以唯一分离地面反力、外力和执行误差。尤其需要检查 Fz 的信号范围，纯水平加载无法充分验证垂向估计。

## 复现命令

下面沿用原 v6_soft 的 4096 环境、每阶段 1500 次迭代、32 步和 8 个 minibatch。每次更换输出目录，正式实验需多种子。Teacher 文件 SHA-256 为 `774d26bfb16d873cfaff74917f90bff7eba8b2c88286a6b6a40a3526ba8e89c4`。

```bash
set -e
root=outputs/mjlab/v6_aux_seed0
teacher=outputs/mjlab/settle_teacher_g1official_v6_soft/checkpoint_final.pt
for v in implicit oracle aux; do
  python scripts/train_mjlab.py --phase adapt --student-variant "$v" \
    --checkpoint "$teacher" --num-envs 4096 --iterations 1500 --seed 0 --log-dir "$root/$v-adapt"
  python scripts/train_mjlab.py --phase finetune --checkpoint "$root/$v-adapt/checkpoint_final.pt" \
    --num-envs 4096 --iterations 1500 --seed 0 --log-dir "$root/$v-finetune"
  for site in left_wrist_yaw_link torso_link; do
    python scripts/eval_mjlab.py --checkpoint "$root/$v-finetune/checkpoint_final.pt" \
      --settle-force-mode stable --settle-force-bodies "$site" --settle-force-magnitude 20 \
      --settle-force-direction 1 0 0 --settle-safe-force 10 --duration 8 \
      --settle-force-start 2 --settle-force-end 5 --seed 0 --output-dir "$root/$v-$site"
  done
done
python scripts/plot_mjlab_aux.py "$root/aux-left_wrist_yaw_link" "$root/aux-torso_link" --output "$root/response.png"
```

绘图用 matplotlib。躯干仅支持学生 stable 单点回放，在回放中用 torso_link 替换左肩交互点，保持六个点和两个手腕，训练物理、奖励和施力分布不变。涉及全部六个点的奖励可能受替换影响，应优先比较根部运动和受力点无关的指标。

aux 非 Viser 回放写出 auxiliary.csv 和 summary.json。分轴 RMSE 和 F1 统计整段回放，包含无载帧。延迟从真实超阈首个采样点到同一段内概率首次向上越过 0.5，分辨率 20 ms。预先持续报高不算命中。漏检为 null，需同时报告漏检数。无正例且无预测正例时 F1 为 null。该延迟衡量超阈检测，不能直接解释为机器人起步延迟。
