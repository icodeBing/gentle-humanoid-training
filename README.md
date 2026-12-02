# GentleHumanoid: Whole Body Motion Tracking with Compliance - Training

[![Home Page](https://img.shields.io/badge/Project-Website-C27185.svg)](https://gentle-humanoid.axell.top/#/) 
[![arXiv](https://img.shields.io/badge/Arxiv-2511.04679-b31b1b.svg?logo=arXiv)](https://arxiv.org/abs/2511.04679) 
[![Video](https://img.shields.io/badge/Video-Demo-FF0000.svg?logo=youtube)](https://www.youtube.com/watch?v=rF6N2o0IQJg)
[![Online Demo](https://img.shields.io/badge/Online-Demo-3B82F6.svg?logo=demo)](https://gentle-humanoid.axell.top/#/demo)

This repository contains the official implementation of GentleHumanoid. For additional details, please refer to the [Project](https://gentle-humanoid.axell.top) page.

Main features:

*  A **universal** whole-body motion tracking policy,  training and evaluation pipeline.

* Enabling training **with or without compliance**.

* Dataset support including preprocessing for AMASS, Inter-X, and LAFAN.

A **demo** of the pretrained policies, shows different force control settings, and a single model generalizing across diverse motions, is available [here](https://gentle-humanoid.axell.top/#/demo).

Instructions for **real-robot deployment** and the use of **pretrained models** on new motion sequences are available [here](https://github.com/Axellwppr/gentle-humanoid/).

## Installation

1. Create a Conda environment.
```bash
conda create -n gentle python=3.10
conda activate gentle
```

2. Install Torch.
```bash
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
```

3. Install Isaac Sim. Support Ubuntu 22.04 only. For 20.04, please check [here](https://isaac-sim.github.io/IsaacLab/v2.1.0/source/setup/installation/binaries_installation.html).
```bash
pip install 'isaacsim[all,extscache]==4.5.0' --extra-index-url https://pypi.nvidia.com
# Test Isaacsim
isaacsim
```
4. Install Isaac Lab.
```
cd <where you want to install IsaacLab>
git clone git@github.com:isaac-sim/IsaacLab.git
cd IsaacLab
git checkout v2.2.0
./isaaclab.sh -i none
```

5. Install GentleHumanoid.
```
cd <where you want to install repo>
git clone https://github.com/Axellwppr/gentle-humanoid-training
cd gentle-humanoid-training
pip install -e .
```

## Motion Dataset Preparation

### Retargeting with GMR

We use GMR to retarget the [AMASS](https://amass.is.tue.mpg.de/), [Inter-X](https://github.com/liangxuy/Inter-X), and [LAFAN](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) datasets. The output format is a dataset containing a series of npz files with the following fields:

- `fps`: Frame rate
- `root_pos`: Root position
- `root_rot`: Root rotation in quaternion format (xyzw)
- `dof_pos`: Degrees of freedom positions
- `local_body_pos`: Local body positions
- `local_body_rot`: Local body rotations
- `body_names`: List of body names
- `joint_names`: List of joint names

You can use the [modified version of GMR](https://github.com/Axellwppr/GMR) to directly export npz files that meet the requirements.

Note: When processing the Inter-X dataset, you need to handle the coordinate axis definition differences from AMASS and the missing framerate. Please refer to [here](https://github.com/Axellwppr/GMR/blob/c8970d755519d9bb6e79786a3fb43649b71198fa/scripts/smplx_to_robot_dataset.py#L155) for details.

You should organize the processed datasets in the following structure:
```
<dataset_root>/
    AMASS/ACCAD/Female1General_c3d/A1_-_Stand_stageii.npz
    ...
    LAFAN/walk1_subject1.npz
    ...
    InterX/G001T000A000R000/P1.npz
```

### Dataset Building

Modify `DATASET_ROOT` in `generate_dataset.sh` to point to your dataset root directory, then run the script to generate the dataset:
```
bash generate_dataset.sh
```

The dataset will be generated in the `dataset/` directory, and the code will automatically load these datasets. You can also use the `MEMATH` environment variable to specify the dataset root path.

## Training

You can use the provided `train.sh` script to run the full training pipeline. Modify the global configuration section in `train.sh` to set your WandB account and other parameters, then run:

```bash
bash train.sh
```

By default, `train.sh` trains the GentleHumanoid policy (with compliance). If you want to train a baseline tracking policy (without compliance), please uncomment the corresponding lines in `train.sh`:

```bash
run_pipeline "G1/G1_gentle" "gt" "<date>" # by default, GentleHumanoid policy with compliance
run_pipeline "G1/G1_no_force" "noforce" "<date>" # baseline tracking policy without force perturbation
run_pipeline "G1/G1_extreme_force" "extremeforce" "<date>" # baseline tracking policy with force perturbation
```

Under standard settings, training takes approximately 5 hours on 4× A100 GPUs.
If GPU memory is constrained, it is recommended to appropriately tune the `NPROC` and `num_envs` parameters in `train.sh` and `cfg/task/G1/G1.yaml`, respectively.
Such adjustments may increase training time and could affect training performance to some extent.

## Evaluation

```bash
python scripts/eval.py --run_path ${wandb_run_path} -p # p for play
python scripts/eval.py --run_path ${wandb_run_path} -p --export # export the policy to onnx (sim2real)
```

For a local checkpoint, export with one environment and no GUI:

```bash
python scripts/eval.py --checkpoint <run_dir>/files/checkpoint_final.pt --export-only
```

This writes `policy.onnx`, `policy.pt` (TorchScript, load with `torch.jit.load`),
and `policy.json` under a new `scripts/exports/<task>-<timestamp>/` directory,
then exits. The checkpoint must have its matching `cfg.yaml` beside it.
Student exports (adapt/finetune) take one **raw**, unnormalized float32
`policy` tensor `[batch, observation_dim]` and return one deterministic raw
`action` tensor `[batch, 29]` for G1. Normalization is included; action scaling,
delay, filtering and PD must be applied by the deployment controller.
Teacher exports additionally require the privileged `priv` input.
The exporter uses `dynamo=False` to avoid the ONNXScript `Gemm/transB`
serialization failure. It checks the ONNX model, runs ONNX Runtime, compares
four input cases against PyTorch (including batches 1 and 3), and verifies
TorchScript reload. The rollout/deployment comparison also checks three cases.
Only after all checks pass does it publish the files and print
`[Export] Completed`. This verifies inference parity, not MuJoCo behavior.

### Visualizing the external force during replay

`--video` runs headless, so the viewport-only debug arrows are not recorded. Add
`--show-force` to burn the applied force into the frames and dump it to a csv:

```bash
python scripts/eval.py --checkpoint <run_dir>/files/checkpoint_final.pt --video --show-force
# -> scripts/videos/recording-<time>.mp4
# -> scripts/videos/force-<time>.csv   (step, time, body, fx, fy, fz, |F|, |F_expected|, safe_limit)
```

The quantity shown is `command_manager.force_applied_w` (`[num_envs, 6, 3]`, world frame,
Newton): the virtual spring force applied to `shoulder_yaw`, `wrist_roll` and `hand_mimic`
of both arms at every physics substep (see `MotionTrackingCommand_impedance.force_apply`).
In a GUI run (`-p`) the same quantity is already drawn as blue arrows by `debug_draw`.
In controlled payload experiments, the overlay and `force-*.csv` instead show the
total external force including the independent payload; `bodies.csv` separates its components.

### Controlled single-policy compliance experiments

Use `--experiment force --force-vector 0 10 0 --safe-force 10` to apply a fixed
world-frame force to an upper-body link and the same force to the compliant reference
dynamics. `spring` and equivalent `load` modes are also available. These support
`--duration`, `--dataset`, `--motion-id`, force timing, video arrows, and separate
force/position/torque logs. Use `--experiment none` for an unloaded reference. Full
commands and interpretation are in
[单策略上肢柔顺实验说明](docs/interaction_experiments_zh.md).

### Local MuJoCo sim2sim (Isaac SETTLE students)

Use a separate CPU environment; no Isaac/CUDA/PyTorch runtime is required:

```bash
bash scripts/setup_sim2sim.sh
bash scripts/run_sim2sim.sh --export-dir /path/to/G1SETTLE-export
```

The runner reconstructs the robot from the checked-in training USD, maps joints
by exported names, and reproduces the SETTLE observation histories and action
processing. The GUI runs continuously: double-left-click a link, then hold
Ctrl and right-drag to apply force (Shift changes plane). Space pauses, R
resets, Q exits. For interactive constant force: F toggles, 0 releases,
1/2/3/4 select 5/10/15/25 N, X/Y/Z set a world axis, V reverses it,
B cycles training load points, and J binds the selected link.
Headless, video, fixed-force and spring tests are also available.
See [SIM2SIM.md](SIM2SIM.md) for commands, verified results, physical differences,
and the compatibility requirements for future mjlab models.
