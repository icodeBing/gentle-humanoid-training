from setuptools import find_packages, setup

setup(
    name="active_adaptation",
    author="btx0424@SUSTech, Qingzhou Lu",
    keywords=["robotics", "rl"],
    packages=find_packages("."),
    install_requires=[
        "hydra-core",
        "omegaconf",
        "mujoco",
        "wandb",
        "tensorboard",
        "moviepy",
        "imageio",
        "xxhash",
        "einops",
        "termcolor",
        "setproctitle",
        "torch==2.7.0",
        "tensordict==0.7.2",
        "torchrl==0.7.2",
        "onnxscript",
        "onnx>=1.16",
        "onnxruntime"
    ],
)
