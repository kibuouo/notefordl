"""公共工具模块：硬件设备自动检测与实验可复现性（随机种子固定）。

在深度学习与科研消融实验中，固定随机种子和统一管理计算设备是保证对比公平的第一步。
"""

import random
import numpy as np
import torch


def get_device(prefer_mps: bool = True) -> torch.device:
    """按优先级自动选择训练设备：NVIDIA CUDA > Apple Silicon MPS > CPU。

    Args:
        prefer_mps: 在 Mac (M1/M2/M3/M4) 上是否优先启用 MPS GPU 加速。
            注：极少数冷门算子若在 MPS 上不支持，可临时传 False 回退到 CPU 排查。
    Returns:
        torch.device: 选中的计算设备对象。
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if prefer_mps and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int = 42) -> None:
    """固定 Python / NumPy / PyTorch 的随机数生成器，保证每次运行结果尽量可复现。

    说明：
        1. 影响范围包括：网络权重初始化、DataLoader 的 shuffle、Dropout 掩码、FPS 初始点等。
        2. 在 W12 做消融实验时，所有对照组必须调用相同的 set_seed(seed)。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        # 多卡 CUDA 环境下同步固定所有 GPU 的随机状态
        torch.cuda.manual_seed_all(seed)
