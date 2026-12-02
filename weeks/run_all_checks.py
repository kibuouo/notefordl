"""一键回归测试入口：串联验证 W03-W10 全部核心模块单测与 W11 合成点云补全冒烟训练。

用途：
    每当你修改了某个核心算子或尝试 W12 模块改进后，都可以直接运行：
        .venv/bin/python weeks/run_all_checks.py
    在几秒内快速确认没有引入维度错误、数值退化或 NaN 梯度。
"""

import sys
from pathlib import Path

# 确保项目根目录在模块搜索路径中
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from weeks.w03_rnn.scratch_rnn import run_unit_test as test_w03
from weeks.w04_transformer.self_attention import run_unit_test as test_w04
from weeks.w05_mamba.selective_ssm import run_unit_test as test_w05
from weeks.w06_pointnet.pointnet import run_unit_test as test_w06
from weeks.w07_pointnet2_dgcnn.ops_and_edgeconv import run_unit_test as test_w07
from weeks.w08_point_transformer.point_transformer import run_unit_test as test_w08
from weeks.w09_completion_arch.pcn import run_unit_test as test_w09
from weeks.w10_completion_metrics.metrics import run_unit_test as test_w10
from weeks.w11_w12_baseline.train_pcn_template import run_training as smoke_w11


def main() -> None:
    print("=== Running W03-W10 Unit Tests ===")
    test_w03()  # W03: ScratchRNN 与官方 nn.RNN 数值对齐
    test_w04()  # W04: TransformerBlock 置换等变性与 Cross-Attention
    test_w05()  # W05: Selective SSM / MambaBlock 前向与反向梯度
    test_w06()  # W06: PointNetCls 置换不变性与 T-Net 正交正则
    test_w07()  # W07: FPS 无重复采样、KNN 与 EdgeConv
    test_w08()  # W08: PointTransformerLayer 局部向量注意力与平移不变性
    test_w09()  # W09: PCN 粗/细补全输出与 GeometryAwareBlock
    test_w10()  # W10: CD-L1/CD-L2/F-Score 解析解与重合点无 NaN 梯度

    print("\n=== Running W11 Synthetic PCN Smoke Train ===")
    # 仅跑 2 个 epoch、每轮最多 3 个 batch，快速验证训练与评估全链路
    smoke_w11(epochs=2, batch_size=16, lr=1e-3, max_batches=3)
    print("\nALL CHECKS PASSED!")


if __name__ == "__main__":
    main()
