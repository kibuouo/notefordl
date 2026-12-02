# notefordl — 从深度学习到三维点云补全（12 周学习与科研仓库）

- **12 周深度讲义**：[docs/12周深度学习与三维点云补全讲义.md](docs/12周深度学习与三维点云补全讲义.md)（已同步至 Google Drive `Workspaces/notefordl-docs/`）
- **Python 环境**：`.venv/bin/python`（PyTorch + Apple Silicon MPS）

---

## 仓库目录结构

```text
notefordl/
├── docs/                  # 深度讲义与学习笔记
├── weeks/                 # W01–W12 主线学习代码与公共工具
│   ├── utils/             # 设备管理、随机种子、SVG 训练曲线导出
│   ├── w01_mlp/           # W01: 线性回归最小示例 + MNIST MLP
│   ├── w02_cnn_resnet/    # W02: ResidualBlock + MNIST ResCNN + CIFAR-10 PlainNet vs ResNet
│   ├── w03_rnn/           # W03: 手写 ScratchRNN（含官方 nn.RNN 对齐单测 & 序列 MNIST）
│   ├── w04_transformer/   # W04: 手写 Multi-Head Attention & Pre-LN TransformerBlock
│   ├── w05_mamba/         # W05: 教学版选择性状态空间（S6）& MambaBlock
│   ├── w06_pointnet/      # W06: PointNet（T-Net + 正交正则 + 置换不变性验证）
│   ├── w07_pointnet2_dgcnn/  # W07: FPS / KNN / index_points / DGCNN EdgeConv
│   ├── w08_point_transformer/ # W08: Point Transformer 局部向量自注意力 + 3D 相对位置编码
│   ├── w09_completion_arch/   # W09: 点云补全 PCN & PoinTr GeometryAwareBlock
│   ├── w10_completion_metrics/ # W10: 分块防 OOM 版 CD-L1 / CD-L2 / F-Score
│   ├── w11_w12_baseline/  # W11–W12: 端到端点云补全 Baseline 与消融实验模板
│   └── run_all_checks.py  # 一键回归自测入口
├── scripts/               # 独立科研绘图脚本（如 S3DIS 柱状图 / 折线图）
├── data/                  # 统一数据集目录（已加入 .gitignore）
├── outputs/               # 统一实验日志、模型权重与图表归档（已加入 .gitignore）
└── archive/               # 早期 Python 基础与爬虫项目归档
    └── python_basics/
```

---

## 12 周学习进度与运行命令

| 周次 | 学习任务 | 对应代码 | 快速运行命令 |
| :---: | :--- | :--- | :--- |
| **W01** | PyTorch、MLP、训练流程 | `weeks/w01_mlp/mnist_mlp.py` | `.venv/bin/python weeks/w01_mlp/mnist_mlp.py` |
| **W02** | CNN、BatchNorm、ResNet 对照 | `weeks/w02_cnn_resnet/cifar10_resnet_compare.py` | `.venv/bin/python weeks/w02_cnn_resnet/cifar10_resnet_compare.py --depth 20 --epochs 50` |
| **W03** | RNN、LSTM、GRU（手写简化 RNN） | `weeks/w03_rnn/scratch_rnn.py` | `.venv/bin/python weeks/w03_rnn/scratch_rnn.py --mode train --arch scratch_rnn --epochs 5` |
| **W04** | Attention、Transformer | `weeks/w04_transformer/self_attention.py` | `.venv/bin/python weeks/w04_transformer/self_attention.py` |
| **W05** | SSM、Mamba 状态更新 | `weeks/w05_mamba/selective_ssm.py` | `.venv/bin/python weeks/w05_mamba/selective_ssm.py` |
| **W06** | PointNet 点云分类 | `weeks/w06_pointnet/pointnet.py` | `.venv/bin/python weeks/w06_pointnet/pointnet.py` |
| **W07** | PointNet++、DGCNN（FPS/KNN/EdgeConv） | `weeks/w07_pointnet2_dgcnn/ops_and_edgeconv.py` | `.venv/bin/python weeks/w07_pointnet2_dgcnn/ops_and_edgeconv.py` |
| **W08** | Point Transformer 向量注意力 | `weeks/w08_point_transformer/point_transformer.py` | `.venv/bin/python weeks/w08_point_transformer/point_transformer.py` |
| **W09** | 点云补全架构（PCN / PoinTr） | `weeks/w09_completion_arch/pcn.py` | `.venv/bin/python weeks/w09_completion_arch/pcn.py` |
| **W10** | 点云补全损失与评价指标（CD / F-Score） | `weeks/w10_completion_metrics/metrics.py` | `.venv/bin/python weeks/w10_completion_metrics/metrics.py` |
| **W11** | 点云补全 Baseline 训练 | `weeks/w11_w12_baseline/train_pcn_template.py` | `.venv/bin/python weeks/w11_w12_baseline/train_pcn_template.py --epochs 20` |
| **W12** | 模块改进与消融实验 | 基于 `weeks/w11_w12_baseline/` 扩展消融 | 按讲义 W12 规范对比 CD-L1 / CD-L2 / F1 / Params |

---

## 一键自测

修改任何模块后，均可运行以下命令校验所有核心模块与合成训练流水线：

```bash
.venv/bin/python weeks/run_all_checks.py
```
