# iLRM 项目运行清单

从零开始到成功运行训练的完整步骤指南。

---

## 概览

本清单包含两条可并行执行的路径：

```
环境准备: [1] → [2] → [3] → [3.5] → [4] → [4.5] ─┐
                                                   ├→ [8] → [9]
数据准备: [5] → [6] → [7] ────────────────────────┘
```

**注意**: 步骤 3.5（安装 VS Build Tools）和 4.5（降级 numpy）是 Windows 必需的额外步骤。

---

## 第一部分：环境准备

### 步骤 1：创建并激活 Python 虚拟环境

```bash
conda create -n ilrm python=3.10 -y
conda activate ilrm
```

- [ ] 完成

---

### 步骤 2：安装 PyTorch 和 CUDA 支持

根据您的 CUDA 版本选择对应命令：

```bash
# CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

验证安装：

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"
```

- [ ] 完成

---

### 步骤 3：安装项目依赖

```bash
cd D:\jttzz\py\iLRM
pip install -r requirements.txt
```

关键依赖包括：
- `pytorch_lightning` - 训练框架
- `hydra-core` - 配置管理
- `xformers` - 高效注意力机制
- `timm` - Vision Transformer
- `lpips` - 感知损失
- `einops` - 张量操作
- `wandb` - 实验追踪（可选）

- [ ] 完成

---

### 步骤 3.5：安装 Visual Studio Build Tools（Windows 必需）

gsplat 需要 JIT 编译 CUDA 代码，必须安装 C++ 编译器。

1. 下载 Visual Studio Build Tools：
   - 访问 https://visualstudio.microsoft.com/visual-cpp-build-tools/
   - 下载 "Build Tools for Visual Studio 2022"

2. 安装时选择：
   - **"Desktop development with C++"** 工作负载
   - 确保勾选 **MSVC v143** 和 **Windows 10/11 SDK**

3. 安装完成后**重启电脑**

验证安装：
```bash
where cl
# 应输出类似：C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\...\bin\Hostx64\x64\cl.exe
```

- [ ] 完成

---

### 步骤 4：安装 gsplat CUDA 渲染库

```bash
pip install gsplat
```

如果安装失败，检查：
1. CUDA toolkit 版本是否与 PyTorch 匹配
2. 查看 `gsplat_build.log` 了解之前的构建情况
3. 确保安装了 C++ 编译器（Windows 需要 Visual Studio Build Tools）

- [ ] 完成

---

### 步骤 4.5：降级 numpy 版本

numpy 2.x 与某些编译库不兼容，需要降级到 1.x：

```bash
pip install "numpy<2.0"
```

验证：
```bash
python -c "import numpy; print(numpy.__version__)"
# 应输出 1.26.x
```

- [ ] 完成

---

## 第二部分：数据准备

### 步骤 5：下载 RealEstate10K 预处理数据集

1. 访问 pixelSplat 项目：https://github.com/dcharatan/pixelsplat
2. 按照说明下载预处理好的 RE10K 数据集（`.torch` 格式）

数据集结构应为：

```
/your/path/re10k/
├── train/
│   ├── index.json          # 场景索引文件
│   ├── chunk_000.torch     # 预处理数据块
│   ├── chunk_001.torch
│   └── ...
├── val/
│   ├── index.json
│   └── chunk_*.torch
└── test/
    ├── index.json
    └── chunk_*.torch
```

> **重要提示**：这是预处理后的数据，不是原始视频/图像文件！

- [ ] 完成

---

### 步骤 6：修改数据集路径配置

编辑 `config/experiment/re10k.yaml`：

```yaml
dataset:
  roots: [D:\your\path\to\re10k]  # 改为您的数据集实际路径
```

或者修改默认配置 `config/dataset/re10k.yaml`：

```yaml
roots: [D:\your\path\to\re10k]
```

- [ ] 完成

---

### 步骤 7：配置训练模式和参数

编辑 `config/main.yaml`：

```yaml
# 1. 修改运行模式（默认是 test）
mode: train

# 2. 调整数据加载参数（根据您的硬件）
data_loader:
  train:
    batch_size: 4        # 根据 GPU 显存调整（32需要大显存）
    num_workers: 0       # Windows 建议设为 0

# 3. W&B 配置（可选）
wandb:
  mode: disabled         # 禁用 W&B，或改为 online 使用
  # entity: your_entity  # 如启用，填写您的账户名
```

可选调整：
- `trainer.max_steps`: 训练总步数（默认 100,001）
- `optimizer.lr`: 学习率（默认 4e-4）
- `checkpointing.every_n_train_steps`: 保存检查点频率（默认 20,000）

- [ ] 完成

---

## 第三部分：验证与运行

### 步骤 8：验证环境配置正确

运行以下测试确认环境正常：

```bash
cd D:\jttzz\py\iLRM

# 测试基础依赖
python -c "import torch; import pytorch_lightning; import hydra; print('基础依赖 OK')"

# 测试模型模块
python -c "from src.model.encoder import get_encoder; print('Encoder 模块 OK')"

# 测试数据模块
python -c "from src.dataset.data_module import DataModule; print('DataModule 模块 OK')"

# 测试渲染器
python -c "import gsplat; print('gsplat 渲染器 OK')"
```

如有导入错误，根据提示安装缺失的包。

- [ ] 完成

---

### 步骤 9：启动训练

```bash
cd D:\jttzz\py\iLRM

# 方式 1：使用默认配置
python -m src.main +experiment=re10k

# 方式 2：指定 GPU
set CUDA_VISIBLE_DEVICES=0
python -m src.main +experiment=re10k

# 方式 3：覆盖部分参数
python -m src.main +experiment=re10k ^
    trainer.max_steps=10000 ^
    data_loader.train.batch_size=2 ^
    optimizer.lr=2e-4
```

训练产物保存位置：
- 检查点：`checkpoints/`
- 日志：`outputs/` (Hydra 默认输出目录)

- [ ] 完成

---

## 附录

### A. 常见问题

| 问题 | 解决方案 |
|------|----------|
| CUDA out of memory | 减小 `batch_size`（如改为 1 或 2） |
| num_workers 报错 | Windows 上设置 `num_workers: 0` |
| gsplat 编译失败 / `where cl` 失败 | 安装 Visual Studio Build Tools（步骤 3.5） |
| numpy.core.multiarray failed to import | 运行 `pip install "numpy<2.0"` 降级 numpy |
| xformers Flash Attention 不可用 | 修改 `transformer.py` 移除 `op=` 参数（见附录 E） |
| 找不到数据集 | 检查 `roots` 路径是否正确 |
| W&B 登录问题 | 设置 `wandb.mode: disabled` 禁用 |
| triton 警告 | 可忽略，不影响训练 |

### B. 测试/推理命令

训练完成后，运行测试：

```bash
python -m src.main +experiment=re10k ^
    mode=test ^
    dataset/view_sampler=evaluation ^
    checkpointing.load=checkpoints/your_checkpoint.ckpt
```

### C. 关键配置文件位置

| 文件 | 用途 |
|------|------|
| `config/main.yaml` | 主配置（模式、优化器、数据加载） |
| `config/experiment/re10k.yaml` | RE10K 实验配置 |
| `config/dataset/re10k.yaml` | 数据集配置 |
| `config/model/encoder/scale.yaml` | 编码器配置 |
| `src/main.py` | 训练入口文件 |

### D. 硬件建议

| 配置项 | 最低要求 | 推荐配置 |
|--------|----------|----------|
| GPU 显存 | 8GB | 24GB+ |
| batch_size | 1-2 | 8-32 |
| 系统内存 | 16GB | 32GB+ |
| 存储空间 | 50GB（数据集） | 100GB+ |

### E. xformers Flash Attention 修复

如果遇到错误：
```
ValueError: Operator `memory_efficient_attention` does not support inputs...
`fa2F@0.0.0` is not supported because: operator wasn't built
```

需要修改 `src/model/encoder/scalable/transformer.py`，让 xformers 自动选择可用的注意力操作：

**修改前（第 94 行和第 134 行）：**
```python
x = xops.memory_efficient_attention(q, k, v, op=(xops.fmha.flash.FwOp, xops.fmha.flash.BwOp))
```

**修改后：**
```python
x = xops.memory_efficient_attention(q, k, v)
```

这样 xformers 会自动选择可用的后端（如 `cutlass` 或 `fa3`）。

---

## 检查清单汇总

- [x] 步骤 1：创建虚拟环境
- [x] 步骤 2：安装 PyTorch
- [x] 步骤 3：安装项目依赖
- [ ] 步骤 3.5：安装 Visual Studio Build Tools（Windows）
- [x] 步骤 4：安装 gsplat
- [x] 步骤 4.5：降级 numpy
- [x] 步骤 5：下载数据集
- [x] 步骤 6：配置数据集路径
- [x] 步骤 7：配置训练参数
- [x] 步骤 8：验证环境
- [ ] 步骤 9：启动训练
