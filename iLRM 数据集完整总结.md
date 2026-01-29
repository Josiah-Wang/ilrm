### iLRM 数据集完整总结

📂 一、数据集目录结构
/dataset/re10k/
├── train/
│   ├── index.json              # 场景ID到chunk文件的映射
│   ├── chunk_000.torch         # 预处理的PyTorch数据文件
│   ├── chunk_001.torch
│   └── chunk_002.torch
│   └── ...
│
├── val/
│   └── index.json
│
└── test/
    ├── index.json
    ├── chunk_000.torch
    ├── chunk_001.torch
    └── ...
注意： 数据不是原始图像文件，而是预处理后的 .torch 文件！

📄 二、核心文件格式

1. index.json - 场景索引文件
位置： /dataset/re10k/{train|val|test}/index.json
格式：
json{
    "5aca87f95a9412c6": "chunk_000.torch",
    "322261824c4a3003": "chunk_000.torch",
    "17d9303ee77c3a3d": "chunk_001.torch"
}
含义：

.键：场景ID（16进制字符串）
.值：该场景所在的chunk文件名

作用： 快速定位某个场景在哪个chunk文件中

1. chunk_XXX.torch - 场景数据文件
格式： 一个Python列表，包含多个场景
[
    {
        "key": "5aca87f95a9412c6",  # 场景ID

        "cameras": [
            # 每一帧的相机参数
            相机参数_帧0,
            相机参数_帧1,
            相机参数_帧2,
            ...
        ],
        
        "images": [
            # 压缩的图像数据（JPEG/PNG编码 → UInt8 Tensor）
            压缩图像_帧0,
            压缩图像_帧1,
            压缩图像_帧2,
            ...
        ]
    },
    {
        "key": "另一个场景ID",
        "cameras": [...],
        "images": [...]
    },
    ...  # 更多场景
]
关键点：

每个chunk包含多个场景
图像以压缩格式存储（节省空间）
通过 PIL.Image.open(BytesIO(...)) 解压

1. evaluation_index_re10k.json - 测试视角配置
位置： assets/evaluation_index_re10k.json
格式：
{
    "5aca87f95a9412c6": {
        "context": [58, 133],           # 输入的2个视角（帧索引）
        "target": [84, 102, 129]        # 要重建的3个目标视角
    },
    "322261824c4a3003": {
        "context": [33, 78],
        "target": [38, 60, 61]
    },
    "e74ceac9043aa1b8": null           # 跳过的场景
}

```

**作用：** 指定测试时每个场景使用哪些帧作为输入和目标

---

## **🔄 三、数据加载完整流程**
```

┌─────────────────────────────────────────────────────┐
│ 1. 初始化阶段                                        │
├─────────────────────────────────────────────────────┤
│ • 读取 index.json → 构建场景ID到文件的映射          │
│ • 收集所有 chunk_*.torch 文件路径                   │
│ • 初始化视角采样器 (bounded)                        │
└─────────────────────────────────────────────────────┘
              ↓
┌─────────────────────────────────────────────────────┐
│ 2. 迭代数据阶段 (__iter__)                          │
├─────────────────────────────────────────────────────┤
│ FOR 每个 chunk 文件：                                │
│   ├─ torch.load(chunk) → 得到场景列表               │
│   │                                                  │
│   └─ FOR 每个场景 (example)：                       │
│       ├─ 提取 cameras 和 images                     │
│       ├─ convert_poses() → 外参、内参矩阵           │
│       ├─ view_sampler.sample() → 选择帧索引         │
│       │   • context: [58, 133]                       │
│       │   • target: [84, 102, 129]                   │
│       ├─ convert_images() → 解压图像                │
│       │   • 从压缩数据 → PIL Image → Tensor          │
│       │   • 归一化到 [0, 1]                          │
│       ├─ 验证 FOV 和图像尺寸                         │
│       ├─ 场景归一化（见下文）                        │
│       ├─ 构造 Example 字典                           │
│       ├─ 数据增强（训练时）                          │
│       └─ 图像裁剪 (360×640 → 180×320)               │
└─────────────────────────────────────────────────────┘
              ↓
┌─────────────────────────────────────────────────────┐
│ 3. 返回样本                                          │
├─────────────────────────────────────────────────────┤
│ yield Example 字典                                   │
└─────────────────────────────────────────────────────┘

📊 四、数据类型定义
Example 字典结构
Example = {
    "scene": "5aca87f95a9412c6",  # 场景ID

    "context": {  # 输入视角（2个）
        "extrinsics": Tensor[2, 4, 4],     # 相机外参（位置+旋转）
        "intrinsics": Tensor[2, 3, 3],     # 相机内参（焦距+中心）
        "image": Tensor[2, 3, 180, 320],   # RGB图像
        "index": Tensor[2]                 # [58, 133]
    },
    
    "target": {  # 目标视角（3个）
        "extrinsics": Tensor[3, 4, 4],
        "intrinsics": Tensor[3, 3, 3],
        "image": Tensor[3, 3, 180, 320],
        "index": Tensor[3]                 # [84, 102, 129]
    }
}

```

### **相机参数解释**

**外参矩阵 (4×4)：** 相机在世界坐标系中的位置和朝向
```

[R₁₁  R₁₂  R₁₃  tₓ]
[R₂₁  R₂₂  R₂₃  tᵧ]
[R₃₁  R₃₂  R₃₃  tᵨ]
[ 0    0    0    1 ]

R = 3×3 旋转矩阵
t = 3×1 平移向量

```

**内参矩阵 (3×3)：** 相机内部参数
```

[fₓ   0   cₓ]
[ 0  fᵧ   cᵧ]
[ 0   0    1]

fₓ, fᵧ = 焦距
cₓ, cᵧ = 图像中心点

🎯 五、场景归一化处理
目的
将不同场景统一到标准坐标系，便于模型学习
步骤

1. 计算平均相机姿态
pythonposition_avg = context_extrinsics[:, :3, 3].mean(dim=0)  # 平均位置
forward_avg = context_extrinsics[:, :3, 2].mean(dim=0)   # 平均朝向
2. 构建正交坐标系

正交化方向向量
构建标准右手坐标系

1. 重新定位
pythonextrinsics = torch.matmul(pos_avg_inv, extrinsics)

将场景中心移到原点附近

1. 缩放归一化
scene_scale = 1.0 / position_max
extrinsics[:, :3, 3] *= scene_scale
将相机距离归一化到 [-1, 1] 范围

效果： 所有场景都在统一的尺度和位置，便于模型处理

1. 验证集使用测试集数据
if self.stage == "val":
    return "test"  # 验证时读取test目录

⚙️ 六、关键配置参数
数据集配置 (config/dataset/re10k.yaml)
roots: [/dataset/re10k]              # 数据集路径（需修改）
image_shape: [180, 320]              # 最终图像尺寸
background_color: [0.0, 0.0, 0.0]   # 黑色背景
augment: true                        # 启用数据增强
test_len: -1                         # 测试全部数据
test_times_per_scene: 1              # 每个场景测试1次
skip_bad_shape: true                 # 跳过异常尺寸

视角采样配置 (config/dataset/view_sampler/bounded.yaml)
num_target_views: 1                  # 目标视角数量（实际是3）
num_context_views: 2                 # 输入视角数量
min_distance_between_context_views: 2    # 输入视角最小间隔
max_distance_between_context_views: 6    # 输入视角最大间隔
min_distance_to_context_views: 0         # 目标可以很近

```

---

## **🔑 七、重要发现总结**

### **1. 数据预处理的重要性**
- ❌ 不能直接使用原始图像
- ✅ 必须使用 pixelSplat 预处理的 `.torch` 文件

### **2. 图像压缩存储**
- 图像以 JPEG/PNG 压缩格式存储在 `.torch` 中
- 加载时需要 `PIL.Image.open()` 解压
- 节省大量存储空间

### **3. 图像尺寸变化**
```

原始: 360 × 640
  ↓ (加载后验证)
  ↓ (裁剪/缩放)
最终: 180 × 320

```

### **4. 2-view 重建含义**
```

输入: 2张不同视角的图像 + 相机参数
  ↓
模型: 构建3D场景表示 (Gaussian Splatting)
  ↓
输出: 3张新视角的渲染图像
  ↓
评估: 与真实图像对比 (PSNR, SSIM, LPIPS)

📝 八、你需要做的事
立即需要：

✅ 修改 config/dataset/re10k.yaml 中的 roots 路径
✅ 修改 config/main.yaml 中的 checkpointing.load 路径

准备数据集：

📦 访问 pixelSplat GitHub
📥 下载预处理的 RealEstate10K 数据（.torch 格式）
📁 确保包含 index.json 和所有 chunk_*.torch 文件

🎓 九、学到的核心概念
技术层面：

✅ PyTorch 数据集的实现方式
✅ 相机参数的表示（内参/外参矩阵）
✅ 3D场景的坐标归一化
✅ 视角采样策略
✅ 数据预处理的重要性

项目层面：

✅ 配置文件的组织方式
✅ 数据流水线的设计
✅ 大规模数据的处理技巧
✅ 代码模块化和复用