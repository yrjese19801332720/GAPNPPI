# GAP-NPPI: Graph-Augmented Protein Language Model for Non-canonical PPI Prediction

## 项目概述

GAP-NPPI是一个基于图增强蛋白质语言模型的非规范蛋白质相互作用（PPI）预测系统。该系统结合了先进的蛋白质语言模型（ESM）和图神经网络（GNN），利用上下文思维链（COT）生成和强化学习（PPO）技术，实现高精度的非规范蛋白质相互作用预测。

### 问题定义

非规范蛋白质相互作用（Non-canonical PPI）是指不遵循经典结构域-结构域相互作用模式的蛋白质相互作用。这些相互作用在许多生物过程中起着关键作用，但由于其复杂性和多样性，传统的计算方法难以准确预测。

### 方法介绍

GAP-NPPI系统采用了以下核心技术：

1. **蛋白质语言模型编码**：使用ESM-2模型对蛋白质序列进行编码，捕获丰富的序列信息。

2. **图神经网络**：构建蛋白质相互作用图，利用GNN学习蛋白质之间的复杂关系。

3. **上下文思维链生成**：生成解释性的思维链，提高模型的可解释性和预测准确性。

4. **强化学习优化**：使用PPO算法优化模型，增强其预测能力和稳定性。

## 安装指南

### 环境要求

- Python 3.9+ 
- PyTorch 2.0+ 
- CUDA 11.7+ (推荐，用于GPU加速)

### 安装步骤

1. **克隆仓库**

```bash
git clone https://github.com/your-username/GAPNPPI.git
cd GAPNPPI
```

2. **创建虚拟环境**

```bash
# 使用conda
conda create -n gapnppi python=3.9
conda activate gapnppi

# 或使用venv
python -m venv gapnppi-env
source gapnppi-env/bin/activate  # Linux/macOS
.gapnppi-envScriptsactivate   # Windows
```

3. **安装依赖**

```bash
# 安装核心依赖
pip install -r requirements.txt

# 安装开发依赖（可选，用于测试和开发）
pip install -r requirements-dev.txt
```

4. **安装预训练模型**

GAP-NPPI需要ESM-2预训练模型：

```bash
# 自动下载并缓存ESM-2模型
python -c "from transformers import AutoModel; AutoModel.from_pretrained('facebook/esm2_t33_650M_UR50D')"
```

## 快速开始

### 运行推理示例

使用预训练模型进行非规范PPI预测：

```bash
# 使用示例数据运行推理
python experiments/deployment/run_inference.py --config configs/inference_config.yaml
```

### 运行训练示例

训练一个新的GAP-NPPI模型：

```bash
# 使用示例配置运行训练
python experiments/training/run_training.py --config configs/training_config.yaml
```

### 评估模型

评估训练好的模型性能：

```bash
# 评估模型
python experiments/evaluation/evaluate_model.py --model_path outputs/model_checkpoint.pth --data_path data/test_data.csv
```

## 项目结构

```
GAPNPPI/
├── data/                    # 数据目录
│   ├── processed/           # 处理后的数据
│   ├── raw/                 # 原始数据
│   └── external/            # 外部数据
├── models/                  # 模型实现
│   ├── esm_encoder.py       # ESM编码器
│   ├── gnn_ppi.py           # GNN PPI模型
│   ├── cot_generator.py     # COT生成器
│   └── rl_framework.py      # 强化学习框架
├── utils/                   # 工具函数
│   ├── data_processing.py   # 数据处理工具
│   ├── optimization.py      # 性能优化工具
│   ├── metrics.py           # 评估指标
│   └── debugging.py         # 调试工具
├── experiments/             # 实验代码
│   ├── training/            # 训练脚本
│   ├── evaluation/          # 评估脚本
│   └── deployment/          # 部署脚本
├── configs/                 # 配置文件
│   ├── base.yaml            # 基础配置
│   ├── model.yaml           # 模型配置
│   └── training.yaml        # 训练配置
├── tests/                   # 测试套件
│   ├── test_data.py         # 数据模块测试
│   ├── test_models.py       # 模型测试
│   └── test_training.py     # 训练测试
├── docs/                    # 项目文档
│   ├── index.md             # 主文档
│   ├── api_reference.md     # API参考
│   └── tutorials/           # 教程
├── benchmarks/              # 基准测试
├── analysis/                # 模型分析
└── main.py                  # 主入口点
```

## 核心功能

### 1. 蛋白质序列编码

使用ESM-2模型将蛋白质序列转换为高维嵌入表示，捕获序列的上下文信息和结构特征。

### 2. 图构建与表示学习

构建蛋白质相互作用图，使用GNN学习蛋白质节点的表示，捕获蛋白质之间的复杂关系。

### 3. 上下文思维链生成

生成解释性的思维链，帮助模型理解蛋白质相互作用的机制，提高预测的可解释性。

### 4. 强化学习优化

使用PPO算法优化模型，通过奖励函数引导模型学习更准确的预测模式。

### 5. 相似性匹配

通过相似性匹配器识别具有相似功能或结构的蛋白质，增强模型的泛化能力。

## 详细教程

### 1. 准备自己的数据

#### 数据格式

GAP-NPPI支持以下数据格式：

```csv
# 蛋白质对数据
gene1,gene2,sequence1,sequence2,label
A,B,MAGNVPQ...YID,QLNVIR...TKS,1
C,D,PIKLSN...VHF,AGKLMP...DRY,0
```

其中：
- `gene1` 和 `gene2` 是蛋白质基因名
- `sequence1` 和 `sequence2` 是蛋白质氨基酸序列
- `label` 是相互作用标签（1表示相互作用，0表示不相互作用）

#### 数据预处理

使用数据处理工具预处理数据：

```python
from utils.data_processing import PPIDataset, ProteinPreprocessor

# 初始化预处理器
preprocessor = ProteinPreprocessor(esm_model_name="facebook/esm2_t33_650M_UR50D")

# 处理数据
dataset = PPIDataset(
    data_path="your_data.csv",
    preprocessor=preprocessor,
    max_length=1024
)

# 保存处理后的数据
dataset.save("processed_data.pkl")
```

### 2. 训练自定义模型

#### 配置模型

创建自定义训练配置文件 `custom_training.yaml`：

```yaml
# 模型配置
model:
  esm_encoder:
    model_name: "facebook/esm2_t33_650M_UR50D"
    hidden_size: 1280
    output_size: 128
  
  gnn:
    type: "GAT"
    num_layers: 3
    hidden_size: 128
    num_heads: 4
  
  cot_generator:
    llm_model: "gpt2"
    max_length: 100
    temperature: 0.7

# 训练配置
training:
  batch_size: 32
  epochs: 100
  learning_rate: 1e-4
  gradient_accumulation_steps: 4
  mixed_precision: true
  
  # 强化学习配置
  rl:
    enable: true
    ppo_epochs: 4
    clip_epsilon: 0.2
    value_loss_coef: 0.5
    entropy_coef: 0.01

# 数据配置
data:
  train_path: "data/train.csv"
  val_path: "data/val.csv"
  test_path: "data/test.csv"
  max_length: 1024

# 输出配置
output:
  save_dir: "outputs/custom_model"
  save_every: 10
  log_every: 100
```

#### 运行训练

```bash
python experiments/training/run_training.py --config custom_training.yaml
```

### 3. 模型评估和解释

#### 评估模型性能

```python
from experiments.evaluation.evaluate_model import evaluate_model

# 评估模型
metrics = evaluate_model(
    model_path="outputs/model_checkpoint.pth",
    data_path="data/test.csv",
    batch_size=64,
    device="cuda"
)

print("评估结果:")
print(f"准确率: {metrics['accuracy']:.4f}")
print(f"精确率: {metrics['precision']:.4f}")
print(f"召回率: {metrics['recall']:.4f}")
print(f"F1分数: {metrics['f1']:.4f}")
print(f"AUC-ROC: {metrics['auc_roc']:.4f}")
```

#### 解释预测结果

使用COT生成器解释模型预测：

```python
from models.cot_generator import COTGenerator
from models.esm_encoder import ESMEncoder

# 加载模型
encoder = ESMEncoder(model_name="facebook/esm2_t33_650M_UR50D")
cot_generator = COTGenerator(llm_model="gpt2")

# 蛋白质序列
seq1 = "MAGNVPQ...YID"
seq2 = "QLNVIR...TKS"

# 获取蛋白质嵌入
emb1 = encoder.encode(seq1)
emb2 = encoder.encode(seq2)

# 生成思维链解释
explanation = cot_generator.generate_cot(emb1, emb2, predicted_label=1)
print("思维链解释:")
print(explanation)
```

### 4. 部署到生产环境

#### 启动推理服务器

```bash
# 启动推理服务器
python experiments/deployment/inference_server.py --config configs/deployment_config.yaml
```

#### 使用API进行预测

```python
import requests
import json

# API端点
url = "http://localhost:8000/predict"

# 输入数据
payload = {
    "gene1": "A",
    "gene2": "B",
    "sequence1": "MAGNVPQ...YID",
    "sequence2": "QLNVIR...TKS"
}

# 发送请求
response = requests.post(url, json=payload)

# 获取结果
result = response.json()
print("预测结果:")
print(f"相互作用概率: {result['probability']:.4f}")
print(f"预测标签: {result['label']}")
print(f"解释: {result['explanation']}")
```

## API参考

### 核心模块

#### 1. ESMEncoder

```python
from models.esm_encoder import ESMEncoder

encoder = ESMEncoder(model_name="facebook/esm2_t33_650M_UR50D")
embedding = encoder.encode(protein_sequence)
```

**功能**：使用ESM模型对蛋白质序列进行编码。

**参数**：
- `model_name`: ESM模型名称
- `device`: 计算设备（"cuda"或"cpu"）

**方法**：
- `encode(sequence)`: 编码单个蛋白质序列
- `batch_encode(sequences)`: 批量编码多个蛋白质序列

#### 2. GNN_PPI

```python
from models.gnn_ppi import GNN_PPI

model = GNN_PPI(
    node_feature_size=1280,
    gnn_hidden_size=128,
    num_gnn_layers=3,
    num_attention_heads=4
)

prediction = model(node_features, adjacency_matrix)
```

**功能**：图神经网络PPI预测模型。

**参数**：
- `node_feature_size`: 节点特征维度
- `gnn_hidden_size`: GNN隐藏层维度
- `num_gnn_layers`: GNN层数
- `num_attention_heads`: 注意力头数量

**方法**：
- `forward(node_features, adjacency_matrix)`: 前向传播

#### 3. COTGenerator

```python
from models.cot_generator import COTGenerator

cot_gen = COTGenerator(llm_model="gpt2")
explanation = cot_gen.generate_cot(emb1, emb2, predicted_label=1)
```

**功能**：上下文思维链生成器。

**参数**：
- `llm_model`: 语言模型名称
- `max_length`: 生成文本的最大长度
- `temperature`: 生成温度

**方法**：
- `generate_cot(emb1, emb2, predicted_label)`: 生成思维链解释

#### 4. PPORLFramework

```python
from models.rl_framework import PPORLFramework

rl_agent = PPORLFramework(
    model=model,
    learning_rate=1e-5,
    ppo_epochs=4,
    clip_epsilon=0.2
)

rl_agent.update(batch_data)
```

**功能**：PPO强化学习框架。

**参数**：
- `model`: 要优化的模型
- `learning_rate`: 学习率
- `ppo_epochs`: PPO训练轮数
- `clip_epsilon`: PPO裁剪参数

**方法**：
- `update(batch_data)`: 更新模型参数
- `get_action(state)`: 获取动作

## 性能优化

### 使用梯度累积

```python
from utils.optimization import Optimizer

optimizer = Optimizer(
    model=model,
    optimizer=torch.optim.AdamW(model.parameters()),
    gradient_accumulation_steps=4,
    mixed_precision=True
)

# 训练循环
for batch in dataloader:
    optimizer.zero_grad()
    loss = model(batch)
    optimizer.backward(loss)
    optimizer.step()
```

### 动态批量大小

```python
from utils.optimization import dynamic_batch_size

# 根据序列长度调整批量大小
sequence_lengths = torch.tensor([len(seq) for seq in batch_sequences])
new_batch_size = dynamic_batch_size(sequence_lengths, base_batch_size=32, max_tokens=4096)
```

### 图邻居采样

```python
from utils.optimization import graph_neighbor_sampling

# 进行图邻居采样
sampled_graph = graph_neighbor_sampling(
    adjacency_matrix=adj_matrix,
    node_idx=target_nodes,
    sizes=[10, 5]
)
```

## 常见问题

### Q: 如何处理长蛋白质序列？

A: GAP-NPPI支持序列截断和滑动窗口处理。可以在数据预处理时设置`max_length`参数，或者使用`sliding_window`参数进行窗口分割。

```python
preprocessor = ProteinPreprocessor(
    esm_model_name="facebook/esm2_t33_650M_UR50D",
    max_length=1024,
    sliding_window=True,
    window_size=512,
    overlap=128
)
```

### Q: 如何提高模型训练速度？

A: 可以尝试以下优化：
1. 使用混合精度训练 (`mixed_precision=True`)
2. 增加批量大小或使用梯度累积
3. 使用更轻量级的ESM模型（如`esm2_t6_8M_UR50D`）
4. 启用数据并行或分布式训练

### Q: 如何解释模型的预测结果？

A: GAP-NPPI提供了两种解释方式：
1. 使用`COTGenerator`生成思维链解释
2. 使用注意力权重可视化工具查看蛋白质之间的重要相互作用区域

## 引用

如果您使用GAP-NPPI系统，请引用以下论文：

```
@article{gapnppi2023,
  title={GAP-NPPI: Graph-Augmented Protein Language Model for Non-canonical PPI Prediction},
  author={Your Name and Collaborators},
  journal={Journal Name},
  year={2023},
  volume={xx},
  pages={xx-xx}
}
```

## 联系方式

如有任何问题或建议，请联系：

- 项目主页: https://github.com/your-username/GAPNPPI
- 邮箱: your-email@example.com

## 许可证

GAP-NPPI采用MIT许可证，详情请见LICENSE文件。