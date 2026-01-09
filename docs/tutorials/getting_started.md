# GAP-NPPI入门教程

本教程将指导您如何使用GAP-NPPI系统进行非规范蛋白质相互作用（PPI）预测。我们将覆盖从环境设置到模型训练和推理的完整流程。

## 1. 环境设置

### 1.1 安装依赖

GAP-NPPI需要Python 3.9+和PyTorch 2.0+。首先，克隆仓库并安装依赖：

```bash
# 克隆仓库
git clone https://github.com/your-username/GAPNPPI.git
cd GAPNPPI

# 创建并激活虚拟环境
python -m venv gapnppi-env
source gapnppi-env/bin/activate  # Linux/macOS
.gapnppi-envScriptsactivate   # Windows

# 安装核心依赖
pip install -r requirements.txt

# 安装开发依赖（可选）
pip install -r requirements-dev.txt
```

### 1.2 下载预训练模型

GAP-NPPI使用ESM-2模型进行蛋白质序列编码。首次运行时会自动下载，但您也可以提前下载：

```bash
python -c "from transformers import AutoModel; AutoModel.from_pretrained('facebook/esm2_t33_650M_UR50D')"
```

## 2. 数据准备

### 2.1 数据格式

GAP-NPPI支持CSV格式的数据，包含以下字段：

| 字段名     | 描述                     | 示例                                  |
|-----------|--------------------------|---------------------------------------|
| gene1     | 第一个蛋白质的基因名     | GENE_A                                |
| gene2     | 第二个蛋白质的基因名     | GENE_B                                |
| sequence1 | 第一个蛋白质的氨基酸序列 | MAGNVPQYTID...                        |
| sequence2 | 第二个蛋白质的氨基酸序列 | QLNVIRTKS...                          |
| label     | 相互作用标签（1/0）      | 1                                     |

### 2.2 示例数据

我们提供了一个示例数据集，您可以在`data/sample_data.csv`找到：

```bash
head -n 5 data/sample_data.csv
```

### 2.3 数据预处理

使用`utils.data_processing`模块预处理数据：

```python
from utils.data_processing import PPIDataset, ProteinPreprocessor

# 初始化预处理器
preprocessor = ProteinPreprocessor(
    esm_model_name="facebook/esm2_t33_650M_UR50D",
    max_length=1024,
    sliding_window=True,
    window_size=512,
    overlap=128
)

# 创建数据集
ataset = PPIDataset(
    data_path="data/sample_data.csv",
    preprocessor=preprocessor,
    max_length=1024
)

# 保存预处理后的数据
ataset.save("data/processed_sample_data.pkl")
```

## 3. 模型训练

### 3.1 配置文件

GAP-NPPI使用YAML配置文件管理参数。示例配置文件位于`configs/training_config.yaml`：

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
    num_attention_heads: 4
  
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
  train_path: "data/sample_data.csv"
  val_path: "data/sample_val.csv"
  test_path: "data/sample_test.csv"
  max_length: 1024

# 输出配置
output:
  save_dir: "outputs/custom_model"
  save_every: 10
  log_every: 100
```

### 3.2 运行训练

使用`experiments.training`模块运行训练：

```bash
python experiments/training/run_training.py --config configs/training_config.yaml
```

训练过程中，模型检查点和日志将保存在`outputs/`目录下。

### 3.3 监控训练

您可以使用TensorBoard监控训练过程：

```bash
tensorboard --logdir outputs/custom_model/logs
```

## 4. 模型评估

### 4.1 评估指标

GAP-NPPI使用以下指标评估模型性能：
- 准确率（Accuracy）
- 精确率（Precision）
- 召回率（Recall）
- F1分数（F1 Score）
- AUC-ROC

### 4.2 运行评估

使用`experiments.evaluation`模块评估模型：

```bash
python experiments/evaluation/evaluate_model.py \
  --model_path outputs/custom_model/model_checkpoint_epoch_50.pth \
  --data_path data/sample_test.csv \
  --batch_size 64
```

### 4.3 评估结果解读

评估结果将显示在控制台：

```
评估结果:
准确率: 0.8925
精确率: 0.8871
召回率: 0.8982
F1分数: 0.8926
AUC-ROC: 0.9512
```

## 5. 模型推理

### 5.1 单样本推理

使用训练好的模型进行单样本推理：

```python
from experiments.deployment.inference_pipeline import InferencePipeline

# 初始化推理管道
inference_pipeline = InferencePipeline(
    model_path="outputs/custom_model/model_checkpoint_epoch_50.pth",
    config_path="configs/inference_config.yaml"
)

# 蛋白质序列
protein1 = {
    "gene": "GENE_A",
    "sequence": "MAGNVPQYTID..."
}

protein2 = {
    "gene": "GENE_B",
    "sequence": "QLNVIRTKS..."
}

# 进行预测
result = inference_pipeline.predict(protein1, protein2)

print("预测结果:")
print(f"相互作用概率: {result['probability']:.4f}")
print(f"预测标签: {result['label']}")
print(f"思维链解释: {result['cot_explanation']}")
```

### 5.2 批量推理

使用批量推理提高效率：

```python
# 批量输入数据
batch_data = [
    ({
        "gene": "GENE_A",
        "sequence": "MAGNVPQYTID..."
    }, {
        "gene": "GENE_B",
        "sequence": "QLNVIRTKS..."
    }),
    ({
        "gene": "GENE_C",
        "sequence": "PIKLSNVHF..."
    }, {
        "gene": "GENE_D",
        "sequence": "AGKLMPEQDRY..."
    })
]

# 批量预测
results = inference_pipeline.batch_predict(batch_data)

# 处理结果
for i, result in enumerate(results):
    print(f"样本 {i+1} 预测结果:")
    print(f"  相互作用概率: {result['probability']:.4f}")
    print(f"  预测标签: {result['label']}")
    print(f"  思维链解释: {result['cot_explanation']}")
    print()
```

### 5.3 启动推理服务器

使用REST API部署模型：

```bash
python experiments/deployment/inference_server.py --config configs/deployment_config.yaml
```

服务器启动后，可以通过API进行预测：

```python
import requests
import json

# API端点
url = "http://localhost:8000/predict"

# 输入数据
payload = {
    "protein1": {
        "gene": "GENE_A",
        "sequence": "MAGNVPQYTID..."
    },
    "protein2": {
        "gene": "GENE_B",
        "sequence": "QLNVIRTKS..."
    }
}

# 发送请求
response = requests.post(url, json=payload)

# 获取结果
result = response.json()
print(result)
```

## 6. 高级功能

### 6.1 思维链解释可视化

可视化模型生成的思维链解释：

```python
from experiments.visualization.cot_visualizer import COTVisualizer

# 初始化可视化器
cot_visualizer = COTVisualizer()

# 可视化思维链
explanation = "蛋白质A包含一个疏水口袋，而蛋白质B有一个疏水区域..."
cot_visualizer.visualize(explanation, output_path="cot_visualization.png")
```

### 6.2 注意力权重可视化

可视化模型的注意力权重：

```python
from experiments.visualization.attention_visualizer import AttentionVisualizer

# 初始化可视化器
attention_visualizer = AttentionVisualizer()

# 可视化注意力权重
attention_visualizer.visualize(
    attention_weights=attention_weights,  # 从模型获取的注意力权重
    sequence1=protein1_sequence,
    sequence2=protein2_sequence,
    output_path="attention_visualization.png"
)
```

### 6.3 模型分析

分析模型的预测性能和行为：

```python
from analysis.model_analyzer import ModelAnalyzer

# 初始化分析器
analyzer = ModelAnalyzer(
    model_path="outputs/custom_model/model_checkpoint_epoch_50.pth",
    config_path="configs/training_config.yaml"
)

# 分析模型
results = analyzer.analyze("data/sample_test.csv")

# 生成分析报告
analyzer.generate_report(results, output_path="model_analysis_report.html")
```

## 7. 常见问题和解决方案

### 7.1 内存不足

**问题**：训练时出现CUDA内存不足错误。

**解决方案**：
- 减少批量大小（`batch_size`）
- 增加梯度累积步数（`gradient_accumulation_steps`）
- 启用混合精度训练（`mixed_precision: true`）
- 使用更轻量级的ESM模型（如`esm2_t6_8M_UR50D`）
- 启用滑动窗口处理长序列

### 7.2 训练速度慢

**问题**：模型训练速度非常慢。

**解决方案**：
- 使用GPU进行训练
- 启用混合精度训练
- 增加批量大小
- 使用更轻量级的ESM模型
- 启用数据并行或分布式训练

### 7.3 预测结果不准确

**问题**：模型预测结果与预期不符。

**解决方案**：
- 增加训练轮数
- 调整学习率
- 尝试不同的模型架构
- 增加训练数据量
- 检查数据质量和标签准确性

## 8. 下一步

- 尝试使用自己的数据集训练模型
- 调整模型参数以优化性能
- 探索GAP-NPPI的高级功能
- 查看API参考文档了解更多详细信息

## 9. 联系和支持

如果您在使用GAP-NPPI时遇到任何问题，请通过以下方式联系我们：

- 项目GitHub页面：https://github.com/your-username/GAPNPPI
- 电子邮件：your-email@example.com

祝您使用愉快！