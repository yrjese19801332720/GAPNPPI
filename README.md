# GAP-NPPI: 基于图增强路径的神经蛋白质相互作用预测框架

## 1. 项目简介 (Project Overview)
GAP-NPPI (Graph Augmented Path-based Neural PPI) 是一个创新的蛋白质-蛋白质相互作用（PPI）预测框架。它融合了图神经网络 (GNN)、强化学习 (RL) 和大语言模型 (LLM) 技术，不仅能够预测蛋白质之间是否存在相互作用，还能通过探索图上的路径提供可解释的推理过程。

## 2. 核心特性 (Key Features)
- **图结构建模**: 利用 GNN (如 GAT) 捕捉蛋白质的结构特征和序列特征（ESM Embeddings），构建全局 PPI 网络。
- **强化学习路径探索**: 引入近端策略优化 (PPO) 算法，智能地在 PPI 网络中搜索连接源蛋白和目标蛋白的关键相互作用路径。
- **LLM 推理与预测**: 使用大语言模型 (LLM) 对检索到的路径进行思维链 (Chain-of-Thought) 分析，预测相互作用的具体类型（如激活、抑制、结合等）。
- **高效微调**: 支持 LoRA (Low-Rank Adaptation) 和 8-bit 量化技术，实现大模型的高效训练和推理。
- **多维度评估**: 提供加权 Precision, Recall, F1-score 以及 ROC-AUC 等多种评估指标。

## 3. 项目结构 (Project Structure)
*   `configs/`: 配置文件目录，包含模型 (`model.yaml`)、训练 (`training.yaml`) 和数据 (`data.yaml`) 的配置。
*   `data/`: 数据处理模块，负责 SHS27k 数据集的加载、预处理和划分 (`dataset.py`)。
*   `graph/`: 图构建模块，负责将蛋白质数据转化为图结构 (`builder.py`)。
*   `models/`: 模型核心组件，包含 PPO 策略网络 (`cot_generator.py`) 和节点表示网络。
*   `llm/`: LLM 集成模块，包含提示词设计 (`prompt_designer.py`) 和模型包装器 (`wrapper.py`)。
*   `training/`: 训练流程控制，包含训练器 (`trainer.py`) 和 RL 框架 (`rl_framework.py`)。
*   `evaluation/`: 评估指标计算 (`evaluator.py`, `metrics.py`)。

## 4. 数据集 (Dataset)
本项目默认适配 **SHS27k** 数据集。
*   **预处理**: 自动下载并处理数据，执行 1:1 的正负样本采样。
*   **划分**: 按照 70:15:15 的比例划分为训练集、验证集和测试集。

## 5. 快速开始 (Quick Start)

### 环境要求
*   Python 3.8+
*   PyTorch
*   PyTorch Geometric
*   Transformers (Hugging Face)
*   BitsAndBytes (用于量化)

### 运行训练
1.  **配置**: 修改 `configs/training.yaml` 以适应你的硬件环境（如设置 `device: "cuda"`）。
2.  **启动**:
    ```bash
    python run_training.py
    ```
    *注：可以在配置文件中开启 `quick_mode: true` 进行快速功能验证。*

## 6. 原理解析 (Principles)
GAP-NPPI 的工作流程主要分为三个阶段：
1.  **图构建与编码**: 将蛋白质作为节点，已知相互作用作为边构建全局图。使用 GNN 聚合邻居信息更新节点表示。
2.  **路径搜索 (RL)**: 强化学习 Agent (PPO) 从源蛋白出发，在图中游走以寻找通往目标蛋白的路径。路径的质量通过奖励函数（Reward）进行评估。
3.  **大模型推理 (LLM)**: 将搜索到的路径转化为自然语言描述，输入到 LLM 中。LLM 利用预设的提示词模板（位于 `llm/prompt_designer.py`）进行推理，输出最终的预测结果。

    *提示词示例*:
    > "分析以下蛋白质相互作用路径，预测 {target_protein} 与 {source_protein} 之间的相互作用关系..."

## 7. 许可证 (License)
MIT License
