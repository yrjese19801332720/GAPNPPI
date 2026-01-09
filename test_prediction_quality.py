
import os
import torch
import yaml
from graph.builder import PPIGraphBuilder
from models.cot_generator import CoTGenerator
from llm.wrapper import LLMWrapper

def test_single_prediction():
    print("开始验证测试...")
    
    # 1. 加载配置
    with open('configs/training.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # 2. 初始化组件
    builder = PPIGraphBuilder(
        data_dir='/mnt/data/GAPNPPI/data/llapa_shs27k/processed'
    )
    
    print("正在构建图并加载验证数据...")
    graph_data, dataset = builder.build_graph_and_load_data(
        split='val',
        data_file='/mnt/data/GAPNPPI/data/llapa_shs27k/processed/random_val.tsv'
    )
    
    # 3. 初始化 LLM 和生成器
    llm = LLMWrapper(model_name=config['llm']['model_name'])
    generator = CoTGenerator(llm=llm, graph_data=graph_data, config=config)
    
    # 4. 取一个样本进行预测
    seq_a, seq_b, label = dataset[0]
    print(f"\n测试样本:")
    print(f"Protein A: {seq_a[:30]}...")
    print(f"Protein B: {seq_b[:30]}...")
    print(f"True Label Index: {label}")
    
    # 5. 执行预测
    print("\n执行 CoT 路径探索和 LLM 推理...")
    result = generator.generate_prediction(seq_a, seq_b)
    
    print("\n--- 验证结果 ---")
    print(f"模型预测路径长度: {len(result.get('path', []))}")
    print(f"模型预测标签: {result.get('prediction')}")
    print(f"推理链 (CoT):")
    print(result.get('cot_reasoning', '无推理内容'))
    
    # 验证是否一致
    pred_label = result.get('prediction_index')
    is_correct = (pred_label == label)
    print(f"\n结论: {'预测正确' if is_correct else '预测错误'}")

if __name__ == "__main__":
    test_single_prediction()
