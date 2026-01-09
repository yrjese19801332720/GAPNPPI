import sys
import os
sys.path.append('/mnt/data/GAPNPPI')

import torch
from graph.builder import PPIGraphBuilder
import logging

logging.basicConfig(level=logging.INFO)

def verify_isolation():
    builder = PPIGraphBuilder(data_dir='/mnt/data/GAPNPPI/data/llapa_shs27k/processed')
    
    # 测试验证集构建
    print("\n--- Testing Val Split Isolation ---")
    graph_data, dataset = builder.build_graph_and_load_data(
        split='val', 
        data_file='/mnt/data/GAPNPPI/data/llapa_shs27k/processed/random_val.tsv'
    )
    
    # 获取验证集中的所有边
    val_edges = []
    for seq_a, seq_b, label in dataset.get_ppi_pairs():
        id_a = builder.sequence_to_id.get(seq_a, seq_a)
        id_b = builder.sequence_to_id.get(seq_b, seq_b)
        val_edges.append(tuple(sorted([id_a, id_b])))
    
    print(f"Number of val target edges: {len(val_edges)}")
    
    # 检查图中是否包含这些边
    edge_index = graph_data.edge_index
    graph_edges = set()
    for i in range(edge_index.size(1)):
        u, v = edge_index[0, i].item(), edge_index[1, i].item()
        graph_edges.add(tuple(sorted([u, v])))
    
    leaked_count = 0
    for edge in val_edges:
        if edge in graph_edges:
            leaked_count += 1
            
    print(f"Number of leaked edges in graph: {leaked_count}")
    if leaked_count == 0:
        print("SUCCESS: No leakage detected in val split!")
    else:
        print(f"FAILURE: {leaked_count} edges leaked!")

if __name__ == "__main__":
    verify_isolation()
