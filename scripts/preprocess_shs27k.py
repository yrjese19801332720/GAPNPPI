#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SHS27k数据集预处理脚本
用于手动下载数据集后的预处理步骤
"""

import os
import sys
import logging
import pandas as pd
from pathlib import Path

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SHS27kPreprocessor:
    """SHS27k数据集预处理类"""
    
    def __init__(self, project_root):
        """
        初始化预处理类
        
        Args:
            project_root: 项目根目录
        """
        self.project_root = Path(project_root)
        self.data_dir = self.project_root / "data"
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        
        # 创建必要的目录
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        
    def verify_raw_data(self):
        """验证原始数据是否存在"""
        raw_file = self.raw_dir / "shs27k" / "SHS27k.csv"
        
        if not raw_file.exists():
            logger.error(f"原始数据文件不存在: {raw_file}")
            logger.error("请先下载SHS27k数据集并放置到正确位置")
            logger.error("参考文档: docs/manual_download_guide.md")
            return False
        
        logger.info(f"找到原始数据文件: {raw_file}")
        return True
    
    def preprocess(self):
        """执行预处理"""
        logger.info("=== 开始预处理SHS27k数据集 ===")
        
        # 验证原始数据
        if not self.verify_raw_data():
            return False
        
        # 读取原始数据
        raw_file = self.raw_dir / "shs27k" / "SHS27k.csv"
        
        try:
            logger.info("读取原始数据集...")
            df = pd.read_csv(raw_file, header=None, names=["protein1", "protein2", "interaction"])
            
            logger.info(f"原始数据形状: {df.shape}")
            logger.info(f"原始数据列: {list(df.columns)}")
            
            # 数据格式转换
            logger.info("正在转换数据格式...")
            
            # 检查是否包含序列信息
            if not all(col in df.columns for col in ["sequence1", "sequence2"]):
                logger.info("原始数据不包含序列信息，将使用UniProt获取...")
                
                # 尝试导入UniProtFetcher
                try:
                    sys.path.insert(0, str(self.project_root))
                    from data.uniprot_fetcher import UniProtFetcher
                    
                    fetcher = UniProtFetcher(cache_dir=str(self.data_dir / "cache"))
                    
                    # 获取所有唯一的蛋白质ID
                    unique_proteins = set(df["protein1"]).union(set(df["protein2"]))
                    logger.info(f"需要获取{len(unique_proteins)}个蛋白质的序列")
                    
                    # 批量获取序列
                    sequences = fetcher.fetch_batch(list(unique_proteins))
                    
                    # 创建蛋白质ID到序列的映射
                    seq_map = {prot_id: seq for prot_id, seq in sequences.items() if seq}
                    
                    # 添加序列信息到DataFrame
                    df["sequence1"] = df["protein1"].map(seq_map)
                    df["sequence2"] = df["protein2"].map(seq_map)
                    
                    # 统计成功获取序列的数量
                    success_seq1 = df["sequence1"].notna().sum()
                    success_seq2 = df["sequence2"].notna().sum()
                    
                    logger.info(f"成功获取蛋白质1序列: {success_seq1}/{len(df)}")
                    logger.info(f"成功获取蛋白质2序列: {success_seq2}/{len(df)}")
                    
                    # 对于无法获取序列的，使用空字符串填充
                    df["sequence1"] = df["sequence1"].fillna("")
                    df["sequence2"] = df["sequence2"].fillna("")
                    
                except ImportError as e:
                    logger.warning(f"无法导入UniProtFetcher: {e}")
                    logger.warning("将使用模拟序列进行预处理")
                    # 使用模拟序列
                    df["sequence1"] = df["protein1"].apply(lambda x: "M" * 100)
                    df["sequence2"] = df["protein2"].apply(lambda x: "A" * 100)
            
            # 转换为项目标准格式
            processed_df = pd.DataFrame({
                "protein_A_id": df["protein1"],
                "protein_B_id": df["protein2"],
                "sequence_A": df["sequence1"],
                "sequence_B": df["sequence2"],
                "relationship_label": df["interaction"].astype(int)
            })
            
            # 保存处理后的数据
            output_file = self.processed_dir / "shs27k_processed.tsv"
            processed_df.to_csv(output_file, sep="\t", index=False)
            
            logger.info(f"✅ 预处理完成")
            logger.info(f"处理后数据保存到: {output_file}")
            logger.info(f"处理后数据形状: {processed_df.shape}")
            
            # 打印数据集统计信息
            self.print_stats(processed_df)
            
            return True
            
        except Exception as e:
            logger.error(f"预处理失败: {e}")
            logger.exception("详细错误信息:")
            return False
    
    def print_stats(self, df):
        """打印数据集统计信息"""
        logger.info("\n=== 数据集统计信息 ===")
        logger.info(f"总样本数: {len(df)}")
        
        # 交互类型分布
        interaction_counts = df["relationship_label"].value_counts()
        logger.info("\n交互类型分布:")
        for value, count in interaction_counts.items():
            logger.info(f"  {value}: {count}  ({count/len(df)*100:.2f}%)")
        
        # 蛋白质数量统计
        total_proteins = len(set(df["protein_A_id"]).union(set(df["protein_B_id"])))
        logger.info(f"\n总蛋白质数量: {total_proteins}")
        
        # 序列长度统计
        df["seq_len_A"] = df["sequence_A"].apply(len)
        df["seq_len_B"] = df["sequence_B"].apply(len)
        
        logger.info("\n序列长度统计:")
        logger.info(f"  蛋白质A序列平均长度: {df['seq_len_A'].mean():.2f}")
        logger.info(f"  蛋白质B序列平均长度: {df['seq_len_B'].mean():.2f}")
        logger.info(f"  蛋白质A序列最短长度: {df['seq_len_A'].min()}")
        logger.info(f"  蛋白质B序列最短长度: {df['seq_len_B'].min()}")
        logger.info(f"  蛋白质A序列最长长度: {df['seq_len_A'].max()}")
        logger.info(f"  蛋白质B序列最长长度: {df['seq_len_B'].max()}")

def main():
    """主函数"""
    project_root = Path(__file__).parent.parent
    preprocessor = SHS27kPreprocessor(project_root)
    
    success = preprocessor.preprocess()
    
    if success:
        logger.info("\n=== SHS27k数据集预处理完成！ ===")
        logger.info("下一步: 运行数据划分脚本")
        logger.info("命令: python -m data.splitter --dataset_name shs27k")
    else:
        logger.error("\n=== SHS27k数据集预处理失败！ ===")
        sys.exit(1)

if __name__ == "__main__":
    main()