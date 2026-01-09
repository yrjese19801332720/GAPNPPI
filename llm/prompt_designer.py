import torch
from typing import List, Dict, Optional
import logging

logger = logging.getLogger(__name__)


class PromptDesigner:
    """
    设计LLM提示模板的类
    支持多种提示模板类型，将COT路径转换为自然语言描述
    """
    
    def __init__(self):
        """
        初始化提示设计器
        """
        # 定义提示模板
        self.templates = {
            'exploratory_reasoning': self._get_exploratory_template(),
            'similarity_reasoning': self._get_similarity_template(),
            'function_based': self._get_function_based_template(),
            'confidence_reasoning': self._get_confidence_template()
        }
        
        # 关系类型映射
        self.relation_map = {
            0: "Activation",
            1: "Inhibition",
            2: "Binding",
            3: "Catalysis",
            4: "Expression Regulation",
            5: "Physical Interaction",
            6: "Genetic Interaction",
        }
        
        self.protein_id_to_info = {}
        
        logger.info(f"PromptDesigner初始化完成，支持 {len(self.templates)} 种提示模板")
    
    def load_protein_info(self, csv_path: str):
        """
        从CSV文件加载蛋白质信息
        
        Args:
            csv_path (str): CSV文件路径
        """
        import pandas as pd
        import os
        import re
        if not os.path.exists(csv_path):
            logger.warning(f"蛋白质信息文件不存在: {csv_path}")
            return
            
        try:
            df = pd.read_csv(csv_path)
            for _, row in df.iterrows():
                p_id = str(row['protein_id'])
                p_name = str(row['protein_name'])
                p_func = str(row['function'])
                
                # 过滤掉无效信息
                if p_name == "Unknown" or p_name == "Error":
                    p_name = p_id
                if p_func == "Unknown" or p_func == "Error":
                    p_func = "No functional description available"
                
                # 存储原始 ID
                self.protein_id_to_info[p_id] = {
                    'name': p_name,
                    'function': p_func
                }
                
                # 处理 ENSP ID：如果 ID 包含 . 则取点后的部分，或者取 ENSP 开头的部分
                # 例如 9606.ENSP00000260270 -> ENSP00000260270
                if '.' in p_id:
                    short_id = p_id.split('.')[-1]
                    if short_id not in self.protein_id_to_info:
                        self.protein_id_to_info[short_id] = self.protein_id_to_info[p_id]
                
                # 额外处理：如果 ID 包含 ENSP 但不是以 ENSP 开头
                match = re.search(r'ENSP\d+', p_id)
                if match:
                    ensp_id = match.group()
                    if ensp_id not in self.protein_id_to_info:
                        self.protein_id_to_info[ensp_id] = self.protein_id_to_info[p_id]

            logger.info(f"从 {csv_path} 加载了 {len(self.protein_id_to_info)} 条蛋白质信息映射")
        except Exception as e:
            logger.error(f"加载蛋白质信息失败: {e}")
    
    def _get_knowledge_base(self) -> str:
        """
        Get the definition and criteria for Protein-Protein Interaction (PPI) types.
        """
        return """
Protein Interaction Definitions and Criteria:
1. Activation: One protein induces another into a functional state. Criterion: Significant increase in downstream protein activity (e.g., enzyme activity, phosphorylation).
2. Inhibition: One protein prevents or reduces the function of another. Criterion: Decreased downstream activity or blockage of its interaction with other molecules.
3. Binding: Physical connection formed between two proteins via non-covalent bonds. Criterion: Detection of stable or transient complex formation (e.g., Co-IP).
4. Catalysis: One protein (enzyme) facilitates a chemical change in another (e.g., phosphorylation, ubiquitination). Criterion: Upstream protein catalyzes a covalent modification of the downstream protein.
5. Expression Regulation: One protein regulates the gene expression of another. Criterion: Upstream protein activity leads to changes in downstream mRNA or protein abundance.
6. Physical Interaction: Direct contact between proteins, including scaffold protein assembly. Criterion: Direct spatial contact confirmed by experiments (e.g., Y2H, BRET).
7. Genetic Interaction: Combined mutations of two genes produce a phenotype inconsistent with individual mutations. Criterion: Double-mutant phenotype is stronger or weaker than expected.
"""

    def _get_exploratory_template(self) -> str:
        """
        Get the exploratory reasoning template.
        
        Returns:
            str: Exploratory reasoning template.
        """
        return f"""Analyze the following protein interaction paths and functions to predict the interaction between {{source_protein}} and {{target_protein}}.
{self._get_knowledge_base()}
Protein Information:
- Function of {{source_protein}}: {{source_function}}
- Function of {{target_protein}}: {{target_function}}

Exploration Path:
{{path_description}}

Based on the protein functions, domain knowledge, and exploration paths above, please reason deeply and predict the interaction between {{source_protein}} and {{target_protein}}.
Select from: Activation, Inhibition, Binding, Catalysis, Expression Regulation, Physical Interaction, Genetic Interaction."""

    def _get_similarity_template(self) -> str:
        """
        Get the similarity reasoning template.
        
        Returns:
            str: Similarity reasoning template.
        """
        return f"""
Predict the interaction between {{source_protein}} and {{target_protein}} based on the following information:
{self._get_knowledge_base()}
1. Protein Functional Information:
{{function_info}}

2. Interaction of Similar Proteins:
{{similarity_info}}

3. Exploration Path:
{{path_description}}

Reason deeply combining functions, similarity, and path information. Select the most likely relationship from: Activation, Inhibition, Binding, Catalysis, Expression Regulation, Physical Interaction, Genetic Interaction.
"""
    
    def _get_function_based_template(self) -> str:
        """
        Get the function-based reasoning template.
        
        Returns:
            str: Function-based reasoning template.
        """
        return f"""
{self._get_knowledge_base()}
Known function of {{source_protein}}: {{source_function}}
Known function of {{target_protein}}: {{target_function}}

Exploration Path:
{{path_description}}

Based on the functional descriptions, domain knowledge, and exploration paths above, please predict the interaction between {{source_protein}} and {{target_protein}}.

Possible Relationships: Activation, Inhibition, Binding, Catalysis, Expression Regulation, Physical Interaction, Genetic Interaction.
"""
    
    def _get_confidence_template(self) -> str:
        """
        Get the confidence-based reasoning template.
        
        Returns:
            str: Confidence-based reasoning template.
        """
        return """
Based on the exploration path and confidence information below, predict the interaction between {source_protein} and {target_protein}.

Exploration Path (Confidence):
{path_with_confidence}

The confidence of each step represents the reliability of that step. Comprehensively consider the rationality and confidence of the path to select the most likely relationship.

Possible Relationships: Activation, Inhibition, Binding, Catalysis, Expression Regulation, Physical Interaction, Genetic Interaction.
"""
    
    def path_to_text(self, 
                    path: List[int],
                    protein_info: Dict[int, Dict[str, str]],
                    relations: Optional[List[int]] = None,
                    confidence_scores: Optional[List[float]] = None
                    ) -> str:
        """
        将COT路径转换为自然语言描述
        
        Args:
            path (List[int]): 路径中的节点ID列表
            protein_info (Dict[int, Dict[str, str]]): 蛋白质信息字典
            relations (Optional[List[int]]): 路径中的关系类型列表
            confidence_scores (Optional[List[float]]): 路径中各步的置信度分数
            
        Returns:
            str: 自然语言描述的路径
        """
        if len(path) < 2:
            return "Empty path"
        
        path_desc = []
        for i in range(len(path) - 1):
            source_id = path[i]
            target_id = path[i+1]
            
            # 获取蛋白质名称
            source_info = protein_info.get(source_id, {})
            target_info = protein_info.get(target_id, {})
            
            source_name = source_info.get('name', f"Protein {source_id}")
            target_name = target_info.get('name', f"Protein {target_id}")
            
            # 尝试从全局信息中获取名称
            source_id_str = str(source_name) if source_name != f"Protein {source_id}" else str(source_id)
            target_id_str = str(target_name) if target_name != f"Protein {target_id}" else str(target_id)
            
            if source_id_str in self.protein_id_to_info:
                source_name = self.protein_id_to_info[source_id_str]['name']
            if target_id_str in self.protein_id_to_info:
                target_name = self.protein_id_to_info[target_id_str]['name']
            
            # 获取关系类型
            if relations and i < len(relations):
                relation_idx = relations[i]
                if relation_idx == 7:  # 假设7是相似性关系
                    relation = "Sequence Similarity"
                else:
                    relation = self.relation_map.get(relation_idx, f"Relation {relation_idx}")
            else:
                relation = "Interaction"
            
            # 构建步骤描述
            step_desc = f"{i+1}. Protein {source_name} and Protein {target_name} have an interaction relationship of type {relation}"
            
            # 添加置信度信息
            if confidence_scores and i < len(confidence_scores):
                step_desc += f" (Confidence: {confidence_scores[i]:.2f})"
            
            path_desc.append(step_desc)
        
        return "\n".join(path_desc)
    
    def generate_prompt(self, 
                       template_type: str,
                       source_protein: str,
                       target_protein: str,
                       path: List[int],
                       protein_info: Dict[int, Dict[str, str]],
                       relations: Optional[List[int]] = None,
                       confidence_scores: Optional[List[float]] = None,
                       additional_info: Optional[Dict] = None
                       ) -> str:
        """
        生成提示文本
        
        Args:
            template_type (str): 提示模板类型
            source_protein (str): 源蛋白质名称
            target_protein (str): 目标蛋白质名称
            path (List[int]): 探索路径
            protein_info (Dict[int, Dict[str, str]]): 蛋白质信息字典
            relations (Optional[List[int]]): 关系类型列表
            confidence_scores (Optional[List[float]]): 置信度分数
            additional_info (Optional[Dict]): 附加信息
            
        Returns:
            str: 生成的提示文本
        """
        # 检查模板类型是否存在
        if template_type not in self.templates:
            logger.warning(f"未知的模板类型: {template_type}，使用默认模板")
            template_type = 'exploratory_reasoning'
        
        template = self.templates[template_type]
        
        # 转换路径为文本
        if confidence_scores:
            path_text = self.path_to_text(path, protein_info, relations, confidence_scores)
        else:
            path_text = self.path_to_text(path, protein_info, relations)
        
        # 获取源和目标蛋白质的信息（如果可用）
        source_id = str(source_protein)
        target_id = str(target_protein)
        
        source_name = source_protein
        target_name = target_protein
        source_function = "No functional description available"
        target_function = "No functional description available"
        
        # 尝试从全局信息中获取更详细的信息
        if source_id in self.protein_id_to_info:
            source_name = self.protein_id_to_info[source_id]['name']
            source_function = self.protein_id_to_info[source_id]['function']
        
        if target_id in self.protein_id_to_info:
            target_name = self.protein_id_to_info[target_id]['name']
            target_function = self.protein_id_to_info[target_id]['function']

        # 构建提示变量
        prompt_vars = {
            'source_protein': source_name,
            'target_protein': target_name,
            'source_function': source_function,
            'target_function': target_function,
            'path_description': path_text
        }
        
        # 添加附加信息
        if additional_info:
            prompt_vars.update(additional_info)
        
        # 生成完整提示
        prompt = template.format(**prompt_vars)
        
        return prompt
    
    def generate_batch_prompts(self, 
                              template_type: str,
                              batch_data: List[Dict]
                              ) -> List[str]:
        """
        批量生成提示文本
        
        Args:
            template_type (str): 提示模板类型
            batch_data (List[Dict]): 批量数据，每个元素包含生成提示所需的信息
            
        Returns:
            List[str]: 生成的提示文本列表
        """
        prompts = []
        
        for data in batch_data:
            prompt = self.generate_prompt(
                template_type=template_type,
                source_protein=data['source_protein'],
                target_protein=data['target_protein'],
                path=data['path'],
                protein_info=data['protein_info'],
                relations=data.get('relations'),
                confidence_scores=data.get('confidence_scores'),
                additional_info=data.get('additional_info')
            )
            prompts.append(prompt)
        
        return prompts
    
    def add_protein_function_info(self, 
                                 protein_id: int,
                                 function_info: str,
                                 protein_info_dict: Dict[int, Dict[str, str]]
                                 ) -> Dict[int, Dict[str, str]]:
        """
        向蛋白质信息字典中添加功能信息
        
        Args:
            protein_id (int): 蛋白质ID
            function_info (str): 蛋白质功能信息
            protein_info_dict (Dict[int, Dict[str, str]]): 蛋白质信息字典
            
        Returns:
            Dict[int, Dict[str, str]]: 更新后的蛋白质信息字典
        """
        if protein_id not in protein_info_dict:
            protein_info_dict[protein_id] = {}
        
        protein_info_dict[protein_id]['function'] = function_info
        
        return protein_info_dict
    
    def relation_to_text(self, relation_idx: int) -> str:
        """
        将关系索引转换为文本描述
        
        Args:
            relation_idx (int): 关系索引
            
        Returns:
            str: 关系文本描述
        """
        return self.relation_map.get(relation_idx, f"未知关系类型 {relation_idx}")
    
    def text_to_relation(self, relation_text: str) -> Optional[int]:
        """
        将关系文本转换为索引
        
        Args:
            relation_text (str): 关系文本描述
            
        Returns:
            Optional[int]: 关系索引，如果未找到则返回None
        """
        # 反向映射
        reverse_map = {v: k for k, v in self.relation_map.items()}
        return reverse_map.get(relation_text)
