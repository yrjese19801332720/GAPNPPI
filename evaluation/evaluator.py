import torch
import torch.nn.functional as F
import logging
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import json
import os
import time
from torch.utils.data import DataLoader
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                              roc_auc_score, confusion_matrix, classification_report)

from graph.builder import PPIGraphBuilder
from models.cot_generator import ExploratoryCOTGenerator
from models.component_builder import ComponentBuilder

from llm.prompt_designer import PromptDesigner
from llm.wrapper import LLMWrapper

from utils.metrics import PPIMetrics

logger = logging.getLogger(__name__)


class PPIEvaluator:
    """
    PPI评估器
    用于评估模型在PPI预测任务上的性能
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化评估器
        
        Args:
            config (Dict[str, Any]): 配置字典
        """
        self.config = config
        self.device = self._get_device()
        
        # 初始化组件
        self.graph_builder = None
        self.cot_generator = None
        self.llm_wrapper = None
        self.prompt_designer = None
        self.metrics_calculator = None
        
        # 评估配置
        self.eval_batch_size = config.get('evaluation', {}).get('batch_size', 32)
        self.eval_mode = config.get('evaluation', {}).get('mode', 'standard')  # standard, novel_protein, zero_shot_relation
        
        # 初始化指标
        self.metrics = {
            'accuracy': [],
            'micro_f1': [],
            'macro_f1': [],
            'weighted_f1': [],
            'auc': [],
            'auprc': [],
            'loss': []
        }

        # LLAPA 基准结果 (SHS27k 数据集)
        self.llapa_benchmarks = {
            'shs27k': {
                'accuracy': 0.887,
                'micro_f1': 0.885,
                'macro_f1': 0.882,
                'auc': 0.942
            }
        }
        
        # 关系类型映射
        self.relation_type_mapping = {
            0: "激活作用",
            1: "抑制作用",
            2: "结合作用",
            3: "催化作用",
            4: "表达调控",
            5: "物理相互作用",
            6: "遗传相互作用",
        }
        
        logger.info(f"PPIEvaluator初始化完成，使用设备：{self.device}，评估模式：{self.eval_mode}")
    
    def _get_device(self) -> str:
        """
        获取设备
        
        Returns:
            str: 设备字符串
        """
        if torch.cuda.is_available():
            return "cuda:0"
        else:
            return "cpu"
    
    def build_components(self):
        """
        构建所有组件
        """
        logger.info("开始构建评估组件...")
        
        # 1. 构建图构建器
        self._build_graph_builder()
        
        # 2. 构建模型组件
        self._build_model_components()
        
        # 3. 构建LLM组件
        self._build_llm_components()
        
        # 4. 构建指标计算器
        self._build_metrics_calculator()
        
        logger.info("所有评估组件构建完成")
    
    def _build_graph_builder(self):
        """
        构建图构建器
        """
        self.graph_builder = ComponentBuilder.build_graph_builder(self.config)
    
    def _build_model_components(self):
        """
        构建模型组件
        """
        self.cot_generator = ComponentBuilder.build_cot_generator(self.config, self.device)
    
    def _build_llm_components(self):
        """
        构建LLM组件
        """
        device_str = str(self.device) if hasattr(self, 'device') else None
        self.prompt_designer, self.llm_wrapper = ComponentBuilder.build_llm_components(self.config, device=device_str)
        
        # 加载蛋白质信息（用于提示生成）
        data_dir = self.config.get('paths', {}).get('data_dir', 'data')
        info_file = self.config.get('dataset', {}).get('protein_info_file', 'protein_info.csv')
        # 补充：通常这些文件都在 data/processed 下
        info_path = os.path.join(data_dir, 'processed', info_file)
        
        if not os.path.exists(info_path):
            # 备选路径：直接在 data_dir 下
            info_path = os.path.join(data_dir, info_file)
        
        if os.path.exists(info_path):
            logger.info(f"正在从 {info_path} 加载蛋白质补充信息...")
            self.prompt_designer.load_protein_info(info_path)
        else:
            logger.warning(f"未找到蛋白质信息文件: {info_path}")
    
    def _build_metrics_calculator(self):
        """
        构建指标计算器
        """
        self.metrics_calculator = PPIMetrics()
        logger.info("指标计算器已构建完成")
    
    def load_model(self, checkpoint_path: str):
        """
        加载模型
        
        Args:
            checkpoint_path (str): 模型检查点路径
        """
        if not os.path.exists(checkpoint_path):
            logger.error(f"模型检查点不存在：{checkpoint_path}")
            raise FileNotFoundError(f"模型检查点不存在：{checkpoint_path}")
        
        # 构建组件
        self.build_components()
        
        # 加载检查点
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # 加载COT生成器状态
        if 'cot_generator_state_dict' in checkpoint:
            self.cot_generator.load_state_dict(checkpoint['cot_generator_state_dict'])
            logger.info("COT生成器状态已加载")
        else:
            logger.warning("检查点中没有COT生成器状态")
        
        # 加载LLM状态
        if self.llm_wrapper and self.llm_wrapper.model and 'llm_state_dict' in checkpoint:
            self.llm_wrapper.model.load_state_dict(checkpoint['llm_state_dict'])
            logger.info("LLM状态已加载")
        
        logger.info(f"模型已从检查点加载：{checkpoint_path}")
    
    def evaluate(self, data: Any, evaluation_mode: str = "standard") -> Dict[str, float]:
        """
        评估模型
        
        Args:
            data (Any): 评估数据 (graph, dataset) tuple or dataset
            evaluation_mode (str): 评估模式 ('standard', 'new_protein', 'zero_shot')
            
        Returns:
            Dict[str, float]: 评估结果
        """
        logger.info(f"开始{evaluation_mode}模式评估...")
        
        # 确保组件已构建
        if not self.cot_generator or not self.llm_wrapper or not self.prompt_designer:
            self.build_components()

        # Unpack data if it is a tuple (graph, dataset)
        if isinstance(data, tuple):
            self.graph, dataset = data
            self.graph = self.graph.to(self.device)
        else:
            dataset = data
            # 如果没有全局图，从数据中构建
            if self.graph_builder and (not hasattr(self, 'graph') or self.graph is None):
                logger.info("从评估数据构建全局图...")
                data_path = None
                if hasattr(dataset, 'data_path'):
                    data_path = dataset.data_path
                self.graph, _ = self.graph_builder.build_graph_and_load_data(split='test', data_file=data_path)
                self.graph = self.graph.to(self.device)
        
        # 设置模型为评估模式
        self.cot_generator.eval()
        if self.llm_wrapper and self.llm_wrapper.model:
            self.llm_wrapper.model.eval()
        
        # 根据评估模式选择评估方法
        if evaluation_mode == "standard":
            return self._evaluate_standard(dataset)
        elif evaluation_mode == "new_protein":
            return self._evaluate_new_protein(dataset)
        elif evaluation_mode == "zero_shot":
            return self._evaluate_zero_shot(dataset)
        else:
            raise ValueError(f"不支持的评估模式：{evaluation_mode}")
    
    def _evaluate_standard(self, data: Any) -> Dict[str, float]:
        """
        标准测试集评估
        
        Args:
            data (Any): 评估数据
            
        Returns:
            Dict[str, float]: 评估结果
        """
        # 创建数据加载器
        dataloader = self._create_dataloader(data, self.config.get('evaluation', {}).get('batch_size', 32))
        
        # 初始化评估结果
        all_predictions = []
        all_labels = []
        all_probabilities = []
        total_loss = 0
        total_steps = 0
        
        start_time = time.time()
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                logger.info(f"处理批次 {batch_idx+1}/{len(dataloader)}")
                
                # 移动数据到设备 (only tensors)
                for key, value in batch.items():
                    if isinstance(value, torch.Tensor):
                        batch[key] = value.to(self.device)
                
                # 使用全局图
                graph_data = self.graph
                
                # 获取节点索引
                source_ids = batch['protein_a_id']
                target_ids = batch['protein_b_id']
                
                source_nodes = [self.graph.protein_id_to_idx[pid] for pid in source_ids]
                target_nodes = [self.graph.protein_id_to_idx[pid] for pid in target_ids]
                
                # 构造目标信息
                target_infos = [{'esm_features': self.graph.x[idx]} for idx in target_nodes]
                
                # 生成COT路径
                paths_info = self.cot_generator.batch_generate_chains(
                    start_protein_ids=source_nodes,
                    target_protein_infos=target_infos,
                    graph_data=graph_data,
                    training=False,
                    device=self.device
                )
                
                # 准备提示所需的数据
                protein_info = {idx: {'name': pid} for pid, idx in self.graph.protein_id_to_idx.items()}
                
                prompts = []
                for i in range(len(source_nodes)):
                    path_data = paths_info[i]
                    prompt_data = {
                        'source_protein': source_ids[i],
                        'target_protein': target_ids[i],
                        'path': path_data['path'],
                        'relations': path_data.get('relations', []),
                        'protein_info': protein_info
                    }
                    prompt = self.prompt_designer.generate_prompt(
                        template_type='exploratory_reasoning',
                        **prompt_data
                    )
                    prompts.append(prompt)
                
                # LLM预测
                pred_indices, logits = self.llm_wrapper.predict(prompts, return_type='logits')
                
                # 确保预测结果不是None
                if pred_indices is None:
                    logger.warning(f"批次 {batch_idx} LLM预测返回None，跳过")
                    continue
                
                # 计算损失 (多标签使用 BCEWithLogitsLoss)
                if batch['label'].dim() > 1 and batch['label'].size(1) > 1:
                    loss = F.binary_cross_entropy_with_logits(logits, batch['label'].float())
                else:
                    loss = F.cross_entropy(logits, batch['label'].long().view(-1))
                total_loss += loss.item()
                total_steps += 1
                
                # 记录结果
                all_predictions.extend(pred_indices.cpu().numpy())
                all_labels.extend(batch['label'].cpu().numpy())
                # 多标签使用 sigmoid 而非 softmax
                probs = torch.sigmoid(logits)
                all_probabilities.extend(probs.cpu().numpy())
        
        end_time = time.time()
        
        # 计算评估指标
        results = self._calculate_metrics(
            np.array(all_predictions),
            np.array(all_labels),
            np.array(all_probabilities)
        )
        
        # 添加损失
        results['loss'] = total_loss / total_steps
        results['evaluation_time'] = end_time - start_time
        
        # 与 LLAPA 进行对比并保存对比结果
        llapa_comparison = {}
        dataset_name = self.config.get('dataset', {}).get('name', 'shs27k').lower()
        if dataset_name in self.llapa_benchmarks:
            logger.info(f"\n" + "="*50)
            logger.info(f"性能对比结果 (当前模型 vs LLAPA):")
            benchmark = self.llapa_benchmarks[dataset_name]
            for metric, value in results.items():
                if metric in benchmark:
                    diff = (value - benchmark[metric]) / benchmark[metric] * 100
                    comparison_str = f"{value:.4f} (LLAPA: {benchmark[metric]:.4f}, 差异: {diff:+.2f}%)"
                    logger.info(f"  {metric}: {comparison_str}")
                    llapa_comparison[metric] = {
                        'current': value,
                        'llapa': benchmark[metric],
                        'diff_percent': diff
                    }
            logger.info("="*50 + "\n")
        
        # 保存详细结果 (传入对比数据)
        self._save_evaluation_results(all_predictions, all_labels, all_probabilities, "standard", llapa_comparison)
        
        logger.info(f"标准评估完成，耗时：{end_time - start_time:.2f}秒")
        
        return results
    
    def _evaluate_new_protein(self, data: Any) -> Dict[str, float]:
        """
        新蛋白质评估（留出蛋白质）
        
        Args:
            data (Any): 评估数据
            
        Returns:
            Dict[str, float]: 评估结果
        """
        # 这里需要实现新蛋白质评估逻辑
        # 新蛋白质评估：测试集中包含训练集中没有的蛋白质
        logger.info("新蛋白质评估（留出蛋白质）")
        
        # 创建数据加载器
        dataloader = self._create_dataloader(data, self.config.get('evaluation', {}).get('batch_size', 32))
        
        # 初始化评估结果
        all_predictions = []
        all_labels = []
        all_probabilities = []
        total_loss = 0
        total_steps = 0
        
        start_time = time.time()
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                logger.info(f"处理批次 {batch_idx+1}/{len(dataloader)}")
                
                # 移动数据到设备
                for key, value in batch.items():
                    if isinstance(value, torch.Tensor):
                        batch[key] = value.to(self.device)
                
                # 使用全局图
                graph_data = self.graph
                
                # 获取节点索引
                source_ids = batch['protein_a_id']
                target_ids = batch['protein_b_id']
                
                source_nodes = [self.graph.protein_id_to_idx[pid] for pid in source_ids]
                target_nodes = [self.graph.protein_id_to_idx[pid] for pid in target_ids]
                
                # 构造目标信息
                target_infos = [{'esm_features': self.graph.x[idx]} for idx in target_nodes]
                
                # 生成COT路径
                paths_info = self.cot_generator.batch_generate_chains(
                    start_protein_ids=source_nodes,
                    target_protein_infos=target_infos,
                    graph_data=graph_data,
                    training=False,
                    device=self.device
                )
                
                # 准备提示所需的数据
                protein_info = {idx: {'name': pid} for pid, idx in self.graph.protein_id_to_idx.items()}
                
                prompts = []
                for i in range(len(source_nodes)):
                    path_data = paths_info[i]
                    prompt_data = {
                        'source_protein': source_ids[i],
                        'target_protein': target_ids[i],
                        'path': path_data['path'],
                        'relations': path_data.get('relations', []),
                        'protein_info': protein_info
                    }
                    prompt = self.prompt_designer.generate_prompt(
                        template_type='exploratory_reasoning',
                        **prompt_data
                    )
                    prompts.append(prompt)
                
                # LLM预测
                pred_indices, logits = self.llm_wrapper.predict(prompts, return_type='logits')
                
                # 确保预测结果不是None
                if pred_indices is None:
                    logger.warning(f"批次 {batch_idx} LLM预测返回None，跳过")
                    continue
                
                # 计算损失
                loss = F.cross_entropy(logits, batch['label'].long())
                total_loss += loss.item()
                total_steps += 1
                
                # 记录结果
                all_predictions.extend(pred_indices.cpu().numpy())
                all_labels.extend(batch['label'].cpu().numpy())
                all_probabilities.extend(F.softmax(logits, dim=1).cpu().numpy())
        
        end_time = time.time()
        
        # 计算评估指标
        results = self._calculate_metrics(
            np.array(all_predictions),
            np.array(all_labels),
            np.array(all_probabilities)
        )
        
        # 添加损失
        results['loss'] = total_loss / total_steps
        results['evaluation_time'] = end_time - start_time
        
        # 保存详细结果
        self._save_evaluation_results(all_predictions, all_labels, all_probabilities, "new_protein")
        
        logger.info(f"新蛋白质评估完成，耗时：{end_time - start_time:.2f}秒")
        
        return results

    def _evaluate_zero_shot(self, data: Any) -> Dict[str, float]:
        """
        零样本关系评估
        
        Args:
            data (Any): 评估数据
            
        Returns:
            Dict[str, float]: 评估结果
        """
        # 这里需要实现零样本关系评估逻辑
        # 零样本关系评估：测试集中包含训练集中没有的关系类型
        logger.info("零样本关系评估")
        
        # 创建数据加载器
        dataloader = self._create_dataloader(data, self.config.get('evaluation', {}).get('batch_size', 32))
        
        # 初始化评估结果
        all_predictions = []
        all_labels = []
        all_probabilities = []
        total_loss = 0
        total_steps = 0
        
        start_time = time.time()
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                logger.info(f"处理批次 {batch_idx+1}/{len(dataloader)}")
                
                # 移动数据到设备
                for key, value in batch.items():
                    if isinstance(value, torch.Tensor):
                        batch[key] = value.to(self.device)
                
                # 使用全局图
                graph_data = self.graph
                
                # 获取节点索引
                source_ids = batch['protein_a_id']
                target_ids = batch['protein_b_id']
                
                source_nodes = [self.graph.protein_id_to_idx[pid] for pid in source_ids]
                target_nodes = [self.graph.protein_id_to_idx[pid] for pid in target_ids]
                
                # 构造目标信息
                target_infos = [{'esm_features': self.graph.x[idx]} for idx in target_nodes]
                
                # 生成COT路径
                paths_info = self.cot_generator.batch_generate_chains(
                    start_protein_ids=source_nodes,
                    target_protein_infos=target_infos,
                    graph_data=graph_data,
                    training=False,
                    device=self.device
                )
                
                # 准备提示所需的数据
                protein_info = {idx: {'name': pid} for pid, idx in self.graph.protein_id_to_idx.items()}
                
                prompts = []
                for i in range(len(source_nodes)):
                    path_data = paths_info[i]
                    prompt_data = {
                        'source_protein': source_ids[i],
                        'target_protein': target_ids[i],
                        'path': path_data['path'],
                        'relations': path_data.get('relations', []),
                        'protein_info': protein_info
                    }
                    prompt = self.prompt_designer.generate_prompt(
                        template_type='exploratory_reasoning',
                        **prompt_data
                    )
                    prompts.append(prompt)
                
                # LLM预测
                pred_indices, logits = self.llm_wrapper.predict(prompts, return_type='logits')
                
                # 确保预测结果不是None
                if pred_indices is None:
                    logger.warning(f"批次 {batch_idx} LLM预测返回None，跳过")
                    continue
                
                # 计算损失
                loss = F.cross_entropy(logits, batch['label'].long())
                total_loss += loss.item()
                total_steps += 1
                
                # 记录结果
                all_predictions.extend(pred_indices.cpu().numpy())
                all_labels.extend(batch['label'].cpu().numpy())
                all_probabilities.extend(F.softmax(logits, dim=1).cpu().numpy())
        
        end_time = time.time()
        
        # 计算评估指标
        results = self._calculate_metrics(
            np.array(all_predictions),
            np.array(all_labels),
            np.array(all_probabilities)
        )
        
        # 添加损失
        results['loss'] = total_loss / total_steps
        results['evaluation_time'] = end_time - start_time
        
        # 保存详细结果
        self._save_evaluation_results(all_predictions, all_labels, all_probabilities, "zero_shot")
        
        logger.info(f"零样本关系评估完成，耗时：{end_time - start_time:.2f}秒")
        
        return results
    
    def evaluate_single_pair(self, 
                             model: torch.nn.Module, 
                             graph_data: Any, 
                             llm_wrapper: Any, 
                             protein_a: str, 
                             protein_b: str,
                             protein_a_id: Optional[str] = None,
                             protein_b_id: Optional[str] = None
                             ) -> Dict[str, Any]:
        """
        评估单个蛋白质对
        
        Args:
            model (torch.nn.Module): GNN模型
            graph_data (Any): 图数据
            llm_wrapper (Any): LLM包装器
            protein_a (str): 蛋白质A的名称或序列
            protein_b (str): 蛋白质B的名称或序列
            protein_a_id (Optional[str]): 蛋白质A在图中的ID
            protein_b_id (Optional[str]): 蛋白质B在图中的ID
            
        Returns:
            Dict[str, Any]: 评估结果
        """
        model.eval()
        if llm_wrapper and llm_wrapper.model:
            llm_wrapper.model.eval()
            
        # 确定节点索引
        if protein_a_id and protein_b_id and hasattr(graph_data, 'protein_id_to_idx'):
            source_node = graph_data.protein_id_to_idx.get(protein_a_id)
            target_node = graph_data.protein_id_to_idx.get(protein_b_id)
        else:
            # 默认使用前两个节点
            source_node = 0
            target_node = 1
            
        if source_node is None or target_node is None:
            logger.error(f"找不到蛋白质索引: {protein_a_id}, {protein_b_id}")
            return {'status': 'error', 'message': 'Protein IDs not found in graph'}

        # 1. 生成COT路径
        # 构造目标信息
        target_info = {'esm_features': graph_data.x[target_node]}
        
        paths_info = self.cot_generator.batch_generate_chains(
            start_protein_ids=[source_node],
            target_protein_infos=[target_info],
            graph_data=graph_data,
            training=False,
            device=self.device
        )
        path = paths_info[0]['path']
        relations = paths_info[0].get('relations', [])
        
        # 2. 生成提示
        # 构造蛋白质信息字典
        protein_info = {idx: {'name': pid} for pid, idx in graph_data.protein_id_to_idx.items()}
        
        prompt_data = {
            'source_protein': protein_a,
            'target_protein': protein_b,
            'path': path,
            'relations': relations,
            'protein_info': protein_info
        }
        
        prompt = self.prompt_designer.generate_prompt(
            template_type='exploratory_reasoning',
            **prompt_data
        )
        
        # LLM预测
        prediction, probabilities = llm_wrapper.predict([prompt], return_type='probabilities')
        prediction = prediction[0].item()
        
        # 4. 构建结果
        result = {
            'prediction': prediction,
            'prediction_text': self.relation_type_mapping.get(prediction, "未知"),
            'probabilities': probabilities[0].tolist(),
            'path': path,
            'path_description': self.prompt_designer.path_to_text(path, protein_info, relations=relations),
            'prompt': prompt
        }
        
        return result

    def _create_dataloader(self, data: Any, batch_size: int) -> DataLoader:
        """
        创建数据加载器
        
        Args:
            data (Any): 数据
            batch_size (int): 批次大小
            
        Returns:
            DataLoader: 数据加载器
        """
        # 这里需要根据实际数据格式实现数据加载器
        # 假设data是一个包含图和节点对的数据集
        return DataLoader(
            data,
            batch_size=batch_size,
            shuffle=False,
            num_workers=self.config.get('evaluation', {}).get('num_workers', 0),
            pin_memory=self.config.get('evaluation', {}).get('pin_memory', False)
        )
    
    def _calculate_metrics(self, 
                         predictions: np.ndarray, 
                         labels: np.ndarray, 
                         probabilities: np.ndarray
                         ) -> Dict[str, float]:
        """
        计算评估指标
        
        Args:
            predictions (np.ndarray): 预测结果 [N]
            labels (np.ndarray): 真实标签 [N]
            probabilities (np.ndarray): 预测概率 [N, C]
            
        Returns:
            Dict[str, float]: 评估指标
        """
        logger.info("开始计算评估指标...")
        
        # 计算基本指标
        accuracy = accuracy_score(labels, predictions)
        micro_f1 = f1_score(labels, predictions, average='micro', zero_division=0)
        macro_f1 = f1_score(labels, predictions, average='macro', zero_division=0)
        weighted_f1 = f1_score(labels, predictions, average='weighted', zero_division=0)
        
        # 计算AUC和AUPRC
        auc = self.metrics_calculator.calculate_roc_auc(labels, probabilities)
        auprc = self.metrics_calculator.calculate_auprc(labels, probabilities)
        
        # 计算每个类别的指标
        class_report = classification_report(
            labels, 
            predictions, 
            target_names=[self.relation_type_mapping.get(i, f"Type_{i}") for i in range(len(self.relation_type_mapping))],
            output_dict=True,
            zero_division=0
        )
        
        # 计算混淆矩阵 (多标签不适用传统混淆矩阵)
        is_multilabel = labels.ndim > 1 and labels.shape[1] > 1
        if not is_multilabel:
            cm = confusion_matrix(labels, predictions)
            cm_list = cm.tolist()
        else:
            cm_list = None
        
        # 构造结果
        results = {
            'accuracy': accuracy,
            'micro_f1': micro_f1,
            'macro_f1': macro_f1,
            'weighted_f1': weighted_f1,
            'auc': auc,
            'auprc': auprc,
            'class_report': class_report,
            'confusion_matrix': cm_list
        }
        
        # 记录指标
        self.metrics['accuracy'].append(accuracy)
        self.metrics['micro_f1'].append(micro_f1)
        self.metrics['macro_f1'].append(macro_f1)
        self.metrics['weighted_f1'].append(weighted_f1)
        self.metrics['auc'].append(auc)
        self.metrics['auprc'].append(auprc)
        
        logger.info(f"评估指标计算完成")
        logger.info(f"准确率: {accuracy:.4f}, Micro-F1: {micro_f1:.4f}, Macro-F1: {macro_f1:.4f}, AUC: {auc:.4f}, AUPRC: {auprc:.4f}")
        
        return results
    
    def _save_evaluation_results(self, 
                               predictions: List[int],
                               labels: List[int],
                               probabilities: List[List[float]],
                               evaluation_mode: str,
                               llapa_comparison: Optional[Dict[str, Any]] = None
                               ):
        """
        保存评估结果
        
        Args:
            predictions (List[int]): 预测结果
            labels (List[int]): 真实标签
            probabilities (List[List[float]]): 预测概率
            evaluation_mode (str): 评估模式
            llapa_comparison (Optional[Dict[str, Any]]): 与 LLAPA 的对比数据
        """
        # 创建结果目录
        results_dir = self.config.get('evaluation', {}).get('results_dir', 'evaluation_results')
        os.makedirs(results_dir, exist_ok=True)
        
        # 生成时间戳
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        
        # 保存详细结果
        results = {
            'timestamp': timestamp,
            'evaluation_mode': evaluation_mode,
            'predictions': np.array(predictions).tolist(),
            'labels': np.array(labels).tolist(),
            'probabilities': np.array(probabilities).tolist(),
            'relation_type_mapping': self.relation_type_mapping
        }
        
        if llapa_comparison:
            results['llapa_comparison'] = llapa_comparison
        
        results_path = os.path.join(results_dir, f"{evaluation_mode}_results_{timestamp}.json")
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=4)
        
        logger.info(f"评估详细结果已保存到：{results_path}")
    
    def print_evaluation_results(self, results: Dict[str, float]):
        """
        打印评估结果
        
        Args:
            results (Dict[str, float]): 评估结果
        """
        print("\n" + "="*50)
        print("评估结果")
        print("="*50)
        
        # 打印基本指标
        print(f"准确率: {results['accuracy']:.4f}")
        print(f"精确率: {results['precision']:.4f}")
        print(f"召回率: {results['recall']:.4f}")
        print(f"F1分数: {results['f1']:.4f}")
        print(f"AUC: {results['auc']:.4f}")
        print(f"损失: {results['loss']:.4f}")
        print(f"评估时间: {results['evaluation_time']:.2f}秒")
        
        print("\n" + "="*50)
        print("类别报告")
        print("="*50)
        
        # 打印类别报告
        class_report = results.get('class_report', {})
        for class_name, metrics in class_report.items():
            if class_name in ['accuracy', 'macro avg', 'weighted avg']:
                print(f"\n{class_name}:")
                for metric_name, value in metrics.items():
                    print(f"  {metric_name}: {value:.4f}")
            else:
                print(f"{class_name}:")
                for metric_name, value in metrics.items():
                    print(f"  {metric_name}: {value:.4f}")
        
        print("\n" + "="*50)
        print("混淆矩阵")
        print("="*50)
        
        # 打印混淆矩阵
        cm = np.array(results.get('confusion_matrix', []))
        if cm.shape[0] > 0:
            # 打印行标签
            print("\t" + "\t".join([self.relation_type_mapping[i] for i in range(cm.shape[1])]))
            
            for i in range(cm.shape[0]):
                print(self.relation_type_mapping[i] + "\t" + "\t".join(map(str, cm[i])))