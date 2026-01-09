import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
from typing import List, Tuple, Dict, Optional
from torch_geometric.data import Data

from .node_representations import NodeRepresentation, NeighborRepresentation
from .attention_mechanism import TargetConditionedAttention
from .rnn_encoder import PathRNNEncoder
from graph.utils import get_node_neighbors, has_edge

logger = logging.getLogger(__name__)


class ExploratoryCOTGenerator(nn.Module):
    """
    探索性COT生成器，集成所有组件生成CoT路径
    主要方法：generate_chain(start_protein_id, target_protein_info, graph_data, training=True)
    """
    
    def __init__(self, 
                 node_representation: NodeRepresentation,
                 neighbor_representation: NeighborRepresentation,
                 attention_mechanism: TargetConditionedAttention,
                 rnn_encoder: PathRNNEncoder,
                 gnn_model: Optional[nn.Module] = None,
                 max_steps: int = 20,
                 beam_size: int = 3,
                 device: torch.device = torch.device('cpu')
                 ):
        """
        初始化COT生成器
        
        Args:
            node_representation (NodeRepresentation): 节点表征模块
            neighbor_representation (NeighborRepresentation): 邻居表征模块
            attention_mechanism (TargetConditionedAttention): 注意力机制模块
            rnn_encoder (PathRNNEncoder): RNN编码器模块
            gnn_model (Optional[nn.Module]): GNN模型（可选）
            max_steps (int): 最大步数
            beam_size (int): Beam search大小
            device (torch.device): 设备
        """
        super().__init__()
        
        self.node_rep = node_representation
        self.neighbor_rep = neighbor_representation
        self.attention = attention_mechanism
        self.rnn_encoder = rnn_encoder
        self.gnn_model = gnn_model
        self.max_steps = max_steps
        self.beam_size = beam_size
        self.device = device
        self.edge_dim = rnn_encoder.edge_dim
        self.policy_head = nn.Linear(self.node_rep.node_dim, self.max_steps + 1).to(self.device)
        
        # 初始历史编码（全零向量）
        self.initial_history = nn.Parameter(torch.zeros(rnn_encoder.rnn_dim))
        
        # 缓存边特征查找表以加速
        self._edge_feature_lookup = None
        self._last_graph_id = None
        
        logger.info(f"ExploratoryCOTGenerator初始化完成，最大步数: {max_steps}")
    
    def _get_edge_lookup(self, graph_data):
        """获取或构建边特征查找表"""
        graph_id = id(graph_data)
        if self._edge_feature_lookup is not None and self._last_graph_id == graph_id:
            return self._edge_feature_lookup
            
        logger.info("正在构建边特征查找表 (约 170,000 条边)，请稍候...")
        lookup = {}
        if hasattr(graph_data, 'edge_index') and hasattr(graph_data, 'edge_attr'):
            edge_index = graph_data.edge_index.cpu()
            edge_attr = graph_data.edge_attr.cpu()
            for i in range(edge_index.size(1)):
                u, v = edge_index[0, i].item(), edge_index[1, i].item()
                lookup[(u, v)] = edge_attr[i]
        
        self._edge_feature_lookup = lookup
        self._last_graph_id = graph_id
        logger.info(f"边特征查找表构建完成，包含 {len(lookup)} 条边")
        return lookup

    def generate_chain(self, 
                      start_protein_id: int,
                      target_protein_info: Dict,
                      graph_data: Data,
                      training: bool = True,
                      device: torch.device = torch.device('cpu'),
                      edge_feature_lookup: Optional[Dict] = None,
                      exclude_direct_edge: bool = False
                      ) -> Dict:
        """
        生成COT路径
        
        Args:
            start_protein_id (int): 起始蛋白质ID
            target_protein_info (Dict): 目标蛋白质信息，包含ESM特征
            graph_data (Data): PyG的Data对象，包含图结构和特征
            training (bool): 是否为训练模式
            device (torch.device): 设备
            edge_feature_lookup (Optional[Dict]): 预先构建的边特征查找表
            exclude_direct_edge (bool): 是否在第一步排除指向目标的直接边，强制多步探索
            
        Returns:
            Dict: 路径信息
        """
        # 获取目标ID（如果存在）
        target_id = target_protein_info.get('protein_id')
        
        # 初始化结果
        path = [start_protein_id]
        relations = []
        log_probs = []
        path_encodings = []
        selected_edge_features = [] # 记录实际选择的边特征
        visited_nodes = set([start_protein_id])
        
        # 获取目标ESM特征
        target_esm = target_protein_info['esm_features'].to(device)
        
        # 如果没有提供查找表，则从缓存获取或在此构建
        if edge_feature_lookup is None:
            edge_feature_lookup = self._get_edge_lookup(graph_data)
        
        # 初始化RNN状态和历史编码
        current_history = self.initial_history.to(device)
        rnn_state = self.rnn_encoder.get_initial_state(batch_size=1, device=device)
        
        for step in range(self.max_steps):
            current_node_id = path[-1]
            
            # 1. 获取当前节点表征e_i
            current_node_features = graph_data.x[current_node_id].to(device)
            e_i = self.node_rep(current_node_features, current_history)
            
            # 2. 获取邻居及其特征
            neighbors = get_node_neighbors(graph_data, current_node_id)
            
            if not neighbors:
                # 没有邻居，结束路径
                logger.warning(f"节点 {current_node_id} 没有邻居，结束路径生成")
                break
            
            # 获取邻居特征
            neighbor_features = graph_data.x[neighbors].to(device)  # [N, esm_dim]
            
            # 获取边特征
            edge_attrs = []
            for neighbor_id in neighbors:
                # 优先从查找表获取
                edge_attr = edge_feature_lookup.get((current_node_id, neighbor_id))
                if edge_attr is None:
                    # 回退到反向查找
                    edge_attr = edge_feature_lookup.get((neighbor_id, current_node_id))
                
                if edge_attr is not None:
                    edge_attrs.append(edge_attr.to(device))
                else:
                    # 如果仍然没有，返回零向量
                    edge_attrs.append(torch.zeros(self.edge_dim, device=device))
            
            edge_attrs = torch.stack(edge_attrs)  # [N, edge_dim]
            
            # 生成邻居表征e_j
            e_j_neighbors = self.neighbor_rep(neighbor_features, edge_attrs)
            
            # 3. 注意力机制选择下一节点
            # 创建掩码：已访问节点 + (可选) 第一步排除目标直接边
            mask_list = []
            for n in neighbors:
                mask = 0.0
                if n in visited_nodes:
                    mask = 1.0
                # 如果开启了排除直接边，且当前是第一步，且邻居就是目标节点
                elif exclude_direct_edge and step == 0 and target_id is not None and n == target_id:
                    mask = 1.0
                mask_list.append(mask)
            
            visited_mask = torch.tensor(mask_list, device=device)
            
            # 检查是否所有邻居都已访问
            if torch.all(visited_mask.bool()):
                logger.warning(f"所有邻居均已访问，节点 {current_node_id}，结束路径")
                break
            
            # 计算注意力权重
            attention_weights, relation_logits = self.attention(
                e_i, e_j_neighbors, target_esm,
                training=training,
                prev_visited=visited_mask
            )
            
            # 检查注意力权重是否有效
            if torch.isnan(attention_weights).any():
                logger.error(f"注意力权重包含NaN: {attention_weights}")
                break
            
            # 采样或贪婪选择下一节点
            next_node_idx, next_node_weight = self.attention.sample_next_node(attention_weights, training=training)
            
            if next_node_weight == 0:
                logger.warning("选中的节点权重为0，结束路径")
                break
            
            if isinstance(next_node_idx, torch.Tensor):
                next_node_idx = next_node_idx.item()
            
            # 获取实际的节点ID和关系类型
            next_node_id = neighbors[next_node_idx]
            relation_type = torch.argmax(relation_logits[next_node_idx]).item()
            
            # 4. 更新RNN状态和历史编码
            # 准备新的序列输入
            new_node_feat = graph_data.x[next_node_id].to(device)
            new_edge_feat = edge_attrs[next_node_idx]
            
            # 计算新节点的表征
            e_next = self.node_rep(new_node_feat, current_history)
            
            # 更新RNN状态
            node_seq = e_i.unsqueeze(0).unsqueeze(0)  # [1, 1, node_dim]
            edge_seq = new_edge_feat.unsqueeze(0).unsqueeze(0)  # [1, 1, edge_dim]
            
            updated_history, rnn_state = self.rnn_encoder(
                node_seq, edge_seq, rnn_state
            )
            
            current_history = updated_history.squeeze(0)
            
            # 5. 记录路径信息
            path.append(next_node_id)
            relations.append(relation_type)
            log_probs.append(torch.log(next_node_weight).item())
            path_encodings.append(current_history.detach().cpu().numpy())
            selected_edge_features.append(new_edge_feat.detach().cpu())
            
            # 标记为已访问
            visited_nodes.add(next_node_id)
            
            # 检查是否到达目标
            if 'protein_id' in target_protein_info and next_node_id == target_protein_info['protein_id']:
                logger.info(f"在第 {step+1} 步到达目标节点 {next_node_id}")
                break
            
            # 检查是否形成环路（如果已经访问过该节点）
            if next_node_id in path[:-1]:
                logger.warning(f"路径出现环路，节点 {next_node_id} 已经被访问过")
                break
        
        # 整理结果
        result = {
            'path': path,
            'relations': relations,
            'log_probs': log_probs,
            'path_encodings': path_encodings,
            'success': 'protein_id' in target_protein_info and path[-1] == target_protein_info['protein_id'],
            'steps_taken': len(path) - 1,
            'edge_features': torch.stack(selected_edge_features) if selected_edge_features else torch.zeros((0, self.edge_dim))
        }
        
        logger.info(f"路径生成完成，长度: {len(path)}, 成功: {result['success']}, 步数: {result['steps_taken']}")
        
        return result
    
    def get_action_probabilities(self, states: torch.Tensor, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        获取动作概率和熵（用于PPO训练）
        重新计算给定路径（actions）在当前策略下的对数概率
        
        Args:
            states (torch.Tensor): 状态张量 [batch_size, state_dim] (起始节点表征 + 目标ESM特征)
            actions (torch.Tensor): 动作张量 [batch_size, seq_len] (节点索引序列)
            
        Returns:
            Tuple[torch.Tensor, torch.Tensor]: (对数概率,熵) [batch_size]
        """
        batch_size = actions.size(0)
        seq_len = actions.size(1)
        device = actions.device
        
        if not hasattr(self, '_current_graph') or self._current_graph is None:
            # 如果没有当前图信息，回退到简化版
            logger.warning("No current graph in COT generator, using dummy policy head")
            logits = self.policy_head(states)
            log_probs_all = F.log_softmax(logits, dim=-1)
            return log_probs_all.mean(dim=-1), -(log_probs_all.exp() * log_probs_all).sum(dim=-1)

        graph_data = self._current_graph
        
        # 尝试从 states 中提取 target_esms
        # states 维度是 [batch_size, node_dim + esm_dim]
        node_dim = self.node_rep.node_dim
        if states.size(-1) > node_dim:
            target_esms = states[:, node_dim:]
        else:
            target_esms = getattr(self, '_current_target_esms', None)
        
        path_log_probs = torch.zeros(batch_size, device=device)
        total_entropies = torch.zeros(batch_size, device=device)
        
        # 初始历史和状态
        current_histories = self.initial_history.to(device).unsqueeze(0).expand(batch_size, -1)
        rnn_states = self.rnn_encoder.get_initial_state(batch_size=batch_size, device=device)
        
        # 使用缓存的边特征查找表
        edge_feature_lookup = self._get_edge_lookup(graph_data)

        for t in range(seq_len - 1):
            u_batch = actions[:, t]
            v_batch = actions[:, t+1]
            
            # 批量获取当前节点表征
            u_feats = graph_data.x[u_batch].to(device)
            e_i_batch = self.node_rep(u_feats, current_histories)
            
            step_v_edge_feats = []
            
            for i in range(batch_size):
                curr_node = u_batch[i].item()
                next_node = v_batch[i].item()
                
                # 如果是填充值（0），跳过
                if next_node == 0:
                    step_v_edge_feats.append(torch.zeros(self.edge_dim, device=device))
                    continue
                    
                # 1. 获取当前节点表征 (已批量计算)
                e_i = e_i_batch[i]
                
                # 2. 获取邻居和边特征
                neighbors = get_node_neighbors(graph_data, curr_node)
                if not neighbors:
                    step_v_edge_feats.append(torch.zeros(self.edge_dim, device=device))
                    continue
                    
                neighbor_features = graph_data.x[neighbors].to(device)
                
                edge_attrs = []
                for n_id in neighbors:
                    attr = edge_feature_lookup.get((curr_node, n_id))
                    if attr is None:
                        attr = edge_feature_lookup.get((n_id, curr_node))
                    if attr is not None:
                        edge_attrs.append(attr.to(device))
                    else:
                        edge_attrs.append(torch.zeros(self.edge_dim, device=device))
                
                edge_attrs = torch.stack(edge_attrs)
                e_j_neighbors = self.neighbor_rep(neighbor_features, edge_attrs)
                
                # 3. 计算注意力
                target_esm = target_esms[i] if target_esms is not None else torch.zeros(self.attention.esm_dim, device=device)
                weights, _ = self.attention(e_i, e_j_neighbors, target_esm, training=True)
                
                # 找到 next_node 在 neighbors 中的索引
                try:
                    next_idx = (torch.tensor(neighbors) == next_node).nonzero(as_tuple=True)[0][0]
                    step_log_prob = torch.log(weights[next_idx] + 1e-10)
                    path_log_probs[i] += step_log_prob
                    
                    entropy = -(weights * torch.log(weights + 1e-10)).sum()
                    total_entropies[i] += entropy
                    
                    step_v_edge_feats.append(edge_attrs[next_idx])
                except (IndexError, RuntimeError):
                    path_log_probs[i] += -10.0
                    step_v_edge_feats.append(torch.zeros(self.edge_dim, device=device))
            
            # 4. 批量更新RNN状态 (保持微分链)
            v_edge_feats = torch.stack(step_v_edge_feats)
            
            # 批量更新历史编码
            current_histories, rnn_states = self.rnn_encoder.update_path_encoding(
                current_histories, e_i_batch, v_edge_feats, rnn_states
            )
        
        return path_log_probs, total_entropies / (seq_len - 1)

    def batch_generate_chains(self, 
                             start_protein_ids: List[int],
                             target_protein_infos: List[Dict],
                             graph_data: Data,
                             training: bool = True,
                             device: torch.device = torch.device('cpu'),
                             exclude_direct_edge: bool = False
                             ) -> List[Dict]:
        """
        批量生成COT路径
        
        Args:
            start_protein_ids (List[int]): 起始蛋白质ID列表
            target_protein_infos (List[Dict]): 目标蛋白质信息列表
            graph_data (Data): PyG的Data对象
            training (bool): 是否为训练模式
            device (torch.device): 设备
            exclude_direct_edge (bool): 是否在第一步排除指向目标的直接边，强制多步探索
            
        Returns:
            List[Dict]: 路径信息列表
        """
        # 缓存当前图和目标特征，供 PPO 训练使用
        self._current_graph = graph_data
        self._current_target_esms = torch.stack([info['esm_features'] for info in target_protein_infos]).to(device)
        
        # 预先构建边特征查找表以加速批量生成
        edge_feature_lookup = {}
        edge_index = graph_data.edge_index.cpu()
        edge_attr = graph_data.edge_attr.cpu()
        for i in range(edge_index.size(1)):
            u, v = edge_index[0, i].item(), edge_index[1, i].item()
            edge_feature_lookup[(u, v)] = edge_attr[i]
            
        results = []
        
        for start_id, target_info in zip(start_protein_ids, target_protein_infos):
            result = self.generate_chain(
                start_protein_id=start_id,
                target_protein_info=target_info,
                graph_data=graph_data,
                training=training,
                device=device,
                edge_feature_lookup=edge_feature_lookup,
                exclude_direct_edge=exclude_direct_edge
            )
            results.append(result)
        
        return results
    
    def get_path_metrics(self, path_info: Dict) -> Dict:
        """
        计算路径指标
        
        Args:
            path_info (Dict): 路径信息
            
        Returns:
            Dict: 路径指标
        """
        path = path_info['path']
        relations = path_info['relations']
        log_probs = path_info['log_probs']
        
        metrics = {
            'path_length': len(path),
            'number_of_relations': len(relations),
            'total_log_prob': sum(log_probs) if log_probs else 0,
            'average_log_prob': sum(log_probs) / len(log_probs) if log_probs else 0,
            'success': path_info['success'],
            'steps_taken': path_info['steps_taken']
        }
        
        return metrics
