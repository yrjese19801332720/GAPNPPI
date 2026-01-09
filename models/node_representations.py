import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple
import logging

logger = logging.getLogger(__name__)


class NodeRepresentation(nn.Module):
    """
    节点表征函数 f: 生成当前节点的表征 e_i
    输入: P_t_i (ESM特征), Pro_i (RNN历史编码)
    输出: e_i [node_dim]
    """
    
    def __init__(self, 
                 esm_dim: int = 1280, 
                 rnn_dim: int = 256,
                 node_dim: int = 256,
                 hidden_dim: int = 512,
                 dropout: float = 0.2
                 ):
        """
        初始化节点表征函数
        
        Args:
            esm_dim (int): ESM特征维度
            rnn_dim (int): RNN历史编码维度
            node_dim (int): 输出节点表征维度
            hidden_dim (int): 隐藏层维度
            dropout (float): Dropout概率
        """
        super().__init__()
        
        self.esm_dim = esm_dim
        self.rnn_dim = rnn_dim
        self.node_dim = node_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        
        # 特征融合MLP
        self.mlp = nn.Sequential(
            nn.Linear(esm_dim + rnn_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, node_dim)
        )
        
        logger.info(f"NodeRepresentation初始化完成，输入维度: ESM({esm_dim}) + RNN({rnn_dim})，输出维度: {node_dim}")
    
    def forward(self, 
                esm_features: torch.Tensor, 
                rnn_history: torch.Tensor
                ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            esm_features (torch.Tensor): ESM特征张量 [batch_size, esm_dim] 或 [esm_dim]
            rnn_history (torch.Tensor): RNN历史编码 [batch_size, rnn_dim] 或 [rnn_dim]
            
        Returns:
            torch.Tensor: 节点表征 e_i [batch_size, node_dim] 或 [node_dim]
        """
        # 记录原始维度是否为1D (单样本)
        is_single_sample = esm_features.dim() == 1
        
        # 处理单样本输入
        if is_single_sample:
            esm_features = esm_features.unsqueeze(0)
        if rnn_history.dim() == 1:
            rnn_history = rnn_history.unsqueeze(0)
        
        # 融合特征
        combined_features = torch.cat([esm_features, rnn_history], dim=1)
        
        # 应用MLP
        node_rep = self.mlp(combined_features)
        
        # 处理单样本输出 - 仅当输入确认为单样本时才降维
        if is_single_sample:
            node_rep = node_rep.squeeze(0)
        
        return node_rep


class NeighborRepresentation(nn.Module):
    """
    邻居表征函数 g: 生成邻居节点的表征 e_j
    输入: pro_j (邻居特征), e_i_j (边特征)
    输出: e_j [node_dim]
    """
    
    def __init__(self, 
                 neighbor_dim: int = 1280, 
                 edge_dim: int = 256,
                 node_dim: int = 256,
                 hidden_dim: int = 512,
                 dropout: float = 0.2
                 ):
        """
        初始化邻居表征函数
        
        Args:
            neighbor_dim (int): 邻居特征维度
            edge_dim (int): 边特征维度
            node_dim (int): 输出节点表征维度
            hidden_dim (int): 隐藏层维度
            dropout (float): Dropout概率
        """
        super().__init__()
        
        self.neighbor_dim = neighbor_dim
        self.edge_dim = edge_dim
        self.node_dim = node_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        
        # 特征融合MLP
        self.mlp = nn.Sequential(
            nn.Linear(neighbor_dim + edge_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, node_dim)
        )
        
        logger.info(f"NeighborRepresentation初始化完成，输入维度: 邻居特征({neighbor_dim}) + 边特征({edge_dim})，输出维度: {node_dim}")
    
    def forward(self, 
                neighbor_features: torch.Tensor, 
                edge_features: torch.Tensor
                ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            neighbor_features (torch.Tensor): 邻居特征张量 [batch_size, N, neighbor_dim] 或 [N, neighbor_dim]
            edge_features (torch.Tensor): 边特征张量 [batch_size, N, edge_dim] 或 [N, edge_dim]
            
        Returns:
            torch.Tensor: 邻居表征 e_j [batch_size, N, node_dim] 或 [N, node_dim]
        """
        # 记录原始形状以备恢复
        orig_shape = neighbor_features.shape
        has_batch_dim = neighbor_features.dim() == 3
        
        # 检查并统一展平特征
        # 展平为 [Total_N, Dim]
        neighbor_flat = neighbor_features.reshape(-1, self.neighbor_dim)
        
        # 处理边特征：可能需要根据 neighbor_flat 的行数进行调整
        # 检查 edge_features 是否包含 batch 维度且与 neighbor_features 匹配
        if has_batch_dim and edge_features.dim() == 3:
            edge_flat = edge_features.reshape(-1, edge_features.shape[-1])
        else:
            edge_flat = edge_features.reshape(-1, edge_features.shape[-1])
            
        # 如果边特征维度不对，尝试修正（可能是多标签导致的维度爆炸）
        if edge_flat.shape[-1] != self.edge_dim:
            if edge_flat.shape[-1] % self.edge_dim == 0:
                # 可能是 [N, MultiLabel * edge_dim]，取平均或 reshape
                logger.warning(f"边特征维度 ({edge_flat.shape[-1]}) 与期望 ({self.edge_dim}) 不符，尝试自动调整")
                edge_flat = edge_flat.reshape(edge_flat.size(0), -1, self.edge_dim).mean(dim=1)
            else:
                # 实在不匹配，抛出更详细的错误
                raise ValueError(f"边特征维度严重不匹配: 实际 {edge_flat.shape[-1]}, 期望 {self.edge_dim}. "
                                 f"Shapes: neighbor={neighbor_features.shape}, edge={edge_features.shape}")

        # 检查数量是否匹配
        if neighbor_flat.size(0) != edge_flat.size(0):
            # 尝试广播
            if edge_flat.size(0) == 1:
                edge_flat = edge_flat.expand(neighbor_flat.size(0), -1)
            elif neighbor_flat.size(0) % edge_flat.size(0) == 0:
                # 可能是重复利用了边特征
                repeat_factor = neighbor_flat.size(0) // edge_flat.size(0)
                edge_flat = edge_flat.repeat_interleave(repeat_factor, dim=0)
            else:
                raise ValueError(f"数量不匹配且无法广播: 邻居 {neighbor_flat.size(0)}, 边 {edge_flat.size(0)}")
        
        # 融合特征
        combined_features = torch.cat([neighbor_flat, edge_flat], dim=1)
        
        # 应用MLP
        neighbor_rep = self.mlp(combined_features)
        
        # 恢复原始形状
        if has_batch_dim:
            return neighbor_rep.reshape(orig_shape[0], orig_shape[1], self.node_dim)
        else:
            return neighbor_rep.reshape(orig_shape[0], self.node_dim)


class NodePairRepresentation(nn.Module):
    """
    节点对表征函数: 生成两个节点对的联合表征
    用于后续的关系预测
    """
    
    def __init__(self, 
                 node_dim: int = 256,
                 hidden_dim: int = 512,
                 output_dim: int = 7,  # 7种关系类型 (SHS27k)
                 dropout: float = 0.2
                 ):
        """
        初始化节点对表征函数
        
        Args:
            node_dim (int): 节点表征维度
            hidden_dim (int): 隐藏层维度
            output_dim (int): 输出关系类型数量
            dropout (float): Dropout概率
        """
        super().__init__()
        
        self.node_dim = node_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.dropout = dropout
        
        # 节点对特征计算
        self.pair_mlp = nn.Sequential(
            nn.Linear(node_dim * 3, hidden_dim),  # e_i, e_j, |e_i - e_j|
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )
        
        logger.info(f"NodePairRepresentation初始化完成，节点维度: {node_dim}，输出关系类型数量: {output_dim}")
    
    def forward(self, 
                node_rep_i: torch.Tensor, 
                node_rep_j: torch.Tensor
                ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            node_rep_i (torch.Tensor): 节点i的表征 [batch_size, node_dim] 或 [node_dim]
            node_rep_j (torch.Tensor): 节点j的表征 [batch_size, node_dim] 或 [node_dim]
            
        Returns:
            torch.Tensor: 关系预测logits [batch_size, output_dim] 或 [output_dim]
        """
        # 处理单样本输入
        has_batch_dim = node_rep_i.dim() == 2
        
        # 计算节点对特征：拼接e_i, e_j, |e_i - e_j|
        diff_features = torch.abs(node_rep_i - node_rep_j)
        pair_features = torch.cat([node_rep_i, node_rep_j, diff_features], dim=-1)
        
        # 应用MLP
        logits = self.pair_mlp(pair_features)
        
        return logits
