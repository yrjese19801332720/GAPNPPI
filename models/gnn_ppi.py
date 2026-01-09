import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv, EdgeConv
from torch_geometric.data import Data
from typing import Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class GNN_PPI(nn.Module):
    """图神经网络PPI模型"""
    
    def __init__(self, 
                 in_channels: int = 320,
                 hidden_channels: int = 128,
                 out_channels: int = 128,
                 num_edge_features: int = 32,
                 num_layers: int = 3,
                 num_heads: int = 4,
                 dropout: float = 0.2,
                 gnn_type: str = 'gat'
                 ):  
        """
        初始化GNN_PPI模型
        
        Args:
            in_channels (int): 输入特征维度
            hidden_channels (int): 隐藏层维度
            out_channels (int): 输出特征维度
            num_edge_features (int): 边特征维度
            num_layers (int): GNN层数
            num_heads (int): 注意力头数量（仅GAT使用）
            dropout (float): Dropout概率
            gnn_type (str): GNN类型 ('gat' 或 'gcn')
        """
        super().__init__()
        
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_edge_features = num_edge_features
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.dropout = dropout
        self.gnn_type = gnn_type.lower()
        self.use_gat = self.gnn_type == 'gat'
        
        # 节点特征变换层
        self.node_transform = nn.Linear(in_channels, hidden_channels)
        
        # 边特征变换层
        self.edge_transform = nn.Linear(num_edge_features, hidden_channels)
        
        # GNN层
        self.gnn_layers = nn.ModuleList()
        self.edge_update_layers = nn.ModuleList()
        
        for i in range(num_layers):
            if self.use_gat:
                # 使用图注意力网络
                gnn_layer = GATConv(
                    in_channels=hidden_channels,
                    out_channels=hidden_channels // num_heads,
                    heads=num_heads,
                    edge_dim=hidden_channels if i > 0 else hidden_channels,  # 确保边特征维度一致
                    dropout=dropout,
                    concat=True
                )
            else:
                # 使用图卷积网络
                gnn_layer = GCNConv(
                    in_channels=hidden_channels,
                    out_channels=hidden_channels,
                    improved=True
                )
            
            self.gnn_layers.append(gnn_layer)
            
            # 边特征更新层
            edge_update = nn.Sequential(
                nn.Linear(hidden_channels * 2 + hidden_channels, hidden_channels),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_channels, hidden_channels)
            )
            self.edge_update_layers.append(edge_update)
        
        # 输出层
        self.output_node_layer = nn.Linear(hidden_channels, out_channels)
        self.output_edge_layer = nn.Linear(hidden_channels, hidden_channels)
        
        logger.info(f"GNN_PPI模型初始化完成，使用{gnn_type.upper()}，{num_layers}层")
    
    def forward(self, graph_data: Data) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            graph_data (Data): 图数据对象，包含x, edge_index, edge_attr
            
        Returns:
            Tuple[torch.Tensor, torch.Tensor]: 更新后的节点特征和边特征
        """
        x, edge_index, edge_attr = graph_data.x, graph_data.edge_index, graph_data.edge_attr
        
        # 转换节点特征
        x = F.relu(self.node_transform(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        # 转换初始边特征
        edge_attr = F.relu(self.edge_transform(edge_attr))
        
        # 逐层传播
        for i in range(self.num_layers):
            # GNN层前向传播
            if self.use_gat:
                # GAT支持边特征
                x_new = self.gnn_layers[i](x, edge_index, edge_attr=edge_attr)
            else:
                # GCN不支持边特征，只传递节点特征
                x_new = self.gnn_layers[i](x, edge_index)
            
            # 边特征更新
            edge_attr = self._update_edge_features(x, x_new, edge_index, edge_attr, i)
            
            # 更新节点特征
            x = F.relu(x_new)
            x = F.dropout(x, p=self.dropout, training=self.training)
        
        # 输出层
        x_out = self.output_node_layer(x)
        edge_attr_out = self.output_edge_layer(edge_attr)
        
        return x_out, edge_attr_out
    
    def _update_edge_features(self, 
                             x_prev: torch.Tensor,
                             x_new: torch.Tensor,
                             edge_index: torch.Tensor,
                             edge_attr: torch.Tensor,
                             layer_idx: int
                             ) -> torch.Tensor:
        """
        更新边特征
        
        Args:
            x_prev (torch.Tensor): 更新前的节点特征
            x_new (torch.Tensor): 更新后的节点特征
            edge_index (torch.Tensor): 边索引
            edge_attr (torch.Tensor): 当前边特征
            layer_idx (int): 当前层索引
            
        Returns:
            torch.Tensor: 更新后的边特征
        """
        # 获取源节点和目标节点的索引
        src_idx, dst_idx = edge_index
        
        # 获取源节点和目标节点的特征
        src_prev = x_prev[src_idx]
        src_new = x_new[src_idx]
        dst_prev = x_prev[dst_idx]
        dst_new = x_new[dst_idx]
        
        # 计算边的特征更新
        if self.use_gat:
            # GAT情况下，边特征已经在GAT层中被使用
            # 使用源节点和目标节点的新特征更新边特征
            edge_update_input = torch.cat([src_new, dst_new, edge_attr], dim=-1)
        else:
            # GCN情况下，边特征未被使用，需要手动更新
            # 使用源节点、目标节点特征以及当前边特征以匹配 3*hidden_channels
            edge_update_input = torch.cat([src_new, dst_new, edge_attr], dim=-1)
        
        # 应用边更新层
        new_edge_attr = self.edge_update_layers[layer_idx](edge_update_input)
        
        return new_edge_attr
    
    def get_edge_feature(self, 
                        node_i: int, 
                        node_j: int, 
                        graph_data: Data
                        ) -> Optional[torch.Tensor]:
        """
        获取特定边的特征
        
        Args:
            node_i (int): 源节点索引
            node_j (int): 目标节点索引
            graph_data (Data): 图数据对象
            
        Returns:
            Optional[torch.Tensor]: 边特征向量，如果边不存在则返回None
        """
        # 查找边索引
        edge_index = graph_data.edge_index.cpu().numpy()
        edge_attr = graph_data.edge_attr
        
        # 查找源节点和目标节点对应的边
        src_mask = (edge_index[0] == node_i)
        dst_mask = (edge_index[1] == node_j)
        edge_mask = src_mask & dst_mask
        
        edge_indices = torch.where(edge_mask)[0]
        
        if len(edge_indices) > 0:
            # 取第一个匹配的边
            return edge_attr[edge_indices[0]]
        else:
            logger.warning(f"边 ({node_i}, {node_j}) 不存在")
            return None
    
    def get_neighbor_features(self, 
                             node_idx: int,
                             graph_data: Data
                             ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        获取节点的邻居特征
        
        Args:
            node_idx (int): 节点索引
            graph_data (Data): 图数据对象
            
        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: 
                - 邻居节点索引
                - 邻居节点特征
                - 边特征
        """
        edge_index = graph_data.edge_index
        x = graph_data.x
        edge_attr = graph_data.edge_attr
        
        # 查找所有以node_idx为源节点的边
        src_mask = (edge_index[0] == node_idx)
        neighbor_indices = edge_index[1][src_mask]
        edge_attrs = edge_attr[src_mask]
        
        # 获取邻居节点特征
        neighbor_features = x[neighbor_indices]
        
        return neighbor_indices, neighbor_features, edge_attrs

