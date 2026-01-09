import torch
import torch.nn as nn
import logging
from typing import Tuple, Optional

logger = logging.getLogger(__name__)


class PathRNNEncoder(nn.Module):
    """
    RNN路径编码器，用于编码COT路径历史
    输入：路径中每个步骤的节点特征和关系特征
    输出：历史编码Pro_i，用于当前节点表征
    """
    
    def __init__(self, 
                 node_dim: int = 256,
                 edge_dim: int = 64,
                 rnn_dim: int = 512,
                 num_layers: int = 2,
                 rnn_type: str = 'lstm',
                 bidirectional: bool = False,
                 dropout_rate: float = 0.1
                 ):
        """
        初始化RNN路径编码器
        
        Args:
            node_dim (int): 节点特征维度
            edge_dim (int): 边特征维度
            rnn_dim (int): RNN隐藏层维度
            num_layers (int): RNN层数
            rnn_type (str): RNN类型 ('lstm' 或 'gru')
            bidirectional (bool): 是否为双向RNN
            dropout_rate (float): Dropout率
        """
        super().__init__()
        
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.rnn_dim = rnn_dim
        self.num_layers = num_layers
        self.rnn_type = rnn_type.lower()
        self.bidirectional = bidirectional
        self.dropout_rate = dropout_rate
        
        # 输入特征维度（节点特征 + 边特征）
        self.input_dim = node_dim + edge_dim
        
        # 方向数
        self.num_directions = 2 if bidirectional else 1
        
        # 创建RNN单元
        if self.rnn_type == 'lstm':
            self.rnn = nn.LSTM(
                input_size=self.input_dim,
                hidden_size=rnn_dim,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=bidirectional,
                dropout=dropout_rate if num_layers > 1 else 0
            )
        elif self.rnn_type == 'gru':
            self.rnn = nn.GRU(
                input_size=self.input_dim,
                hidden_size=rnn_dim,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=bidirectional,
                dropout=dropout_rate if num_layers > 1 else 0
            )
        else:
            raise ValueError(f"不支持的RNN类型: {rnn_type}，请选择 'lstm' 或 'gru'")
        
        # 最终输出投影层
        self.output_projection = nn.Linear(rnn_dim * self.num_directions, rnn_dim)
        
        logger.info(f"PathRNNEncoder初始化完成，RNN类型: {rnn_type}，隐藏维度: {rnn_dim}，层数: {num_layers}")
    
    def forward(self, 
                node_features: torch.Tensor, 
                edge_features: torch.Tensor,
                initial_state: Optional[Tuple[torch.Tensor, ...]] = None
                ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...]]:
        """
        前向传播
        
        Args:
            node_features (torch.Tensor): 路径节点特征 [batch_size, seq_len, node_dim]
            edge_features (torch.Tensor): 路径边特征 [batch_size, seq_len, edge_dim]
            initial_state (Optional[Tuple[torch.Tensor, ...]]): 初始隐藏状态
            
        Returns:
            Tuple[torch.Tensor, Tuple[torch.Tensor, ...]]:
                - 路径编码 [batch_size, rnn_dim]
                - 最终隐藏状态
        """
        # 检查输入维度
        if node_features.dim() != 3:
            raise ValueError(f"node_features维度应为 [batch_size, seq_len, node_dim]，当前为 {node_features.shape}")
        if edge_features.dim() != 3:
            raise ValueError(f"edge_features维度应为 [batch_size, seq_len, edge_dim]，当前为 {edge_features.shape}")
        
        # 拼接节点特征和边特征
        input_features = torch.cat([node_features, edge_features], dim=2)  # [batch_size, seq_len, input_dim]
        
        # RNN前向传播
        outputs, final_state = self.rnn(input_features, initial_state)
        
        # 保持final_state原始形状以便后续作为初始状态输入
        # LSTM: (h_n, c_n) 形状为 [num_layers*num_directions, batch, hidden_size]
        # GRU: h_n 形状为 [num_layers*num_directions, batch, hidden_size]
        # 不对final_state进行维度压缩或拼接，确保与RNN期望一致
        
        # 获取最后一个时间步的输出
        last_output = outputs[:, -1, :]
        
        # 投影到最终维度
        path_encoding = self.output_projection(last_output)
        
        return path_encoding, final_state
    
    def encode_single_path(self, 
                          node_features: torch.Tensor,
                          edge_features: torch.Tensor,
                          initial_state: Optional[Tuple[torch.Tensor, ...]] = None
                          ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...]]:
        """
        编码单个路径（无batch维度）
        
        Args:
            node_features (torch.Tensor): 路径节点特征 [seq_len, node_dim]
            edge_features (torch.Tensor): 路径边特征 [seq_len, edge_dim]
            initial_state (Optional[Tuple[torch.Tensor, ...]]): 初始隐藏状态
            
        Returns:
            Tuple[torch.Tensor, Tuple[torch.Tensor, ...]]:
                - 路径编码 [rnn_dim]
                - 最终隐藏状态
        """
        # 添加batch维度
        node_features = node_features.unsqueeze(0)
        edge_features = edge_features.unsqueeze(0)
        
        # 前向传播
        path_encoding, final_state = self.forward(node_features, edge_features, initial_state)
        
        # 移除batch维度
        path_encoding = path_encoding.squeeze(0)
        
        if self.rnn_type == 'lstm':
            h_n, c_n = final_state
            h_n = h_n.squeeze(0)
            c_n = c_n.squeeze(0)
            final_state = (h_n, c_n)
        else:
            final_state = final_state.squeeze(0)
        
        return path_encoding, final_state
    
    def get_initial_state(self, 
                         batch_size: int,
                         device: torch.device
                         ) -> Tuple[torch.Tensor, ...]:
        """
        获取初始隐藏状态
        
        Args:
            batch_size (int): 批量大小
            device (torch.device): 设备
            
        Returns:
            Tuple[torch.Tensor, ...]: 初始隐藏状态
        """
        h_0 = torch.zeros(
            self.num_layers * self.num_directions, 
            batch_size, 
            self.rnn_dim, 
            device=device
        )
        
        if self.rnn_type == 'lstm':
            c_0 = torch.zeros(
                self.num_layers * self.num_directions, 
                batch_size, 
                self.rnn_dim, 
                device=device
            )
            return (h_0, c_0)
        else:
            return h_0
    
    def update_path_encoding(self, 
                           current_encoding: torch.Tensor,
                           new_node: torch.Tensor,
                           new_edge: torch.Tensor,
                           initial_state: Optional[Tuple[torch.Tensor, ...]] = None
                           ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...]]:
        """
        更新路径编码（添加新的节点和边）
        
        Args:
            current_encoding (torch.Tensor): 当前路径编码 [batch_size, rnn_dim] 或 [rnn_dim]
            new_node (torch.Tensor): 新节点特征 [batch_size, node_dim] 或 [node_dim]
            new_edge (torch.Tensor): 新边特征 [batch_size, edge_dim] 或 [edge_dim]
            initial_state (Optional[Tuple[torch.Tensor, ...]]): 初始隐藏状态
            
        Returns:
            Tuple[torch.Tensor, Tuple[torch.Tensor, ...]]:
                - 更新后的路径编码
                - 最终隐藏状态
        """
        # 处理无batch维度的情况
        has_batch_dim = current_encoding.dim() == 2
        
        if not has_batch_dim:
            # 添加batch维度
            current_encoding = current_encoding.unsqueeze(0)
            new_node = new_node.unsqueeze(0)
            new_edge = new_edge.unsqueeze(0)
        
        batch_size = current_encoding.shape[0]
        
        # 处理序列长度为1的情况（只添加新节点和边）
        new_node_seq = new_node.unsqueeze(1)  # [batch_size, 1, node_dim]
        new_edge_seq = new_edge.unsqueeze(1)  # [batch_size, 1, edge_dim]
        
        # 前向传播
        updated_encoding, final_state = self.forward(new_node_seq, new_edge_seq, initial_state)
        
        # 移除batch维度
        if not has_batch_dim:
            updated_encoding = updated_encoding.squeeze(0)
            if self.rnn_type == 'lstm':
                h_n, c_n = final_state
                h_n = h_n.squeeze(0)
                c_n = c_n.squeeze(0)
                final_state = (h_n, c_n)
            else:
                final_state = final_state.squeeze(0)
        
        return updated_encoding, final_state
