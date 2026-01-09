import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class TargetConditionedAttention(nn.Module):
    """
    目标条件化注意力机制
    输入：e_i, e_j_neighbors, target_embedding
    输出：attention_weights, relation_logits
    """
    
    def __init__(self, 
                 node_dim: int = 256,
                 esm_dim: int = 1280,
                 hidden_dim: int = 512,
                 num_relations: int = 7,  # SHS27k 默认为 7
                 temperature: float = 0.1,
                 exploration_bias: float = 0.1
                 ):
        """
        初始化目标条件化注意力机制
        
        Args:
            node_dim (int): 节点表征维度
            esm_dim (int): 目标ESM特征维度
            hidden_dim (int): 隐藏层维度
            num_relations (int): 关系类型数量
            temperature (float): 注意力温度参数
            exploration_bias (float): 探索偏置参数
        """
        super().__init__()
        
        self.node_dim = node_dim
        self.esm_dim = esm_dim
        self.hidden_dim = hidden_dim
        self.num_relations = num_relations
        self.temperature = temperature
        self.exploration_bias = exploration_bias
        
        # 目标特征投影层
        self.target_projection = nn.Linear(esm_dim, node_dim)
        
        # 条件化转换层
        self.conditioning_mlp = nn.Sequential(
            nn.Linear(node_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, node_dim)
        )
        
        # 注意力查询、键、值投影
        self.query_proj = nn.Linear(node_dim, node_dim)
        self.key_proj = nn.Linear(node_dim, node_dim)
        self.value_proj = nn.Linear(node_dim, node_dim)
        
        # 关系预测头
        self.relation_head = nn.Sequential(
            nn.Linear(node_dim * 3, hidden_dim),  # e_i, e_j, target_proj
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_relations)
        )
        
        logger.info(f"TargetConditionedAttention初始化完成，节点维度: {node_dim}，关系类型数量: {num_relations}")
    
    def forward(self, 
                e_i: torch.Tensor, 
                e_j_neighbors: torch.Tensor, 
                target_embedding: torch.Tensor,
                training: bool = True,
                prev_visited: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            e_i (torch.Tensor): 当前节点表征 [batch_size, node_dim] 或 [node_dim]
            e_j_neighbors (torch.Tensor): 邻居节点表征 [batch_size, N, node_dim] 或 [N, node_dim]
            target_embedding (torch.Tensor): 目标蛋白质ESM嵌入 [batch_size, esm_dim] 或 [esm_dim]
            training (bool): 是否为训练模式
            prev_visited (Optional[torch.Tensor]): 之前访问过的节点掩码 [batch_size, N] 或 [N]
            
        Returns:
            Tuple[torch.Tensor, torch.Tensor]:
                - 注意力权重 [batch_size, N] 或 [N]
                - 关系预测logits [batch_size, N, num_relations] 或 [N, num_relations]
        """
        # 检查输入维度
        has_batch_dim = e_i.dim() == 2
        
        # 目标特征投影
        target_proj = self.target_projection(target_embedding)
        
        # 条件化当前节点表征
        if has_batch_dim:
            # 扩展target_proj以匹配batch_size
            e_i_conditioned = self.conditioning_mlp(torch.cat([e_i, target_proj], dim=1))
        else:
            # 无batch维度
            e_i_conditioned = self.conditioning_mlp(torch.cat([e_i, target_proj], dim=0))
        
        # 计算注意力
        query = self.query_proj(e_i_conditioned)
        keys = self.key_proj(e_j_neighbors)
        values = self.value_proj(e_j_neighbors)
        
        # 计算注意力分数
        if has_batch_dim:
            # [batch_size, node_dim] @ [batch_size, node_dim, N] -> [batch_size, N]
            scores = torch.bmm(query.unsqueeze(1), keys.transpose(1, 2)).squeeze(1)
        else:
            # [node_dim] @ [N, node_dim]^T -> [N]
            scores = torch.matmul(query, keys.t())
        
        # 应用温度缩放
        scores = scores / self.temperature
        
        # 添加探索偏置（仅训练时）
        if training:
            scores = scores + self.exploration_bias
        
        # 应用掩码（避免重复访问节点）
        if prev_visited is not None:
            # 对已访问节点设置负无穷，这样softmax后概率接近0
            # 使用 -1e9 而不是 -inf 以避免 nan
            mask = prev_visited.float() * -1e9
            scores = scores + mask
        
        # 防止数值不稳定
        scores = torch.clamp(scores, min=-1e9, max=1e9)
        
        # 计算注意力权重
        attention_weights = F.softmax(scores, dim=-1)
        
        # 再次检查并修复 NaN (如果 scores 全为 -inf 或类似情况)
        if torch.isnan(attention_weights).any():
            # 如果出现 NaN，回退到均匀分布
            if has_batch_dim:
                attention_weights = torch.ones_like(scores) / scores.size(1)
            else:
                attention_weights = torch.ones_like(scores) / scores.size(0)
            
            # 仅保留未访问的节点 (如果可能)
            if prev_visited is not None:
                # 重新应用掩码逻辑 (简单的 0/1)
                valid_mask = 1.0 - prev_visited.float()
                if valid_mask.sum() > 0:
                    attention_weights = attention_weights * valid_mask
                    attention_weights = attention_weights / attention_weights.sum(dim=-1, keepdim=True)
        
        # 关系预测
        relation_logits = self._predict_relations(e_i, e_j_neighbors, target_proj)
        
        return attention_weights, relation_logits
    
    def _predict_relations(self, 
                          e_i: torch.Tensor, 
                          e_j_neighbors: torch.Tensor, 
                          target_proj: torch.Tensor
                          ) -> torch.Tensor:
        """
        预测边的关系类型
        
        Args:
            e_i (torch.Tensor): 当前节点表征
            e_j_neighbors (torch.Tensor): 邻居节点表征
            target_proj (torch.Tensor): 目标投影特征
            
        Returns:
            torch.Tensor: 关系预测logits
        """
        has_batch_dim = e_i.dim() == 2
        
        if has_batch_dim:
            batch_size, num_neighbors, _ = e_j_neighbors.shape
            
            # 扩展e_i和target_proj以匹配邻居数量
            e_i_expanded = e_i.unsqueeze(1).expand(batch_size, num_neighbors, self.node_dim)
            target_expanded = target_proj.unsqueeze(1).expand(batch_size, num_neighbors, self.node_dim)
        else:
            num_neighbors, _ = e_j_neighbors.shape
            
            # 扩展e_i和target_proj以匹配邻居数量
            e_i_expanded = e_i.unsqueeze(0).expand(num_neighbors, self.node_dim)
            target_expanded = target_proj.unsqueeze(0).expand(num_neighbors, self.node_dim)
        
        # 拼接特征
        combined_features = torch.cat([e_i_expanded, e_j_neighbors, target_expanded], dim=-1)
        
        # 预测关系类型
        relation_logits = self.relation_head(combined_features)
        
        return relation_logits
    
    def get_top_k_neighbors(self, 
                          attention_weights: torch.Tensor, 
                          k: int = 3
                          ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        获取注意力权重最高的k个邻居
        
        Args:
            attention_weights (torch.Tensor): 注意力权重 [batch_size, N] 或 [N]
            k (int): 要获取的邻居数量
            
        Returns:
            Tuple[torch.Tensor, torch.Tensor]: 
                - 前k个邻居的索引
                - 前k个邻居的权重
        """
        has_batch_dim = attention_weights.dim() == 2
        
        if has_batch_dim:
            # 批量处理
            topk_values, topk_indices = torch.topk(attention_weights, k=k, dim=1)
        else:
            # 单个样本
            topk_values, topk_indices = torch.topk(attention_weights, k=k, dim=0)
        
        return topk_indices, topk_values
    
    def sample_next_node(self, 
                        attention_weights: torch.Tensor,
                        training: bool = True
                        ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        采样下一个节点
        
        Args:
            attention_weights (torch.Tensor): 注意力权重 [batch_size, N] 或 [N]
            training (bool): 是否为训练模式（训练时采样，推理时贪婪选择）
            
        Returns:
            Tuple[torch.Tensor, torch.Tensor]: 
                - 采样的节点索引
                - 对应的注意力权重
        """
        has_batch_dim = attention_weights.dim() == 2
        
        if training:
            # 训练时使用多项式采样
            if has_batch_dim:
                # 批量采样
                batch_size, num_neighbors = attention_weights.shape
                
                # 创建类别分布
                distribution = torch.distributions.Categorical(probs=attention_weights)
                sampled_indices = distribution.sample()  # [batch_size]
                
                # 获取对应的权重
                sampled_weights = torch.gather(attention_weights, 1, sampled_indices.unsqueeze(1)).squeeze(1)
            else:
                # 单个样本采样
                distribution = torch.distributions.Categorical(probs=attention_weights)
                sampled_indices = distribution.sample()  # 标量
                sampled_weights = attention_weights[sampled_indices]
        else:
            # 推理时使用贪婪选择
            if has_batch_dim:
                sampled_indices = torch.argmax(attention_weights, dim=1)
                sampled_weights = torch.gather(attention_weights, 1, sampled_indices.unsqueeze(1)).squeeze(1)
            else:
                sampled_indices = torch.argmax(attention_weights)
                sampled_weights = attention_weights[sampled_indices]
        
        return sampled_indices, sampled_weights
