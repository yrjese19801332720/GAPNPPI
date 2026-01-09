import torch
import torch.nn as nn
import esm
from pathlib import Path
import logging
import json
from typing import List, Dict

logger = logging.getLogger(__name__)


class ESMEncoder(nn.Module):
    """ESM蛋白质序列编码器"""
    
    def __init__(self, model_name="esm2_t6_8M_UR50D", layer=-1, device="cuda", cache_dir=None):
        """
        初始化ESMEncoder
        
        Args:
            model_name (str): ESM模型名称
            layer (int): 使用的模型层索引，-1表示使用最后一层
            device (str or torch.device): 模型运行设备
            cache_dir (str or Path, optional): 嵌入缓存目录路径
        """
        super().__init__()
        
        self.model_name = model_name
        self.layer = layer
        self.device = torch.device(device)
        self.cache_dir = Path(cache_dir) if cache_dir else Path("~") / ".cache" / "esm_embeddings"
        
        # 创建缓存目录
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # 加载ESM模型
        self.model, self.alphabet = self._load_esm_model()
        self.batch_converter = self.alphabet.get_batch_converter()
        
        # 如果 layer 是 -1，将其更新为实际的最后一层索引
        if self.layer == -1:
            self.layer = self.model.num_layers
        
        # 将模型移动到指定设备
        self.model = self.model.to(self.device)
        self.model.eval()  # 设置为评估模式
        
        # 获取嵌入维度
        self.embedding_dim = self.model.embed_dim
        logger.info(f"ESM模型 {self.model_name} 成功加载并移动到设备 {self.device}")
        logger.info(f"ESM编码器初始化完成，嵌入维度: {self.embedding_dim}")
    
    def _load_esm_model(self):
        """
        加载ESM模型
        
        Returns:
            tuple: (模型, 字母表)
        """
        logger.info(f"正在加载ESM模型: {self.model_name}")
        
        # 处理模型名称 (移除 'facebook/' 前缀)
        model_name = self.model_name.split('/')[-1]
        
        try:
            # 加载预训练的ESM模型
            if model_name == "esm2_t6_8M_UR50D":
                model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
            elif model_name == "esm2_t12_35M_UR50D":
                model, alphabet = esm.pretrained.esm2_t12_35M_UR50D()
            elif model_name == "esm2_t30_150M_UR50D":
                model, alphabet = esm.pretrained.esm2_t30_150M_UR50D()
            elif model_name == "esm2_t33_650M_UR50D":
                model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
            elif model_name == "esm2_t36_3B_UR50D":
                model, alphabet = esm.pretrained.esm2_t36_3B_UR50D()
            elif model_name == "esm2_t48_15B_UR50D":
                model, alphabet = esm.pretrained.esm2_t48_15B_UR50D()
            else:
                logger.warning(f"未知的ESM模型名称: {model_name}，默认加载 esm2_t6_8M_UR50D")
                model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
            
            logger.info(f"成功加载ESM模型: {model_name}")
            return model, alphabet
        except Exception as e:
            logger.error(f"加载ESM模型失败: {e}")
            raise RuntimeError(f"加载ESM模型 {self.model_name} 失败")
    
    def _get_sequence_hash(self, sequence):
        """
        获取序列的哈希值，用于缓存
        
        Args:
            sequence (str): 蛋白质序列
            
        Returns:
            str: 序列的哈希值
        """
        import hashlib
        return hashlib.sha256(sequence.encode()).hexdigest()
    
    def _get_cache_path(self, sequence):
        """
        获取缓存文件路径
        
        Args:
            sequence (str): 蛋白质序列
            
        Returns:
            Path: 缓存文件路径
        """
        seq_hash = self._get_sequence_hash(sequence)
        safe_model_name = self.model_name.replace("/", "_").replace("\\", "_")
        return self.cache_dir / f"{safe_model_name}_layer{self.layer}_{seq_hash}.json"
    
    def _load_from_cache(self, sequence):
        """
        从缓存加载嵌入
        
        Args:
            sequence (str): 蛋白质序列
            
        Returns:
            torch.Tensor or None: 如果缓存存在返回嵌入向量，否则返回None
        """
        cache_path = self._get_cache_path(sequence)
        
        if cache_path.exists():
            try:
                with open(cache_path, 'r') as f:
                    embedding_data = json.load(f)
                
                embedding = torch.tensor(embedding_data["embedding"]).to(self.device)
                logger.debug(f"从缓存加载嵌入: {cache_path}")
                return embedding
            except (json.JSONDecodeError, IOError, KeyError) as e:
                logger.warning(f"读取缓存失败: {e}")
        
        return None
    
    def _save_to_cache(self, sequence, embedding):
        """
        将嵌入保存到缓存
        
        Args:
            sequence (str): 蛋白质序列
            embedding (torch.Tensor): 嵌入向量
        """
        cache_path = self._get_cache_path(sequence)
        
        try:
            embedding_data = {
                "model_name": self.model_name,
                "layer": self.layer,
                "sequence": sequence,
                "embedding": embedding.cpu().tolist()
            }
            
            with open(cache_path, 'w') as f:
                json.dump(embedding_data, f)
            
            logger.debug(f"嵌入已保存到缓存: {cache_path}")
        except IOError as e:
            logger.warning(f"保存缓存失败: {e}")
    
    def get_embedding(self, sequence):
        """
        获取单个蛋白质序列的嵌入
        
        Args:
            sequence (str): 蛋白质序列
            
        Returns:
            torch.Tensor: 蛋白质序列嵌入向量 (形状: [embedding_dim])
        """
        # 首先检查缓存
        cached_embedding = self._load_from_cache(sequence)
        if cached_embedding is not None:
            return cached_embedding
        
        # 准备输入数据
        data = [("protein", sequence)]
        batch_labels, batch_strs, batch_tokens = self.batch_converter(data)
        batch_tokens = batch_tokens.to(self.device)
        
        # 生成嵌入
        with torch.no_grad():
            results = self.model(
                batch_tokens, 
                repr_layers=[self.layer], 
                return_contacts=False
            )
        
        # 提取嵌入
        token_representations = results["representations"][self.layer]
        
        # 使用CLS标记的嵌入作为序列表示
        sequence_embedding = token_representations[0, 0].to(self.device)
        
        # 保存到缓存
        self._save_to_cache(sequence, sequence_embedding)
        
        return sequence_embedding
    
    def get_batch_embeddings(self, sequences: List[str], batch_size: int = 16) -> List[torch.Tensor]:
        """
        获取批量蛋白质序列的嵌入
        
        Args:
            sequences (List[str]): 蛋白质序列列表
            batch_size (int): 批量大小
            
        Returns:
            List[torch.Tensor]: 蛋白质序列嵌入向量列表
        """
        embeddings = []
        uncached_sequences = []
        uncached_indices = []
        
        # 首先检查缓存，分离出未缓存的序列
        for i, seq in enumerate(sequences):
            cached_embedding = self._load_from_cache(seq)
            if cached_embedding is not None:
                embeddings.append(cached_embedding)
            else:
                uncached_sequences.append((i, seq))
                uncached_indices.append(i)
                embeddings.append(None)  # 占位符
        
        # 如果所有序列都已缓存，直接返回
        if not uncached_sequences:
            return embeddings
        
        # 处理未缓存的序列
        logger.info(f"需要为 {len(uncached_sequences)} 个序列生成嵌入")
        
        # 按批量处理
        for i in range(0, len(uncached_sequences), batch_size):
            batch = uncached_sequences[i:i+batch_size]
            batch_indices = [idx for idx, _ in batch]
            batch_strs = [seq for _, seq in batch]
            
            # 准备输入数据
            data = [(f"protein_{j}", seq) for j, seq in enumerate(batch_strs)]
            batch_labels, batch_strs, batch_tokens = self.batch_converter(data)
            batch_tokens = batch_tokens.to(self.device)
            
            # 生成嵌入
            with torch.no_grad():
                results = self.model(
                    batch_tokens, 
                    repr_layers=[self.layer], 
                    return_contacts=False
                )
            
            # 提取嵌入
            token_representations = results["representations"][self.layer]
            
            # 获取CLS标记的嵌入
            batch_embeddings = [token_representations[j, 0].to(self.device) for j in range(len(batch))]
            
            # 保存到缓存并填充结果列表
            for j, (idx, seq) in enumerate(batch):
                embedding = batch_embeddings[j]
                embeddings[idx] = embedding
                self._save_to_cache(seq, embedding)
        
        return embeddings
    
    def encode_protein_pair(self, sequence_a: str, sequence_b: str) -> Dict[str, torch.Tensor]:
        """
        编码蛋白质对的序列
        
        Args:
            sequence_a (str): 蛋白质A的序列
            sequence_b (str): 蛋白质B的序列
            
        Returns:
            Dict[str, torch.Tensor]: 包含两个蛋白质嵌入的字典
        """
        embedding_a = self.get_embedding(sequence_a)
        embedding_b = self.get_embedding(sequence_b)
        
        return {
            "protein_a": embedding_a,
            "protein_b": embedding_b
        }
    
    def forward(self, sequences: List[str]) -> torch.Tensor:
        """
        前向传播方法（用于批量编码）
        
        Args:
            sequences (List[str]): 蛋白质序列列表
            
        Returns:
            torch.Tensor: 蛋白质序列嵌入矩阵 (形状: [batch_size, embedding_dim])
        """
        embeddings = self.get_batch_embeddings(sequences)
        return torch.stack(embeddings)
