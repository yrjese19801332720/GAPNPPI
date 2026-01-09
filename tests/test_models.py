import pytest
import torch
import torch.nn as nn
from unittest.mock import patch, MagicMock
from models.esm_encoder import ESMEncoder
from models.gnn_ppi import GNN_PPI
from models.attention_mechanism import TargetConditionalAttention
from models.cot_generator import COTGenerator
from models.node_representations import NodeRepresentationExtractor

@pytest.fixture
def mock_protein_sequences():
    """创建模拟蛋白质序列的fixture"""
    return {
        "protein1": "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
        "protein2": "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
        "protein3": "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG"
    }

@pytest.fixture
def mock_gnn_input():
    """创建模拟GNN输入的fixture"""
    # 创建模拟的节点特征和邻接矩阵
    num_nodes = 10
    node_embeddings = torch.randn(num_nodes, 1280)  # ESM-2 650M的输出维度
    adjacency_matrix = torch.randint(0, 2, (num_nodes, num_nodes))  # 二进制邻接矩阵
    
    # 创建目标节点（用于目标条件化注意力）
    target_node_idx = torch.tensor([0])  # 第一个节点作为目标
    
    return node_embeddings, adjacency_matrix, target_node_idx

class TestESMEncoder:
    """测试ESMEncoder类"""
    
    @patch('models.esm_encoder.esm2_t6_8M_UR50D')
    @patch('models.esm_encoder.AutoTokenizer.from_pretrained')
    def test_encoder_initialization(self, mock_tokenizer, mock_esm_model):
        """测试编码器初始化"""
        # 设置mock返回值
        mock_model_instance = MagicMock()
        mock_esm_model.return_value = mock_model_instance
        
        mock_tokenizer_instance = MagicMock()
        mock_tokenizer.return_value = mock_tokenizer_instance
        
        # 创建编码器
        encoder = ESMEncoder(model_name="esm2_t6_8M_UR50D", device="cpu")
        
        assert encoder.model_name == "esm2_t6_8M_UR50D"
        assert encoder.device == "cpu"
        mock_esm_model.assert_called_once_with()
        mock_tokenizer.assert_called_once_with("esm2_t6_8M_UR50D")
    
    @patch('models.esm_encoder.esm2_t6_8M_UR50D')
    @patch('models.esm_encoder.AutoTokenizer.from_pretrained')
    def test_encode_proteins(self, mock_tokenizer, mock_esm_model, mock_protein_sequences):
        """测试蛋白质编码"""
        # 设置mock返回值
        mock_model_instance = MagicMock()
        # 模拟ESM模型的输出
        mock_model_instance.return_value = {
            "mean_representations": {0: torch.randn(3, 320)}  # 3个蛋白质，每个320维（ESM2_t6_8M的输出维度）
        }
        mock_esm_model.return_value = mock_model_instance
        
        mock_tokenizer_instance = MagicMock()
        mock_tokenizer_instance.return_value = {
            "input_ids": torch.randint(0, 1000, (3, 100)),
            "attention_mask": torch.ones(3, 100)
        }
        mock_tokenizer.return_value = mock_tokenizer_instance
        
        # 创建编码器并编码
        encoder = ESMEncoder(model_name="esm2_t6_8M_UR50D", device="cpu")
        results = encoder.encode_proteins(mock_protein_sequences)
        
        assert len(results) == 3
        for protein_id, embedding in results.items():
            assert protein_id in mock_protein_sequences
            assert isinstance(embedding, torch.Tensor)
            assert embedding.shape == (320,)

class TestNodeRepresentationExtractor:
    """测试NodeRepresentationExtractor类"""
    
    def test_extractor_initialization(self):
        """测试提取器初始化"""
        extractor = NodeRepresentationExtractor(
            feature_dim=1280,
            hidden_dim=512,
            output_dim=256,
            dropout=0.1,
            num_layers=3
        )
        
        assert extractor.feature_dim == 1280
        assert extractor.hidden_dim == 512
        assert extractor.output_dim == 256
    
    def test_forward_pass(self):
        """测试前向传播"""
        extractor = NodeRepresentationExtractor(
            feature_dim=1280,
            hidden_dim=512,
            output_dim=256,
            dropout=0.0,  # 设置dropout为0以便测试
            num_layers=2
        )
        
        # 创建输入
        node_features = torch.randn(10, 1280)  # 10个节点，每个1280维特征
        
        # 前向传播
        output = extractor(node_features)
        
        assert output.shape == (10, 256)
        assert torch.is_tensor(output)

class TestTargetConditionalAttention:
    """测试TargetConditionalAttention类"""
    
    def test_attention_initialization(self):
        """测试注意力机制初始化"""
        attention = TargetConditionalAttention(
            num_heads=8,
            hidden_dim=256,
            dropout=0.1,
            num_layers=2
        )
        
        assert attention.num_heads == 8
        assert attention.hidden_dim == 256
    
    def test_forward_pass(self):
        """测试前向传播"""
        attention = TargetConditionalAttention(
            num_heads=8,
            hidden_dim=256,
            dropout=0.0,  # 设置dropout为0以便测试
            num_layers=1
        )
        
        # 创建输入
        query = torch.randn(10, 256)  # 查询（10个节点，每个256维）
        key = torch.randn(10, 256)    # 键
        value = torch.randn(10, 256)  # 值
        target = torch.randn(1, 256)   # 目标节点（用于条件化）
        
        # 前向传播
        output = attention(query, key, value, target)
        
        assert output.shape == (10, 256)
        assert torch.is_tensor(output)

class TestGNN_PPI:
    """测试GNN_PPI类"""
    
    def test_model_initialization(self):
        """测试模型初始化"""
        model = GNN_PPI(
            node_feature_dim=1280,
            hidden_dim=256,
            num_relations=12
        )
        
        assert hasattr(model, 'node_representation')
        assert hasattr(model, 'target_attention')
        assert hasattr(model, 'graph_attention')
        assert hasattr(model, 'similarity_matcher')
        assert hasattr(model, 'relation_head')
    
    def test_forward_pass(self, mock_gnn_input):
        """测试前向传播"""
        node_embeddings, adjacency_matrix, target_node_idx = mock_gnn_input
        
        model = GNN_PPI(
            node_feature_dim=1280,
            hidden_dim=256,
            num_relations=12
        )
        
        # 前向传播
        relation_logits = model(node_embeddings, adjacency_matrix, target_node_idx)
        
        assert relation_logits.shape == (1, 12)  # 1个目标节点，12个关系类型
        assert torch.is_tensor(relation_logits)

class TestCOTGenerator:
    """测试COTGenerator类"""
    
    @patch('models.cot_generator.AutoModelForCausalLM.from_pretrained')
    @patch('models.cot_generator.AutoTokenizer.from_pretrained')
    def test_generator_initialization(self, mock_tokenizer, mock_llm_model):
        """测试生成器初始化"""
        # 设置mock返回值
        mock_model_instance = MagicMock()
        mock_llm_model.return_value = mock_model_instance
        
        mock_tokenizer_instance = MagicMock()
        mock_tokenizer.return_value = mock_tokenizer_instance
        
        # 创建生成器
        generator = COTGenerator(model_name="gpt2", device="cpu")
        
        assert generator.model_name == "gpt2"
        assert generator.device == "cpu"
    
    @patch('models.cot_generator.AutoModelForCausalLM.from_pretrained')
    @patch('models.cot_generator.AutoTokenizer.from_pretrained')
    def test_generate_cot(self, mock_tokenizer, mock_llm_model):
        """测试COT生成"""
        # 设置mock返回值
        mock_model_instance = MagicMock()
        mock_llm_model.return_value = mock_model_instance
        
        mock_tokenizer_instance = MagicMock()
        mock_tokenizer_instance.return_value = {
            "input_ids": torch.randint(0, 1000, (1, 50)),
            "attention_mask": torch.ones(1, 50)
        }
        mock_tokenizer.return_value = mock_tokenizer_instance
        
        # 模拟模型生成输出
        mock_model_instance.generate.return_value = torch.randint(0, 1000, (1, 100))
        mock_tokenizer_instance.decode.return_value = "生成的思维链解释..."
        
        # 创建生成器并生成COT
        generator = COTGenerator(model_name="gpt2", device="cpu")
        cot_explanation = generator.generate_cot("protein1", "protein2", "相互作用类型")
        
        assert isinstance(cot_explanation, str)
        assert len(cot_explanation) > 0

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
