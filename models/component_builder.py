import logging
from typing import Dict, Any, Optional, Tuple

from graph.builder import PPIGraphBuilder
from models.node_representations import NodeRepresentation, NeighborRepresentation
from models.attention_mechanism import TargetConditionedAttention
from models.rnn_encoder import PathRNNEncoder
from models.gnn_ppi import GNN_PPI
from models.cot_generator import ExploratoryCOTGenerator
from llm.prompt_designer import PromptDesigner
from llm.wrapper import LLMWrapper

logger = logging.getLogger(__name__)


class ComponentBuilder:
    """组件构建器，封装模型组件的公共构建逻辑"""
    
    @staticmethod
    def build_graph_builder(config: Dict[str, Any]) -> PPIGraphBuilder:
        """
        构建图构建器
        
        Args:
            config (Dict[str, Any]): 配置字典
            
        Returns:
            PPIGraphBuilder: 图构建器实例
        """
        # 尝试从不同位置获取图构建配置
        graph_config = config.get('graph', {})
        preprocessing_config = config.get('preprocessing', {}).get('graph', {})
        model_config = config.get('model', {})
        gnn_config = config.get('gnn_ppi', {}).get('node_representation', {})
        
        # 确定参数，优先级：graph > preprocessing > model/gnn > default
        use_blast = graph_config.get('use_blast', preprocessing_config.get('use_blast', False))
        num_neighbors = graph_config.get('num_neighbors', preprocessing_config.get('num_neighbors', 8))
        max_path_length = graph_config.get('max_path_length', preprocessing_config.get('max_path_length', 10))
        
        esm_dim = graph_config.get('esm_dim', gnn_config.get('feature_dim', 320))
        edge_dim = graph_config.get('edge_dim', model_config.get('num_edge_features', 64))
        
        graph_builder = PPIGraphBuilder(
            esm_dim=esm_dim,
            edge_dim=edge_dim,
            data_dir=config.get('dataset', {}).get('data_dir'),
            use_blast=use_blast,
            num_neighbors=num_neighbors,
            max_path_length=max_path_length,
            # 传递额外的BLAST参数
            blast_evalue=graph_config.get('blast_evalue', preprocessing_config.get('blast_evalue', 1e-5)),
            blast_num_alignments=graph_config.get('blast_num_alignments', preprocessing_config.get('blast_num_alignments', 10))
        )
        logger.info(f"图构建器已构建完成 (use_blast={use_blast}, esm_dim={esm_dim}, edge_dim={edge_dim})")
        return graph_builder
    
    @staticmethod
    def build_cot_generator(config: Dict[str, Any], device: str = 'cpu') -> ExploratoryCOTGenerator:
        """
        构建COT生成器
        
        Args:
            config (Dict[str, Any]): 配置字典
            device (str): 设备类型
            
        Returns:
            ExploratoryCOTGenerator: COT生成器实例
        """
        # Parse configuration from gnn_ppi section or fallback to model section
        gnn_config = config.get('gnn_ppi', {})
        node_rep_config = gnn_config.get('node_representation', {})
        graph_attn_config = gnn_config.get('graph_attention', {})
        relation_head_config = gnn_config.get('relation_head', {})
        legacy_model_config = config.get('model', {})
        
        # Extract parameters with priority: gnn_ppi > model > default
        embedding_dim = node_rep_config.get('output_dim', legacy_model_config.get('embedding_dim', 256))
        hidden_dim = node_rep_config.get('hidden_dim', legacy_model_config.get('hidden_dim', 128))
        rnn_history_dim = legacy_model_config.get('rnn_history_dim', 128)
        
        # 构建节点表征
        node_representation = NodeRepresentation(
            esm_dim=node_rep_config.get('feature_dim', node_rep_config.get('esm_dim', legacy_model_config.get('num_node_features', 1280))),
            rnn_dim=rnn_history_dim,
            node_dim=embedding_dim,
            hidden_dim=hidden_dim,
            dropout=node_rep_config.get('dropout', 0.2)
        )
        
        # 构建邻居表征
        neighbor_representation = NeighborRepresentation(
            neighbor_dim=node_rep_config.get('feature_dim', node_rep_config.get('esm_dim', legacy_model_config.get('num_node_features', 1280))),
            edge_dim=legacy_model_config.get('num_edge_features', 64),
            node_dim=embedding_dim,
            hidden_dim=hidden_dim,
            dropout=node_rep_config.get('dropout', 0.2)
        )

        # 构建注意力机制 (SHS27k 默认为 7 种 PPI 关系)
        attention_mechanism = TargetConditionedAttention(
            node_dim=embedding_dim,
            esm_dim=node_rep_config.get('feature_dim', node_rep_config.get('esm_dim', legacy_model_config.get('num_node_features', 1280))),
            hidden_dim=hidden_dim,
            num_relations=legacy_model_config.get('num_edge_relations', 7)
        )
        
        # 构建RNN编码器
        rnn_encoder = PathRNNEncoder(
            node_dim=embedding_dim,
            edge_dim=legacy_model_config.get('num_edge_features', 64),
            rnn_dim=legacy_model_config.get('rnn_hidden_dim', 128),
            rnn_type=legacy_model_config.get('rnn_type', 'lstm'),
            bidirectional=legacy_model_config.get('bidirectional', False)
        )
        
        # 构建GNN模型
        gnn_model = GNN_PPI(
            in_channels=node_rep_config.get('feature_dim', legacy_model_config.get('num_node_features', 256)),
            hidden_channels=graph_attn_config.get('hidden_dim', legacy_model_config.get('gnn_hidden_channels', 128)),
            out_channels=embedding_dim,
            num_edge_features=legacy_model_config.get('num_edge_features', 64),
            num_layers=graph_attn_config.get('num_layers', legacy_model_config.get('gnn_layers', 2)),
            num_heads=graph_attn_config.get('num_heads', legacy_model_config.get('num_heads', 4)),
            dropout=graph_attn_config.get('dropout', legacy_model_config.get('dropout', 0.2)),
            gnn_type=legacy_model_config.get('gnn_type', 'gat')
        )
        
        # 构建COT生成器
        cot_generator = ExploratoryCOTGenerator(
            node_representation=node_representation,
            neighbor_representation=neighbor_representation,
            attention_mechanism=attention_mechanism,
            rnn_encoder=rnn_encoder,
            gnn_model=gnn_model,
            max_steps=config.get('max_steps', 5),
            beam_size=config.get('beam_size', 3),
            device=device
        )
        
        # 移动到设备
        cot_generator = cot_generator.to(device)
        
        logger.info("COT生成器已构建完成")
        return cot_generator
    
    @staticmethod
    def build_llm_components(config: Dict[str, Any], device: Optional[str] = None) -> Tuple[PromptDesigner, LLMWrapper]:
        """
        构建LLM组件
        
        Args:
            config (Dict[str, Any]): 配置字典
            device (Optional[str]): 指定设备，如果为None则自动选择
            
        Returns:
            Tuple[PromptDesigner, LLMWrapper]: 提示设计器和LLM封装器实例
        """
        llm_config = config.get('llm', {})
        legacy_model_config = config.get('model', {})
        
        # 构建提示设计器
        prompt_designer = PromptDesigner()
        
        # 构建LLM封装器
        lora_config = llm_config.get('lora', {})
        quant_config = llm_config.get('quantization', {})
        
        # 优先使用llm配置中的num_relations，否则回退到通用model配置
        num_relations = llm_config.get('num_relations', legacy_model_config.get('num_relations', 7))
        
        # 自动选择可用设备
        import torch
        if device:
            llm_device = device
        else:
            llm_device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
            
        llm_wrapper = LLMWrapper(
            model_name=llm_config.get('model_name', 'meta-llama/Meta-Llama-3-8B-Instruct'),
            num_relations=num_relations,
            use_lora=lora_config.get('use_lora', True),
            load_in_8bit=quant_config.get('load_in_8bit', True),
            lora_r=lora_config.get('r', 16), # Llama-3 建议增加秩
            lora_alpha=lora_config.get('lora_alpha', 32),
            lora_dropout=lora_config.get('lora_dropout', 0.05),
            device=llm_device,
            target_modules=lora_config.get('target_modules', ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        )
        
        logger.info("LLM组件已构建完成")
        return prompt_designer, llm_wrapper
