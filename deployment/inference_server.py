import os
import sys
import time
import argparse
import logging
import threading
import queue
import json
import numpy as np
import torch
from typing import List, Dict, Any, Tuple

# 添加项目根目录到Python路径
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

from configs.config_manager import ConfigManager
from graph.builder import PPIGraphBuilder
from models.gnn_ppi import GNN_PPI
from llm.wrapper import LLMWrapper
from evaluation.evaluator import PPIEvaluator
from utils.logger import setup_logger

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(project_root, 'logs', 'inference_server.log'))
    ]
)
logger = logging.getLogger('inference_server')

class InferenceRequest:
    """
    推理请求类，用于封装单个推理请求
    """
    def __init__(self, request_id: str, protein_a: str, protein_b: str, request_time: float):
        self.request_id = request_id
        self.protein_a = protein_a
        self.protein_b = protein_b
        self.request_time = request_time
        self.response = None
        self.completion_time = None

class PPIInferenceServer:
    """
    GAP-NPPI模型的推理服务器
    """
    
    def __init__(self, config_path: str, checkpoint_path: str, num_workers: int = 4, batch_size: int = 32):
        """
        初始化推理服务器
        
        Args:
            config_path (str): 配置文件路径
            checkpoint_path (str): 模型检查点路径
            num_workers (int): 工作线程数量
            batch_size (int): 批处理大小
        """
        self.config_path = config_path
        self.checkpoint_path = checkpoint_path
        self.num_workers = num_workers
        self.batch_size = batch_size
        
        # 加载配置
        self.config_manager = ConfigManager()
        # 修复：加载基础配置和用户配置
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
        base_config_path = os.path.join(project_root, 'configs', 'base.yaml')
        base_config = self.config_manager.load_config(base_config_path)
        self.config_manager.merge_config(base_config)
        
        # 加载用户配置
        user_config = self.config_manager.load_config(config_path)
        self.config_manager.merge_config(user_config)
        
        self.config = self.config_manager.config
        
        # 设置设备
        self.device = self.config.get('device', {}).get('device_type', 'cpu')
        if self.device == 'cuda' and not torch.cuda.is_available():
            logger.warning("CUDA不可用，将使用CPU")
            self.device = 'cpu'
            # 更新配置中的设备设置
            if 'device' not in self.config:
                self.config['device'] = {}
            self.config['device']['device_type'] = self.device
        
        # 加载模型和相关组件
        self._load_model()
        
        # 初始化请求队列
        self.request_queue = queue.Queue()
        self.result_queue = queue.Queue()
        
        # 工作线程池
        self.workers = []
        self.is_running = False
        
        # 统计信息
        self.request_counter = 0
        self.total_requests = 0
        self.total_response_time = 0.0
        
        logger.info(f"推理服务器初始化完成，使用设备: {self.device}")
    
    def _load_model(self):
        """
        加载模型和相关组件
        """
        logger.info("开始加载模型...")
        start_time = time.time()
        
        # 加载图构建器
        self.graph_builder = PPIGraphBuilder(
            data_dir=os.path.join(self.config['paths']['data_dir'], 'processed'),
            use_blast=self.config['preprocessing']['graph']['use_blast'],
            num_neighbors=self.config['preprocessing']['graph']['num_neighbors'],
            max_path_length=self.config['preprocessing']['graph']['max_path_length'],
            device=self.device
        )
        
        # 加载GNN_PPI模型
        self.model = GNN_PPI(self.config)
        self.model = self.model.to(self.device)
        
        # 加载检查点
        if os.path.exists(self.checkpoint_path):
            checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            logger.info(f"已加载模型检查点: {self.checkpoint_path}")
        else:
            logger.error(f"模型检查点不存在: {self.checkpoint_path}")
            raise FileNotFoundError(f"模型检查点不存在: {self.checkpoint_path}")
        
        # 设置模型为评估模式
        self.model.eval()
        
        # 加载LLM包装器
        self.llm_wrapper = LLMWrapper(
            model_name=self.config['llm']['model_name'],
            tokenizer_name=self.config['llm']['tokenizer_name'],
            use_lora=self.config['llm']['lora']['use_lora'],
            lora_r=self.config['llm']['lora']['r'],
            lora_alpha=self.config['llm']['lora']['lora_alpha'],
            lora_dropout=self.config['llm']['lora']['lora_dropout'],
            target_modules=self.config['llm']['lora']['target_modules'],
            use_quantization=self.config['llm']['quantization']['use_quantization'],
            bits=self.config['llm']['quantization']['bits'],
            device=self.device
        )
        
        # 初始化评估器
        self.evaluator = PPIEvaluator(self.config)
        
        loading_time = time.time() - start_time
        logger.info(f"模型加载完成，耗时: {loading_time:.2f}秒")
    
    def start(self):
        """
        启动推理服务器
        """
        if self.is_running:
            logger.warning("推理服务器已经在运行中")
            return
        
        self.is_running = True
        
        # 启动工作线程
        for i in range(self.num_workers):
            worker = threading.Thread(target=self._worker_loop, name=f'Worker-{i}')
            worker.daemon = True
            worker.start()
            self.workers.append(worker)
            logger.info(f"已启动工作线程: Worker-{i}")
        
        # 启动结果处理线程
        self.result_processor = threading.Thread(target=self._result_processor_loop, name='ResultProcessor')
        self.result_processor.daemon = True
        self.result_processor.start()
        
        logger.info("推理服务器已启动")
    
    def stop(self):
        """
        停止推理服务器
        """
        if not self.is_running:
            logger.warning("推理服务器已经停止")
            return
        
        logger.info("正在停止推理服务器...")
        self.is_running = False
        
        # 等待所有工作线程完成
        for worker in self.workers:
            worker.join(timeout=5.0)
        
        # 清空队列
        while not self.request_queue.empty():
            self.request_queue.get()
        
        while not self.result_queue.empty():
            self.result_queue.get()
        
        self.workers = []
        logger.info("推理服务器已停止")
    
    def _worker_loop(self):
        """
        工作线程循环，处理推理请求
        """
        while self.is_running:
            try:
                # 从队列获取请求，超时时间为1秒
                request = self.request_queue.get(timeout=1.0)
                
                # 处理请求
                try:
                    self._process_request(request)
                    self.result_queue.put(request)
                except Exception as e:
                    logger.error(f"处理请求 {request.request_id} 时出错: {str(e)}", exc_info=True)
                    request.response = {
                        'status': 'error',
                        'message': str(e),
                        'request_id': request.request_id
                    }
                    request.completion_time = time.time()
                    self.result_queue.put(request)
                finally:
                    self.request_queue.task_done()
            
            except queue.Empty:
                continue
            
            except Exception as e:
                logger.error(f"工作线程出错: {str(e)}", exc_info=True)
    
    def _process_request(self, request: InferenceRequest):
        """
        处理单个推理请求
        
        Args:
            request (InferenceRequest): 推理请求
        """
        start_time = time.time()
        logger.info(f"开始处理请求 {request.request_id}")
        
        try:
            # 构建蛋白质对的图表示
            graph = self.graph_builder.build_graph_for_pair(
                request.protein_a,
                request.protein_b,
                encoder=self.esm_encoder
            )
            
            # 执行推理
            with torch.no_grad():
                result = self.evaluator.evaluate_single_pair(
                    self.model,
                    graph,
                    self.llm_wrapper,
                    request.protein_a,
                    request.protein_b
                )
            
            # 构建响应
            response = {
                'status': 'success',
                'request_id': request.request_id,
                'result': result,
                'processing_time': time.time() - start_time
            }
            
            request.response = response
            request.completion_time = time.time()
            
            # 更新统计信息
            self._update_stats(time.time() - start_time)
            
            logger.info(f"请求 {request.request_id} 处理完成")
            
        except Exception as e:
            logger.error(f"处理请求 {request.request_id} 时发生错误: {str(e)}", exc_info=True)
            raise e
    
    def _result_processor_loop(self):
        """
        结果处理线程循环
        """
        while self.is_running:
            try:
                # 从结果队列获取处理完成的请求
                request = self.result_queue.get(timeout=1.0)
                
                # 这里可以添加结果后续处理逻辑
                # 例如：保存结果到数据库、发送回调等
                
                self.result_queue.task_done()
            
            except queue.Empty:
                continue
            
            except Exception as e:
                logger.error(f"结果处理线程出错: {str(e)}", exc_info=True)
    
    def _update_stats(self, response_time: float):
        """
        更新统计信息
        
        Args:
            response_time (float): 响应时间
        """
        self.total_requests += 1
        self.total_response_time += response_time
    
    def enqueue_request(self, protein_a: str, protein_b: str) -> str:
        """
        将推理请求加入队列
        
        Args:
            protein_a (str): 蛋白质A的序列
            protein_b (str): 蛋白质B的序列
            
        Returns:
            str: 请求ID
        """
        if not self.is_running:
            raise RuntimeError("推理服务器未运行")
        
        # 生成请求ID
        self.request_counter += 1
        request_id = f"req_{self.request_counter}_{int(time.time() * 1000)}"
        
        # 创建请求对象
        request = InferenceRequest(
            request_id=request_id,
            protein_a=protein_a,
            protein_b=protein_b,
            request_time=time.time()
        )
        
        # 加入请求队列
        self.request_queue.put(request)
        
        logger.info(f"请求 {request_id} 已加入队列")
        return request_id
    
    def batch_enqueue_requests(self, pairs: List[Tuple[str, str]]) -> List[str]:
        """
        批量将推理请求加入队列
        
        Args:
            pairs (List[Tuple[str, str]]): 蛋白质对列表
            
        Returns:
            List[str]: 请求ID列表
        """
        if not self.is_running:
            raise RuntimeError("推理服务器未运行")
        
        request_ids = []
        
        for protein_a, protein_b in pairs:
            request_id = self.enqueue_request(protein_a, protein_b)
            request_ids.append(request_id)
        
        return request_ids
    
    def get_status(self) -> Dict[str, Any]:
        """
        获取服务器状态
        
        Returns:
            Dict[str, Any]: 服务器状态信息
        """
        # 计算平均响应时间
        avg_response_time = self.total_response_time / self.total_requests if self.total_requests > 0 else 0.0
        
        return {
            'is_running': self.is_running,
            'device': self.device,
            'model_name': self.config['model']['gnn_ppi']['model_name'],
            'num_workers': self.num_workers,
            'queue_size': self.request_queue.qsize(),
            'total_requests': self.total_requests,
            'average_response_time': avg_response_time,
            'current_requests': self.request_counter
        }
    
    def process_batch(self, pairs: List[Tuple[str, str]]) -> List[Dict[str, Any]]:
        """
        批量处理推理请求
        
        Args:
            pairs (List[Tuple[str, str]]): 蛋白质对列表
            
        Returns:
            List[Dict[str, Any]]: 推理结果列表
        """
        logger.info(f"开始批量处理 {len(pairs)} 个请求")
        start_time = time.time()
        
        results = []
        
        try:
            # 将请求分批次
            for i in range(0, len(pairs), self.batch_size):
                batch_pairs = pairs[i:i+self.batch_size]
                
                # 构建批量图表示
                graphs = []
                for protein_a, protein_b in batch_pairs:
                    graph = self.graph_builder.build_graph_for_pair(protein_a, protein_b)
                    graphs.append(graph)
                
                # 执行批量推理
                with torch.no_grad():
                    batch_results = self.model.batch_forward(graphs)
                
                # 处理结果
                for j, (protein_a, protein_b) in enumerate(batch_pairs):
                    result = {
                        'protein_a': protein_a,
                        'protein_b': protein_b,
                        'prediction': batch_results[j],
                        'confidence': torch.softmax(batch_results[j], dim=-1).tolist()
                    }
                    results.append(result)
            
            logger.info(f"批量处理完成，耗时: {time.time() - start_time:.2f}秒")
            return results
            
        except Exception as e:
            logger.error(f"批量处理出错: {str(e)}", exc_info=True)
            raise e

def start_server():
    """
    启动推理服务器
    """
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="启动GAP-NPPI推理服务器")
    parser.add_argument('--config', type=str, required=True, help="配置文件路径")
    parser.add_argument('--checkpoint', type=str, required=True, help="模型检查点路径")
    parser.add_argument('--workers', type=int, default=4, help="工作线程数量")
    parser.add_argument('--batch-size', type=int, default=32, help="批处理大小")
    args = parser.parse_args()
    
    # 检查配置文件和模型检查点是否存在
    if not os.path.exists(args.config):
        print(f"错误: 配置文件不存在: {args.config}")
        sys.exit(1)
    
    if not os.path.exists(args.checkpoint):
        print(f"错误: 模型检查点不存在: {args.checkpoint}")
        sys.exit(1)
    
    # 初始化并启动推理服务器
    server = PPIInferenceServer(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        num_workers=args.workers,
        batch_size=args.batch_size
    )
    
    try:
        server.start()
        
        # 保持服务器运行
        print("推理服务器已启动，按Ctrl+C停止")
        while True:
            time.sleep(1)
            
    except KeyboardInterrupt:
        print("\n正在停止服务器...")
        server.stop()
        print("服务器已停止")
    
    except Exception as e:
        print(f"服务器启动失败: {str(e)}")
        server.stop()
        sys.exit(1)

if __name__ == "__main__":
    start_server()


