import pytest
import torch
import numpy as np
from training.trainer import PPITrainer
from training.reward_calculator import RewardCalculator
from training.rl_framework import PPORLFramework
from training.callback import TrainingCallback

@pytest.fixture
def mock_model():
    """创建模拟模型的fixture"""
    # 创建一个简单的线性模型作为模拟
    model = torch.nn.Linear(2560, 1)  # 两个蛋白质的特征拼接
    return model

@pytest.fixture
def mock_dataloader():
    """创建模拟数据加载器的fixture"""
    # 创建模拟的蛋白质对特征和标签
    batch_size = 4
    num_batches = 10
    
    # 生成模拟数据
    for _ in range(num_batches):
        # 两个蛋白质的特征，每个1280维，拼接后2560维
        protein_pair_features = torch.randn(batch_size, 2560)
        labels = torch.randint(0, 2, (batch_size, 1), dtype=torch.float32)
        
        yield protein_pair_features, labels

@pytest.fixture
def mock_ppo_data():
    """创建模拟PPO数据的fixture"""
    # 创建模拟的PPO训练数据
    num_steps = 100
    num_envs = 4
    
    # 状态（蛋白质对特征）
    states = torch.randn(num_steps, num_envs, 2560)
    # 动作（路径选择）
    actions = torch.randint(0, 10, (num_steps, num_envs))
    # 奖励
    rewards = torch.randn(num_steps, num_envs)
    # 价值估计
    values = torch.randn(num_steps, num_envs)
    # 对数概率
    log_probs = torch.randn(num_steps, num_envs)
    # 终止标志
    dones = torch.zeros(num_steps, num_envs, dtype=torch.bool)
    
    return states, actions, rewards, values, log_probs, dones

class TestRewardCalculator:
    """测试RewardCalculator类"""
    
    def test_calculator_initialization(self):
        """测试奖励计算器初始化"""
        calculator = RewardCalculator(
            correct_reward=1.0,
            wrong_penalty=-1.0,
            path_length_penalty=-0.1,
            path_diversity_bonus=0.5
        )
        
        assert calculator.correct_reward == 1.0
        assert calculator.wrong_penalty == -1.0
        assert calculator.path_length_penalty == -0.1
        assert calculator.path_diversity_bonus == 0.5
    
    def test_calculate_reward(self):
        """测试奖励计算"""
        calculator = RewardCalculator(
            correct_reward=1.0,
            wrong_penalty=-1.0,
            path_length_penalty=-0.1,
            path_diversity_bonus=0.5
        )
        
        # 测试正确预测的情况
        reward1 = calculator.calculate_reward(
            predicted=1, 
            actual=1, 
            path_length=3, 
            path_diversity=2
        )
        expected1 = 1.0 + (-0.1 * 3) + (0.5 * 2)
        assert reward1 == expected1
        
        # 测试错误预测的情况
        reward2 = calculator.calculate_reward(
            predicted=1, 
            actual=0, 
            path_length=5, 
            path_diversity=1
        )
        expected2 = -1.0 + (-0.1 * 5) + (0.5 * 1)
        assert reward2 == expected2

class TestPPORLFramework:
    """测试PPORLFramework类"""
    
    def test_framework_initialization(self, mock_model):
        """测试PPO框架初始化"""
        framework = PPORLFramework(
            model=mock_model,
            clip_ratio=0.2,
            vf_coef=0.5,
            ent_coef=0.01,
            lr=1e-4,
            max_grad_norm=0.5
        )
        
        assert framework.clip_ratio == 0.2
        assert framework.vf_coef == 0.5
        assert framework.ent_coef == 0.01
        assert isinstance(framework.optimizer, torch.optim.Adam)
    
    def test_ppo_update(self, mock_model, mock_ppo_data):
        """测试PPO更新"""
        framework = PPORLFramework(
            model=mock_model,
            clip_ratio=0.2,
            vf_coef=0.5,
            ent_coef=0.01,
            lr=1e-4,
            max_grad_norm=0.5
        )
        
        states, actions, rewards, values, log_probs, dones = mock_ppo_data
        
        # 计算优势函数和回报
        advantages = torch.randn_like(rewards)
        returns = torch.randn_like(rewards)
        
        # 测试PPO更新
        loss_dict = framework.update(
            states=states, 
            actions=actions, 
            old_log_probs=log_probs, 
            advantages=advantages, 
            returns=returns
        )
        
        # 验证损失字典包含必要的键
        assert "policy_loss" in loss_dict
        assert "value_loss" in loss_dict
        assert "entropy_loss" in loss_dict
        assert "total_loss" in loss_dict

class TestTrainingCallback:
    """测试TrainingCallback类"""
    
    def test_callback_initialization(self):
        """测试回调初始化"""
        callback = TrainingCallback(
            checkpoint_path="checkpoints/model.pt",
            log_interval=10,
            save_interval=50
        )
        
        assert callback.checkpoint_path == "checkpoints/model.pt"
        assert callback.log_interval == 10
        assert callback.save_interval == 50

class TestPPITrainer:
    """测试PPITrainer类"""
    
    def test_trainer_initialization(self, mock_model):
        """测试训练器初始化"""
        optimizer = torch.optim.Adam(mock_model.parameters(), lr=1e-4)
        criterion = torch.nn.BCEWithLogitsLoss()
        
        trainer = PPITrainer(
            model=mock_model,
            optimizer=optimizer,
            criterion=criterion,
            device="cpu"
        )
        
        assert trainer.model == mock_model
        assert trainer.optimizer == optimizer
        assert trainer.criterion == criterion
        assert trainer.device == "cpu"
    
    def test_train_step(self, mock_model, mock_dataloader):
        """测试训练步骤"""
        optimizer = torch.optim.Adam(mock_model.parameters(), lr=1e-4)
        criterion = torch.nn.BCEWithLogitsLoss()
        
        trainer = PPITrainer(
            model=mock_model,
            optimizer=optimizer,
            criterion=criterion,
            device="cpu"
        )
        
        # 测试单个训练步骤
        for protein_pair_features, labels in mock_dataloader:
            loss, accuracy = trainer.train_step(protein_pair_features, labels)
            
            assert isinstance(loss, float)
            assert isinstance(accuracy, float)
            assert 0.0 <= accuracy <= 1.0
            break  # 只测试一个批次
    
    def test_evaluate(self, mock_model, mock_dataloader):
        """测试评估功能"""
        optimizer = torch.optim.Adam(mock_model.parameters(), lr=1e-4)
        criterion = torch.nn.BCEWithLogitsLoss()
        
        trainer = PPITrainer(
            model=mock_model,
            optimizer=optimizer,
            criterion=criterion,
            device="cpu"
        )
        
        # 测试评估
        metrics = trainer.evaluate(mock_dataloader)
        
        # 验证指标包含必要的键
        assert "loss" in metrics
        assert "accuracy" in metrics
        assert "precision" in metrics
        assert "recall" in metrics
        assert "f1" in metrics

if __name__ == "__main__":
    pytest.main([__file__, "-v"])

