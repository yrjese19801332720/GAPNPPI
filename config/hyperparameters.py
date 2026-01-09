import os
import torch


class Hyperparameters:
    """定义项目的所有超参数配置"""
    
    def __init__(self):
        # 设备配置
        self.DEVICE = torch.device(os.environ.get("PPI_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
        
        # 数据相关
        self.MAX_SEQUENCE_LENGTH = int(os.environ.get("PPI_MAX_SEQ_LENGTH", 1024))
        self.BATCH_SIZE = int(os.environ.get("PPI_BATCH_SIZE", 32))
        self.VALIDATION_SPLIT = float(os.environ.get("PPI_VAL_SPLIT", 0.15))
        self.TEST_SPLIT = float(os.environ.get("PPI_TEST_SPLIT", 0.15))
        
        # ESM模型配置
        self.ESM_MODEL_NAME = os.environ.get("PPI_ESM_MODEL", "esm2_t6_8M_UR50D")
        self.ESM_EMBEDDING_DIM = {
            "esm2_t6_8M_UR50D": 320,
            "esm2_t12_35M_UR50D": 480,
            "esm2_t30_150M_UR50D": 640,
            "esm2_t33_650M_UR50D": 1280,
            "esm2_t36_3B_UR50D": 2560,
            "esm2_t48_15B_UR50D": 5120
        }.get(self.ESM_MODEL_NAME, 320)
        self.ESM_LAYER = int(os.environ.get("PPI_ESM_LAYER", -1))  # -1表示使用最后一层
        self.ESM_BATCH_SIZE = int(os.environ.get("PPI_ESM_BATCH_SIZE", 16))
        
        # 训练配置
        self.NUM_EPOCHS = int(os.environ.get("PPI_NUM_EPOCHS", 50))
        self.LEARNING_RATE = float(os.environ.get("PPI_LEARNING_RATE", 1e-4))
        self.WEIGHT_DECAY = float(os.environ.get("PPI_WEIGHT_DECAY", 1e-5))
        self.EARLY_STOPPING_PATIENCE = int(os.environ.get("PPI_ES_PATIENCE", 10))
        self.LOG_INTERVAL = int(os.environ.get("PPI_LOG_INTERVAL", 100))
        
        # BLASTP配置
        self.BLASTP_TOP_K = int(os.environ.get("PPI_BLASTP_TOP_K", 5))
        self.BLASTP_EVALUE = float(os.environ.get("PPI_BLASTP_EVALUE", 1e-5))
        self.BLASTP_MAX_TARGET_SEQS = int(os.environ.get("PPI_BLASTP_MAX_TARGET", 100))
        
        # 评估配置
        self.METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]


# 全局超参数实例
hparams = Hyperparameters()
