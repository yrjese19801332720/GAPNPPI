import os
from pathlib import Path


class Paths:
    """定义项目中使用的所有路径配置"""
    
    def __init__(self):
        # 项目根目录
        self.ROOT_DIR = Path(__file__).parent.parent.absolute()
        
        # 数据路径
        self.DATA_DIR = Path(os.environ.get("PPI_DATA_DIR", str(self.ROOT_DIR / "data" / "raw")))
        self.PROCESSED_DATA_DIR = Path("/mnt/data/GAPNPPI/data/llapa_shs27k/processed")
        
        # PPI数据集路径 (STRING数据库格式)
        self.STRING_DATA_PATH = self.DATA_DIR / "string_ppi_data.tsv"
        self.TRAIN_DATA_PATH = self.PROCESSED_DATA_DIR / "random_train.tsv"
        self.VAL_DATA_PATH = self.PROCESSED_DATA_DIR / "random_val.tsv"
        self.TEST_DATA_PATH = self.PROCESSED_DATA_DIR / "random_test.tsv"
        
        # 模型保存路径
        self.MODEL_DIR = Path(os.environ.get("PPI_MODEL_DIR", str(self.ROOT_DIR / "models" / "saved")))
        self.ESM_CACHE_DIR = Path(os.environ.get("PPI_ESM_CACHE_DIR", str(self.ROOT_DIR / "models" / "esm_cache")))
        
        # 日志路径
        self.LOG_DIR = Path(os.environ.get("PPI_LOG_DIR", str(self.ROOT_DIR / "logs")))
        
        # BLASTP相关路径
        self.BLAST_DB_PATH = Path(os.environ.get("PPI_BLAST_DB_PATH", str(self.DATA_DIR / "blast_db" / "proteins")))
        self.BLAST_OUTPUT_DIR = Path(os.environ.get("PPI_BLAST_OUTPUT_DIR", str(self.PROCESSED_DATA_DIR / "blast_results")))
        
        # 创建所有目录
        self._create_directories()
    
    def _create_directories(self):
        """创建所有必要的目录"""
        directories = [
            self.DATA_DIR,
            self.PROCESSED_DATA_DIR,
            self.MODEL_DIR,
            self.ESM_CACHE_DIR,
            self.LOG_DIR,
            self.BLAST_DB_PATH.parent,
            self.BLAST_OUTPUT_DIR
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
    
    def get_embedding_cache_path(self, model_name):
        """获取特定ESM模型的嵌入缓存路径"""
        return self.ESM_CACHE_DIR / f"{model_name}_embeddings.json"


# 全局路径实例
paths = Paths()
