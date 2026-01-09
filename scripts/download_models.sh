#!/bin/bash

# 设置脚本选项
set -euo pipefail

# 项目根目录
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && cd .. && pwd)"

# 配置
MODEL_DIR="${PROJECT_ROOT}/models"
LOG_FILE="${PROJECT_ROOT}/logs/download_models.log"

# 日志函数
log() {
    local level="${1:-INFO}"
    local message="${2}"
    local timestamp="$(date +"%Y-%m-%d %H:%M:%S")"
    echo "[${timestamp}] ${level}: ${message}" | tee -a "${LOG_FILE}"
}

log "INFO" "开始模型下载流程..."
log "INFO" "项目根目录: ${PROJECT_ROOT}"
log "INFO" "模型目录: ${MODEL_DIR}"

# 创建目录结构
log "INFO" "创建模型目录..."
mkdir -p "${MODEL_DIR}/esm" "${MODEL_DIR}/llm" "${MODEL_DIR}/gnn_ppi" "${PROJECT_ROOT}/logs"

# 检查wget或curl是否可用
if command -v wget > /dev/null 2>&1; then
    DOWNLOADER="wget -q --show-progress"
elif command -v curl > /dev/null 2>&1; then
    DOWNLOADER="curl -O -#"
else
    log "ERROR" "未找到wget或curl，请安装其中一个工具"
    exit 1
fi

# 下载ESM模型
log "INFO" "下载ESM模型..."
cd "${MODEL_DIR}/esm"

# ESM-2模型
log "INFO" "下载ESM-2 650M模型..."
${DOWNLOADER} "https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t33_650M_UR50D.pt"
${DOWNLOADER} "https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t33_650M_UR50D-contact-regression.pt"
${DOWNLOADER} "https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t33_650M_UR50D.torchci.json"

# ESM-2 3B模型 (可选)
if [ "${1:-}" = "--large" ]; then
    log "INFO" "下载ESM-2 3B模型..."
    ${DOWNLOADER} "https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t48_15B_UR50D.pt"
    ${DOWNLOADER} "https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t48_15B_UR50D-contact-regression.pt"
fi

# 下载BLAST数据库
log "INFO" "下载BLAST数据库..."
cd "${MODEL_DIR}"
mkdir -p blast
cd blast

log "INFO" "下载BLAST nr数据库..."
${DOWNLOADER} "https://ftp.ncbi.nlm.nih.gov/blast/db/nr.00.tar.gz"
${DOWNLOADER} "https://ftp.ncbi.nlm.nih.gov/blast/db/nr.01.tar.gz"
${DOWNLOADER} "https://ftp.ncbi.nlm.nih.gov/blast/db/nr.02.tar.gz"

log "INFO" "解压缩BLAST数据库..."
for file in *.tar.gz; do
    if [ -f "${file}" ]; then
        log "INFO" "解压缩: ${file}"
        tar -xzf "${file}"
    fi
done

# 下载LLM模型
log "INFO" "下载LLM模型..."
cd "${MODEL_DIR}/llm"

# 使用Hugging Face API下载模型
log "INFO" "使用Hugging Face API下载模型..."
python - << 'EOF'
import os
# 设置 Hugging Face 镜像
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from transformers import AutoModel, AutoTokenizer

model_dir = "${MODEL_DIR}/llm"

# 下载Llama-2-7B-chat模型（需要访问权限）
try:
    print("尝试下载Llama-2-7B-chat模型...")
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7B-chat-hf")
    model = AutoModel.from_pretrained("meta-llama/Llama-2-7B-chat-hf")
    tokenizer.save_pretrained(os.path.join(model_dir, "llama-2-7b-chat"))
    model.save_pretrained(os.path.join(model_dir, "llama-2-7b-chat"))
    print("Llama-2-7B-chat模型下载完成")
except Exception as e:
    print(f"Llama-2模型下载失败: {e}")
    print("请确保您有Llama-2模型的访问权限")

# 下载BioBERT模型（公共可用）
try:
    print("\n下载BioBERT模型...")
    tokenizer = AutoTokenizer.from_pretrained("dmis-lab/biobert-base-cased-v1.1")
    model = AutoModel.from_pretrained("dmis-lab/biobert-base-cased-v1.1")
    tokenizer.save_pretrained(os.path.join(model_dir, "biobert-base-cased-v1.1"))
    model.save_pretrained(os.path.join(model_dir, "biobert-base-cased-v1.1"))
    print("BioBERT模型下载完成")
except Exception as e:
    print(f"BioBERT模型下载失败: {e}")
EOF

# 下载预训练的GNN-PPI模型（如果有）
log "INFO" "检查预训练的GNN-PPI模型..."
cd "${MODEL_DIR}/gnn_ppi"

# 检查是否有预训练模型
if [ ! -f "gnn_ppi_pretrained.pth" ]; then
    log "INFO" "未找到预训练的GNN-PPI模型，将在训练时创建"
else
    log "INFO" "预训练的GNN-PPI模型已存在"
fi

# 更新配置文件
log "INFO" "更新配置文件中的模型路径..."
cd "${PROJECT_ROOT}"

# 更新配置文件中的模型路径
if [ -f "configs/model.yaml" ]; then
    log "INFO" "更新configs/model.yaml中的模型路径..."
    sed -i "s|esm_model_path.*|esm_model_path: ${MODEL_DIR}/esm|g" "configs/model.yaml"
    sed -i "s|llm_model_path.*|llm_model_path: ${MODEL_DIR}/llm|g" "configs/model.yaml"
    sed -i "s|blast_db_path.*|blast_db_path: ${MODEL_DIR}/blast/nr|g" "configs/model.yaml"
fi

log "INFO" "模型下载流程完成！"
log "INFO" "模型目录: ${MODEL_DIR}"
log "INFO" "日志文件: ${LOG_FILE}"

echo ""
echo "模型下载完成！"
echo "ESM模型: ${MODEL_DIR}/esm"
echo "LLM模型: ${MODEL_DIR}/llm"
echo "BLAST数据库: ${MODEL_DIR}/blast"
echo "GNN-PPI模型: ${MODEL_DIR}/gnn_ppi"
echo "详细日志请查看: ${LOG_FILE}"
echo ""
echo "注意：如果Llama-2模型下载失败，请确保您有访问权限并设置了HUGGING_FACE_HUB_TOKEN环境变量"
