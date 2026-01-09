#!/bin/bash

# 设置脚本选项
set -euo pipefail

# 项目根目录
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && cd .. && pwd)"

# 配置
DATA_DIR="${PROJECT_ROOT}/data"
RAW_DATA_DIR="${DATA_DIR}/raw"
PROCESSED_DATA_DIR="${DATA_DIR}/processed"
LOG_FILE="${PROJECT_ROOT}/logs/setup_data.log"

# 日志函数
log() {
    local level="${1:-INFO}"
    local message="${2}"
    local timestamp="$(date +"%Y-%m-%d %H:%M:%S")"
    echo "[${timestamp}] ${level}: ${message}" | tee -a "${LOG_FILE}"
}

log "INFO" "开始数据准备流程..."
log "INFO" "项目根目录: ${PROJECT_ROOT}"
log "INFO" "数据目录: ${DATA_DIR}"

# 创建目录结构
log "INFO" "创建目录结构..."
mkdir -p "${RAW_DATA_DIR}" "${PROCESSED_DATA_DIR}" "${PROJECT_ROOT}/logs"

# 下载数据集
log "INFO" "下载数据集..."

# 检查wget或curl是否可用
if command -v wget > /dev/null 2>&1; then
    DOWNLOADER="wget"
elif command -v curl > /dev/null 2>&1; then
    DOWNLOADER="curl -O"
else
    log "ERROR" "未找到wget或curl，请安装其中一个工具"
    exit 1
fi

# 下载STRING数据库
log "INFO" "下载STRING数据库..."
cd "${RAW_DATA_DIR}"
${DOWNLOADER} "https://stringdb-static.org/download/protein.links.v12.0/9606.protein.links.v12.0.txt.gz"
${DOWNLOADER} "https://stringdb-static.org/download/protein.info.v12.0/9606.protein.info.v12.0.txt.gz"

# 下载HIPPIE数据库
log "INFO" "下载HIPPIE数据库..."
${DOWNLOADER} "http://cbdm-01.zdv.uni-mainz.de/~mschaefer/hippie/HIPPIE-current.mitab.txt"

# 下载STRING功能注释
log "INFO" "下载STRING功能注释..."
${DOWNLOADER} "https://stringdb-static.org/download/protein.functions.v12.0/9606.protein.functions.v12.0.txt.gz"

# 解压缩文件
log "INFO" "解压缩下载的文件..."
for file in *.gz; do
    if [ -f "${file}" ]; then
        log "INFO" "解压缩: ${file}"
        gunzip "${file}"
    fi

done

# 下载ESM模型
log "INFO" "下载ESM模型..."
${DOWNLOADER} "https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t33_650M_UR50D.pt"
${DOWNLOADER} "https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t33_650M_UR50D-contact-regression.pt"

# 预处理数据
log "INFO" "预处理数据..."
cd "${PROJECT_ROOT}"

# 运行数据预处理脚本
python -m data.preprocessing --config configs/data.yaml --log-file "${LOG_FILE}"

# 构建PPI图
log "INFO" "构建PPI图..."
python -m data.graph_builder --config configs/data.yaml --log-file "${LOG_FILE}"

# 划分数据集
log "INFO" "划分数据集..."
python -m data.dataset_splitter --config configs/data.yaml --log-file "${LOG_FILE}"

log "INFO" "数据准备流程完成！"
log "INFO" "原始数据: ${RAW_DATA_DIR}"
log "INFO" "处理后数据: ${PROCESSED_DATA_DIR}"
log "INFO" "日志文件: ${LOG_FILE}"

echo ""
echo "数据准备完成！"
echo "原始数据目录: ${RAW_DATA_DIR}"
echo "处理后数据目录: ${PROCESSED_DATA_DIR}"
echo "详细日志请查看: ${LOG_FILE}"
