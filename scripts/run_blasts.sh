#!/bin/bash

# 设置脚本选项
set -euo pipefail

# 项目根目录
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && cd .. && pwd)"

# 配置
DATA_DIR="${PROJECT_ROOT}/data"
RAW_DATA_DIR="${DATA_DIR}/raw"
PROCESSED_DATA_DIR="${DATA_DIR}/processed"
BLAST_DB_DIR="${PROJECT_ROOT}/models/blast"
LOG_FILE="${PROJECT_ROOT}/logs/run_blasts.log"

# BLAST配置
BLAST_EXECUTABLE="blastp"
BLAST_DATABASE="${BLAST_DB_DIR}/nr"
E_VALUE_THRESHOLD="1e-5"
NUM_THREADS="4"
MAX_TARGET_SEQS="50"

# 日志函数
log() {
    local level="${1:-INFO}"
    local message="${2}"
    local timestamp="$(date +"%Y-%m-%d %H:%M:%S")"
    echo "[${timestamp}] ${level}: ${message}" | tee -a "${LOG_FILE}"
}

log "INFO" "开始BLASTP预处理流程..."
log "INFO" "项目根目录: ${PROJECT_ROOT}"
log "INFO" "数据目录: ${DATA_DIR}"
log "INFO" "BLAST数据库: ${BLAST_DATABASE}"

# 检查BLAST是否安装
if ! command -v "${BLAST_EXECUTABLE}" > /dev/null 2>&1; then
    log "ERROR" "未找到${BLAST_EXECUTABLE}，请安装BLAST+"
    exit 1
fi

# 检查BLAST数据库是否存在
if [ ! -f "${BLAST_DATABASE}.psq" ]; then
    log "ERROR" "BLAST数据库不存在: ${BLAST_DATABASE}"
    log "ERROR" "请先运行scripts/download_models.sh下载BLAST数据库"
    exit 1
fi

# 创建目录结构
log "INFO" "创建目录结构..."
mkdir -p "${PROCESSED_DATA_DIR}/blast_results" "${PROJECT_ROOT}/logs"

# 收集所有蛋白质序列
log "INFO" "收集所有蛋白质序列..."

# 查找所有包含蛋白质序列的文件
protein_files=()
for ext in "fasta" "fa" "faa" "seq" "txt"; do
    if [ -f "${RAW_DATA_DIR}/*.$ext" ]; then
        protein_files+=($(find "${RAW_DATA_DIR}" -name "*.$ext"))
    fi
done

# 如果没有找到序列文件，尝试从STRING数据库提取
if [ ${#protein_files[@]} -eq 0 ]; then
    log "INFO" "未找到序列文件，尝试从STRING数据库提取..."
    if [ -f "${RAW_DATA_DIR}/9606.protein.info.v12.0.txt" ]; then
        log "INFO" "从STRING数据库提取蛋白质信息..."
        python - << 'EOF'
import os

raw_data_dir = "${RAW_DATA_DIR}"
processed_data_dir = "${PROCESSED_DATA_DIR}"

# 从STRING文件提取蛋白质ID和序列
string_file = os.path.join(raw_data_dir, "9606.protein.info.v12.0.txt")
if os.path.exists(string_file):
    with open(string_file, "r") as f:
        next(f)  # 跳过表头
        sequences = {}
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 5:
                protein_id = parts[0]
                sequence = parts[4] if len(parts) > 4 else ""
                if sequence:
                    sequences[protein_id] = sequence

    # 保存为FASTA文件
    fasta_file = os.path.join(processed_data_dir, "all_proteins.fasta")
    with open(fasta_file, "w") as f:
        for protein_id, sequence in sequences.items():
            f.write(f">{protein_id}\n{sequence}\n")
    
    print(f"已提取 {len(sequences)} 个蛋白质序列，保存到 {fasta_file}")
EOF
        
        protein_files+=(${PROCESSED_DATA_DIR}/all_proteins.fasta)
    else
        log "ERROR" "未找到蛋白质序列文件，请确保数据已正确准备"
        exit 1
    fi
fi

log "INFO" "找到 ${#protein_files[@]} 个蛋白质序列文件"

# 处理每个序列文件
for file in "${protein_files[@]}"; do
    log "INFO" "处理序列文件: ${file}"
    base_name="$(basename "${file}" .fasta | basename -s .fa | basename -s .faa | basename -s .seq | basename -s .txt)"
    output_file="${PROCESSED_DATA_DIR}/blast_results/${base_name}.blast.tab"
    
    # 检查输出文件是否已存在
    if [ -f "${output_file}" ]; then
        log "INFO" "输出文件已存在，跳过处理: ${output_file}"
        continue
    fi
    
    # 运行BLASTP搜索
    log "INFO" "运行BLASTP搜索，输出到: ${output_file}"
    
    ${BLAST_EXECUTABLE} \
        -db "${BLAST_DATABASE}" \
        -query "${file}" \
        -out "${output_file}" \
        -outfmt "6 qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore" \
        -evalue "${E_VALUE_THRESHOLD}" \
        -num_threads "${NUM_THREADS}" \
        -max_target_seqs "${MAX_TARGET_SEQS}"
    
    log "INFO" "BLASTP搜索完成，结果保存在: ${output_file}"
    log "INFO" "结果记录数: $(wc -l < "${output_file}")"

done

# 合并所有BLAST结果（可选）
log "INFO" "合并所有BLAST结果..."
merge_output="${PROCESSED_DATA_DIR}/blast_results/all_blast_results.tab"

# 检查是否已经有合并结果
if [ -f "${merge_output}" ]; then
    log "INFO" "合并结果文件已存在，跳过合并: ${merge_output}"
else
    # 合并所有blast结果文件
    echo -e "qseqid\tsseqid\tpident\tlength\tmismatch\tgapopen\tqstart\tqend\tsstart\tsend\tevalue\tbitscore" > "${merge_output}"
    cat "${PROCESSED_DATA_DIR}/blast_results"/*.blast.tab | grep -v "^qseqid" >> "${merge_output}"
    log "INFO" "合并完成，合并结果保存在: ${merge_output}"
    log "INFO" "合并后记录数: $(wc -l < "${merge_output}")"
fi

# 处理BLAST结果，生成相似性矩阵
log "INFO" "处理BLAST结果，生成相似性矩阵..."

python - << 'EOF'
import os
import numpy as np
import pandas as pd

processed_data_dir = "${PROCESSED_DATA_DIR}"
blast_results_file = "${PROCESSED_DATA_DIR}/blast_results/all_blast_results.tab"

# 加载BLAST结果
if os.path.exists(blast_results_file):
    print(f"加载BLAST结果: {blast_results_file}")
    blast_df = pd.read_csv(blast_results_file, sep="\t")
    
    # 只保留必要的列
    blast_df = blast_df[['qseqid', 'sseqid', 'pident', 'bitscore']]
    
    # 计算相似性分数（使用比特分数）
    blast_df['similarity_score'] = blast_df['bitscore'] / blast_df['bitscore'].max()
    
    # 保存处理后的结果
    processed_file = os.path.join(processed_data_dir, "blast_results", "processed_blast_results.csv")
    blast_df.to_csv(processed_file, index=False)
    print(f"处理后的BLAST结果保存到: {processed_file}")
    
    # 创建相似性字典
    similarity_dict = {}
    for _, row in blast_df.iterrows():
        query = row['qseqid']
        subject = row['sseqid']
        score = row['similarity_score']
        
        if query not in similarity_dict:
            similarity_dict[query] = {}
        similarity_dict[query][subject] = score
    
    # 保存相似性字典
    import json
    similarity_file = os.path.join(processed_data_dir, "blast_results", "similarity_dict.json")
    with open(similarity_file, "w") as f:
        json.dump(similarity_dict, f)
    print(f"相似性字典保存到: {similarity_file}")
    
    print(f"总共有 {len(similarity_dict)} 个查询蛋白质")
else:
    print(f"BLAST结果文件不存在: {blast_results_file}")
EOF

# 更新配置文件
log "INFO" "更新配置文件中的BLAST结果路径..."
cd "${PROJECT_ROOT}"

if [ -f "configs/data.yaml" ]; then
    log "INFO" "更新configs/data.yaml中的BLAST结果路径..."
    sed -i "s|blast_results_dir.*|blast_results_dir: ${PROCESSED_DATA_DIR}/blast_results|g" "configs/data.yaml"
fi

log "INFO" "BLASTP预处理流程完成！"
log "INFO" "BLAST结果目录: ${PROCESSED_DATA_DIR}/blast_results"
log "INFO" "日志文件: ${LOG_FILE}"

echo ""
echo "BLASTP预处理完成！"
echo "BLAST结果: ${PROCESSED_DATA_DIR}/blast_results"
echo "详细日志请查看: ${LOG_FILE}"
echo ""
echo "提示: BLAST结果将用于构建蛋白质相互作用图和相似性匹配"
