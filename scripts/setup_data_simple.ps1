<#
.SYNOPSIS
数据准备脚本 - SHS27k数据集简化版

.DESCRIPTION
该脚本用于下载和准备SHS27k数据集，包含基本的目录创建和下载功能。
#>

# 设置错误处理
$ErrorActionPreference = "Stop"

# 项目根目录
$ProjectRoot = Get-Location

# 配置
$DataDir = Join-Path $ProjectRoot "data"
$RawDataDir = Join-Path $DataDir "raw"
$ProcessedDataDir = Join-Path $DataDir "processed"
$SHS27kDir = Join-Path $RawDataDir "shs27k"

# 创建目录结构
New-Item -ItemType Directory -Force -Path $SHS27kDir | Out-Null
New-Item -ItemType Directory -Force -Path $ProcessedDataDir | Out-Null

Write-Host "Created directories:"
Write-Host "- Raw data: $RawDataDir"
Write-Host "- Processed data: $ProcessedDataDir"

# 下载SHS27k数据集
$SHS27kUrl = "https://github.com/luoyunan/DNN-PPI/raw/master/dataset/yeast/SHS27k/SHS27k.csv"
$SHS27kFile = Join-Path $SHS27kDir "SHS27k.csv"

if (-not (Test-Path $SHS27kFile)) {
    Write-Host "Downloading SHS27k dataset..."
    Invoke-WebRequest -Uri $SHS27kUrl -OutFile $SHS27kFile -UseBasicParsing
    Write-Host "Successfully downloaded SHS27k dataset"
} else {
    Write-Host "SHS27k dataset already exists, skipping download"
}

# 运行Python数据预处理
Write-Host "Running data preprocessing..."
python -m data.downloader --dataset shs27k --preprocess

# 运行数据划分
Write-Host "Splitting dataset..."
python -m data.splitter --config configs/data.yaml --dataset shs27k

Write-Host ""
Write-Host "Data preparation completed!"
Write-Host "Raw data: $RawDataDir"
Write-Host "Processed data: $ProcessedDataDir"
