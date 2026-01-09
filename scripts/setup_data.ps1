<#
.SYNOPSIS
数据准备脚本 - 支持SHS27k数据集下载和预处理

.DESCRIPTION
该脚本用于准备PPI数据集，特别是SHS27k数据集，包括创建目录结构、下载数据、预处理等步骤。

.EXAMPLE
.scriptssetup_data.ps1

.NOTES
- 请确保已安装Python 3.9+
- 请确保已安装所需的Python依赖
#>

# 设置错误处理
$ErrorActionPreference = "Stop"

# 项目根目录
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)

# 配置
$DataDir = Join-Path $ProjectRoot "data"
$RawDataDir = Join-Path $DataDir "raw"
$ProcessedDataDir = Join-Path $DataDir "processed"
$LogFile = Join-Path $ProjectRoot "logs" "setup_data.log"

# 创建日志目录
New-Item -ItemType Directory -Force -Path (Split-Path $LogFile -Parent) | Out-Null

# 日志函数
function Write-Log {
    param(
        [Parameter(Mandatory=$true)][string]$Message,
        [Parameter(Mandatory=$false)][string]$Level = "INFO"
    )
    
    $Timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $LogEntry = "[${Timestamp}] ${Level}: ${Message}"
    Write-Host $LogEntry
    Add-Content -Path $LogFile -Value $LogEntry
}

Write-Log "开始数据准备流程..."
Write-Log "项目根目录: ${ProjectRoot}"
Write-Log "数据目录: ${DataDir}"

# 创建目录结构
Write-Log "创建目录结构..."
New-Item -ItemType Directory -Force -Path $RawDataDir | Out-Null
New-Item -ItemType Directory -Force -Path $ProcessedDataDir | Out-Null

# 下载SHS27k数据集
Write-Log "下载SHS27k数据集..."

# 检查Invoke-WebRequest是否可用
if (Get-Command Invoke-WebRequest -ErrorAction SilentlyContinue) {
    $Downloader = "Invoke-WebRequest"
} else {
    Write-Log "未找到Invoke-WebRequest，请确保PowerShell版本 >= 3.0" "ERROR"
    exit 1
}

# 创建SHS27k数据集目录
$SHS27kRawDir = Join-Path $RawDataDir "shs27k"
New-Item -ItemType Directory -Force -Path $SHS27kRawDir | Out-Null

# 下载SHS27k数据集
$SHS27kUrl = "https://github.com/luoyunan/DNN-PPI/raw/master/dataset/yeast/SHS27k/SHS27k.csv"
$SHS27kRawFile = Join-Path $SHS27kRawDir "SHS27k.csv"

if (-not (Test-Path $SHS27kRawFile)) {
    Write-Log "下载SHS27k数据集文件..."
    try {
        Invoke-WebRequest -Uri $SHS27kUrl -OutFile $SHS27kRawFile -UseBasicParsing
        Write-Log "成功下载SHS27k数据集: $SHS27kRawFile"
    } catch {
        Write-Log "下载SHS27k数据集失败: $_" "ERROR"
        exit 1
    }
} else {
    Write-Log "SHS27k数据集文件已存在，跳过下载: $SHS27kRawFile"
}

# 运行Python数据下载器进行预处理
Write-Log "运行数据下载器进行预处理..."

$PythonScript = Join-Path $ProjectRoot "data" "downloader.py"

if (Test-Path $PythonScript) {
    try {
        # 切换到项目根目录
        Push-Location $ProjectRoot
        
        # 运行下载器脚本
        python -m data.downloader --dataset shs27k --preprocess
        
        Pop-Location
        Write-Log "SHS27k数据集预处理完成"
    } catch {
        Write-Log "运行数据下载器失败: $_" "ERROR"
        exit 1
    }
} else {
    Write-Log "数据下载器脚本不存在: $PythonScript" "ERROR"
    exit 1
}

# 运行数据划分器
Write-Log "划分数据集..."

$SplitterScript = Join-Path $ProjectRoot "data" "splitter.py"

if (Test-Path $SplitterScript) {
    try {
        # 切换到项目根目录
        Push-Location $ProjectRoot
        
        # 运行划分器脚本
        python -m data.splitter --config configs/data.yaml --dataset shs27k
        
        Pop-Location
        Write-Log "数据集划分完成"
    } catch {
        Write-Log "运行数据划分器失败: $_" "ERROR"
        exit 1
    }
} else {
    Write-Log "数据划分器脚本不存在: $SplitterScript" "ERROR"
    exit 1
}

Write-Log "数据准备流程完成！"
Write-Log "原始数据: ${RawDataDir}"
Write-Log "处理后数据: ${ProcessedDataDir}"
Write-Log "日志文件: ${LogFile}"

Write-Host ""
Write-Host "数据准备完成！"
Write-Host "原始数据目录: ${RawDataDir}"
Write-Host "处理后数据目录: ${ProcessedDataDir}"
Write-Host "详细日志请查看: ${LogFile}"