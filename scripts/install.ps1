<#
.SYNOPSIS
AgroDock Windows 一键部署与启动引导脚本（优先 Docker Desktop，其次自动转交 WSL2 原生安装）。
.EXAMPLE
powershell -ExecutionPolicy Bypass -File scripts\install.ps1 -Tier fast
#>
param(
    [ValidateSet("fast", "standard", "pro")]
    [string]$Tier = "fast",
    [string]$MirrorPrefix = "",
    [switch]$NoOpen
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

Write-Host "=== AgroDock Windows Installer ===" -ForegroundColor Cyan
Write-Host "仓库目录: $RepoRoot | 目标档位: $Tier"

# 1. 优先探测 Docker Desktop
$dockerCmd = Get-Command docker -ErrorAction SilentlyContinue
if ($dockerCmd) {
    try {
        docker info *> $null
        if ($LASTEXITCODE -eq 0) {
            Write-Host "[1/2] 检测到可用 Docker Desktop，正在以一键容器模式部署 AgroDock-$Tier ..." -ForegroundColor Green
            $env:DOCKER_BUILDKIT = "1"
            if ($Tier -ne "fast") {
                $pyCmd = Get-Command python -ErrorAction SilentlyContinue
                if ($pyCmd) {
                    $fetchArgs = @("$RepoRoot\scripts\fetch_models.py", "--tier", $Tier)
                    if ($MirrorPrefix) { $fetchArgs += @("--mirror-prefix", $MirrorPrefix) }
                    & python @fetchArgs
                } else {
                    Write-Host "[提示] 本机未检测到 python，可在启动前于 WSL/Python 中运行 scripts/fetch_models.py --tier $Tier 预拉取模型。" -ForegroundColor Yellow
                }
            }
            $composeFile = Join-Path $RepoRoot "deploy\docker-compose.yml"
            docker compose -f $composeFile --profile $Tier up -d --build
            if ($LASTEXITCODE -ne 0) {
                throw "docker compose 启动失败 (退出码 $LASTEXITCODE)"
            }

            $url = "http://127.0.0.1:3034/"
            Write-Host "[2/2] 等待 AgroDock 服务就绪 ($url)..."
            $ready = $false
            for ($i = 0; $i -lt 45; $i++) {
                try {
                    $resp = Invoke-WebRequest -Uri "http://127.0.0.1:3034/health" -UseBasicParsing -TimeoutSec 2
                    if ($resp.StatusCode -eq 200) { $ready = $true; break }
                } catch {
                    Start-Sleep -Seconds 2
                }
            }
            Write-Host "`nAgroDock 已启动！工作台地址: $url" -ForegroundColor Green
            if (-not $NoOpen -and $ready) {
                Start-Process $url
            }
            exit 0
        }
    } catch {
        Write-Host "[提示] Docker CLI 已存在但后台守护进程未运行，将尝试检测 WSL2..." -ForegroundColor Yellow
    }
}

# 2. 次选 WSL2 本地直装
$wslCmd = Get-Command wsl -ErrorAction SilentlyContinue
if ($wslCmd) {
    $wslPath = ($RepoRoot -replace '\\', '/') -replace '^([A-Za-z]):', { '/mnt/' + $_.Groups[1].Value.ToLower() }
    $mirrorArg = if ($MirrorPrefix) { "--mirror-prefix '$MirrorPrefix'" } else { "" }
    Write-Host "检测到 WSL2，将在 WSL2 Ubuntu 环境中执行全自动本地安装..." -ForegroundColor Green
    wsl bash -lc "cd '$wslPath' && bash scripts/install.sh --tier $Tier $mirrorArg"
    exit $LASTEXITCODE
}

# 3. 均未安装时给出最简双路径指南
Write-Host ""
Write-Host "未检测到运行中的 Docker Desktop 或 WSL2。请任选以下最简方式之一：" -ForegroundColor Yellow
Write-Host "  方式 1 (最推荐 1 分钟开箱): 安装并启动 Docker Desktop (https://www.docker.com/products/docker-desktop/) 后重跑本脚本。"
Write-Host "  方式 2 (Linux 原生直装)   : 以管理员打开 PowerShell 运行 `wsl --install`，重启后重跑本脚本。"
exit 1
