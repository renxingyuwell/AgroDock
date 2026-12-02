#!/usr/bin/env bash
# AgroDock 一键安装入口：默认 Docker Compose 优先开箱即用；无 Docker 或传 --native 时无缝切换免 Root 本地直装
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="auto"
TIER="fast"
TARGET_HOME="${AGRODOCK_HOME:-$HOME/.agrodock}"
SKIP_FRONTEND=0
SKIP_MODELS=0
SKIP_GNINA=0
DRY_RUN=0
AUTO_MICROMAMBA=1
MIRROR_PREFIX="${AGRODOCK_MIRROR_PREFIX:-}"
CUDA_MODE="auto"

while [ $# -gt 0 ]; do
  case "$1" in
    --mode) MODE="${2:-auto}"; shift 2 ;;
    --auto) MODE="auto"; shift ;;
    --docker) MODE="docker"; shift ;;
    --native) MODE="native"; shift ;;
    --tier) TIER="${2:-fast}"; shift 2 ;;
    --target-dir) TARGET_HOME="${2:-$HOME/.agrodock}"; shift 2 ;;
    --mirror-prefix) MIRROR_PREFIX="${2:-}"; shift 2 ;;
    --cuda) CUDA_MODE="${2:-auto}"; shift 2 ;;
    --skip-frontend) SKIP_FRONTEND=1; shift ;;
    --skip-models) SKIP_MODELS=1; shift ;;
    --skip-gnina) SKIP_GNINA=1; shift ;;
    --no-auto-micromamba) AUTO_MICROMAMBA=0; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      cat <<'USAGE'
用法: scripts/install.sh [选项]
  --mode auto|docker|native   安装模式: 默认 auto (优先 Docker；无 Docker 时自动回退免 Root 原生安装)
  --docker                    强制使用 Docker Compose 一键部署
  --native                    强制使用免 Root 本地原生安装（适用于无 Docker 的超算 HPC 或二次开发）
  --tier fast|standard|pro    选择运行档位 (默认: fast)
  --target-dir DIR            指定持久化数据/模型目录 (默认: ~/.agrodock)
  --mirror-prefix URL         可选 GitHub 下载加速镜像前缀 (例如 https://ghfast.top)
  --cuda auto|cu121|cu118|cpu 本地原生模式 PyTorch CUDA 版本 (默认: auto)
  --skip-frontend             原生模式下跳过前端编译
  --skip-models               原生模式下跳过模型与外部二进制下载
  --skip-gnina                原生模式下跳过 2.0 GB GNINA 二进制 (纯 Vina 轻量化部署)
  --no-auto-micromamba        缺失 micromamba/conda 时不自动引导安装
  --dry-run                   仅打印执行计划，不执行实际安装或下载
USAGE
      exit 0
      ;;
    *) echo "未知参数: $1" >&2; exit 2 ;;
  esac
done

case "$TIER" in
  fast|standard|pro) ;;
  *) echo "不支持的档位: $TIER (仅支持 fast / standard / pro)" >&2; exit 2 ;;
esac

case "$MODE" in
  auto|docker|native) ;;
  *) echo "不支持的安装模式: $MODE (仅支持 auto / docker / native)" >&2; exit 2 ;;
esac

OS_NAME="$(uname -s 2>/dev/null || echo unknown)"
ARCH_NAME="$(uname -m 2>/dev/null || echo unknown)"

DOCKER_READY=0
if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1 && docker compose version >/dev/null 2>&1; then
  DOCKER_READY=1
fi

SELECTED_MODE="$MODE"
if [ "$SELECTED_MODE" = "auto" ]; then
  if [ "$DOCKER_READY" -eq 1 ]; then
    SELECTED_MODE="docker"
  else
    SELECTED_MODE="native"
  fi
fi

echo "=== AgroDock Standalone Installer ==="
echo "仓库目录: $ROOT_DIR"
echo "运行平台: ${OS_NAME}/${ARCH_NAME} | 档位: $TIER | 模式: $SELECTED_MODE (请求=${MODE}, Docker可用=${DOCKER_READY})"
[ -n "$MIRROR_PREFIX" ] && echo "下载镜像前缀: $MIRROR_PREFIX"

if [ "$SELECTED_MODE" = "docker" ]; then
  if [ "$DOCKER_READY" -eq 0 ] && [ "$DRY_RUN" -eq 0 ]; then
    echo "错误: 已指定 --docker，但当前系统未检测到运行中的 Docker 守护进程或 docker compose。" >&2
    echo "请先启动 Docker Desktop / Docker Engine，或改用 --native 执行免 Root 本地安装。" >&2
    exit 1
  fi

  COMPOSE_FILE="$ROOT_DIR/deploy/docker-compose.yml"
  echo "[Docker] 使用持久化数据卷: $TARGET_HOME -> 容器 /data"
  if [ "$TIER" != "fast" ] && ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "[提示] 当前未检测到 nvidia-smi；Standard/Pro 容器需要 NVIDIA 驱动与 nvidia-container-toolkit。" >&2
  fi

  if [ "$DRY_RUN" -eq 1 ]; then
    echo "[Dry-Run][Docker] 将执行: DOCKER_BUILDKIT=1 AGRODOCK_HOME=\"$TARGET_HOME\" AGRODOCK_MIRROR_PREFIX=\"$MIRROR_PREFIX\" docker compose -f \"$COMPOSE_FILE\" --profile \"$TIER\" up -d --build"
    echo "[Dry-Run][Docker] 容器启动后自动挂载 /opt/agrodock/tools 内置工具，并在 Standard/Pro 首次启动时按需拉取权重至 $TARGET_HOME"
    exit 0
  fi

  mkdir -p "$TARGET_HOME"
  DOCKER_BUILDKIT=1 \
  AGRODOCK_HOME="$TARGET_HOME" \
  AGRODOCK_MIRROR_PREFIX="$MIRROR_PREFIX" \
  docker compose -f "$COMPOSE_FILE" --profile "$TIER" up -d --build

  URL="http://127.0.0.1:${AGRODOCK_FRONTEND_PORT:-3034}/"
  echo "[Docker] 等待 AgroDock 工作台就绪 ($URL)..."
  for _ in $(seq 1 60); do
    if curl -fsS "${URL}health" >/dev/null 2>&1; then
      break
    fi
    sleep 2
  done
  echo ""
  echo "========================================================"
  echo " AgroDock ($TIER) 容器部署完成！请在浏览器打开："
  echo "   工作台首页: ${URL}"
  echo "   查看日志:   docker compose -f \"$COMPOSE_FILE\" --profile \"$TIER\" logs -f"
  echo "   停止服务:   docker compose -f \"$COMPOSE_FILE\" --profile \"$TIER\" down"
  echo "========================================================"
  exit 0
fi

# 以下为 Native 免 Root 本地直装分支（适用于无 Docker 的 HPC 超算或本地开发调试）
if [ "$OS_NAME" != "Linux" ] || [ "$ARCH_NAME" != "x86_64" ]; then
  echo "[跨平台提示] 检测到原生模式下当前平台为 ${OS_NAME}/${ARCH_NAME}："
  echo "  • 原生环境将自动使用 AutoDock Vina + P2Rank 执行核心检索；"
  echo "  • 若需完整 GNINA 3D-CNN 评分，推荐安装 Docker 后重跑 scripts/install.sh（自动走 Docker 模式）。"
fi

if [ "$DRY_RUN" -eq 1 ]; then
  echo "[Dry-Run][Native] 主 conda 环境: agrodock-${TIER} (python=3.11, rdkit=2023.09.6, vina, openbabel, openjdk=17, nodejs=20$( [ "$TIER" != "fast" ] && echo ", openmm, pdbfixer, openff-toolkit, openff-forcefields" )$( [ "$TIER" = "pro" ] && echo ", xtb, fpocket" ))"
  echo "[Dry-Run][Native] 隔离环境清单: validation(posebusters==0.6.5), plip-cli(GPL隔离)$( [ "$TIER" != "fast" ] && echo ", boltz+esm2" )$( [ "$TIER" = "pro" ] && echo ", protenix, diffdock" )"
  echo "[Dry-Run][Native] CUDA 策略: $CUDA_MODE | 自动引导 micromamba: $AUTO_MICROMAMBA | 生成配置: $TARGET_HOME/env.sh & $ROOT_DIR/.agrodock_env"
  if [ "$SKIP_MODELS" -eq 0 ]; then
    FETCH_CMD=(python3 "$ROOT_DIR/scripts/fetch_models.py" --tier "$TIER" --target-dir "$TARGET_HOME" --dry-run)
    [ -n "$MIRROR_PREFIX" ] && FETCH_CMD+=(--mirror-prefix "$MIRROR_PREFIX")
    [ "$SKIP_GNINA" -eq 1 ] && FETCH_CMD+=(--skip-gnina)
    "${FETCH_CMD[@]}"
  else
    echo "[Dry-Run][Native] 已设置 --skip-models，跳过外置资产拉取清单"
  fi
  exit 0
fi

# 1. 检测或自动引导免 Root micromamba / conda
PKG_MGR=""
if command -v micromamba >/dev/null 2>&1; then
  PKG_MGR="micromamba"
elif command -v conda >/dev/null 2>&1; then
  PKG_MGR="conda"
elif [ -x "$TARGET_HOME/bin/micromamba" ]; then
  PKG_MGR="$TARGET_HOME/bin/micromamba"
elif [ "$AUTO_MICROMAMBA" -eq 1 ]; then
  mkdir -p "$TARGET_HOME/bin"
  MM_TAG=""
  case "${OS_NAME}:${ARCH_NAME}" in
    Linux:x86_64) MM_TAG="linux-64" ;;
    Linux:aarch64|Linux:arm64) MM_TAG="linux-aarch64" ;;
    Darwin:arm64) MM_TAG="osx-arm64" ;;
    Darwin:x86_64) MM_TAG="osx-64" ;;
    *) echo "未检测到 micromamba/conda，且平台 ${OS_NAME}/${ARCH_NAME} 无自动引导预编译包，请使用 Docker 模式。" >&2; exit 1 ;;
  esac
  MM_URL="https://micro.mamba.pm/api/micromamba/${MM_TAG}/latest"
  echo "[0/5] 未检测到 conda，正免 Root 自动下载单文件 micromamba (${MM_TAG})..."
  curl -fsSL "$MM_URL" | tar -xj -C "$TARGET_HOME/bin" --strip-components=1 bin/micromamba
  chmod +x "$TARGET_HOME/bin/micromamba"
  PKG_MGR="$TARGET_HOME/bin/micromamba"
else
  echo "未检测到 micromamba 或 conda，请安装 Miniconda/Micromamba、去掉 --no-auto-micromamba，或使用 Docker 模式。" >&2
  exit 1
fi

export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$TARGET_HOME/mamba}"

# 2. 创建主环境 agrodock-${TIER}（含 OpenMM/OpenFF for standard/pro 与 nodejs=20）
ENV_NAME="agrodock-${TIER}"
echo "[1/5] 准备主运行环境: $ENV_NAME ($PKG_MGR)"
if ! "$PKG_MGR" env list | grep -qE "(^|[[:space:]])${ENV_NAME}([[:space:]]|$)"; then
  EXTRA_CONDA=()
  if [ "$TIER" = "standard" ] || [ "$TIER" = "pro" ]; then
    EXTRA_CONDA+=(openmm pdbfixer openff-toolkit openff-forcefields)
  fi
  "$PKG_MGR" create -y -n "$ENV_NAME" -c conda-forge \
    python=3.11 rdkit=2023.09.6 "numpy>=1.24,<2.0" vina openbabel openjdk=17 nodejs=20 \
    "${EXTRA_CONDA[@]}"
fi

if [ "$TIER" = "pro" ] && [ "$OS_NAME" = "Linux" ]; then
  echo "[1b/5] 尝试在 Pro 主环境中补充可选量化/几何引擎 (xtb, fpocket)..."
  "$PKG_MGR" install -y -n "$ENV_NAME" -c conda-forge xtb fpocket || \
    echo "  [提示] xtb/fpocket 通过 conda-forge 安装未全部成功（不影响核心 Pro 对接流程），可稍后手动补充。" >&2
fi

ENV_PY="$("$PKG_MGR" run -n "$ENV_NAME" which python)"
ENV_BIN_DIR="$(dirname "$ENV_PY")"
export PATH="$ENV_BIN_DIR:$TARGET_HOME/bin:$PATH"

echo "[2/5] 安装核心纯 Python 依赖（锁定 rdkit=2023.09.6 与 numpy<2.0 防冲突）..."
TMP_CONSTRAINTS="$(mktemp)"
TMP_FAST_REQ="$(mktemp)"
trap 'rm -f "$TMP_CONSTRAINTS" "$TMP_FAST_REQ"' EXIT
printf "numpy>=1.24.0,<2.0\n" > "$TMP_CONSTRAINTS"
grep -viE '^\s*rdkit([><=! ]|$)' "$ROOT_DIR/backend/requirements-fast.txt" > "$TMP_FAST_REQ"
"$ENV_PY" -m pip install --no-cache-dir -c "$TMP_CONSTRAINTS" -r "$TMP_FAST_REQ"
"$ENV_PY" -m pip install --no-cache-dir --no-deps -e "$ROOT_DIR"

# 3. 隔离环境安装（PoseBusters、PLIP CLI GPL 隔离、以及 Standard/Pro 深度学习引擎）
echo "[3/5] 配置隔离工具与推理引擎环境..."
VAL_VENV="$TARGET_HOME/venvs/validation"
if [ ! -x "$VAL_VENV/bin/python" ]; then
  "$ENV_PY" -m venv "$VAL_VENV"
  "$VAL_VENV/bin/pip" install --no-cache-dir -r "$ROOT_DIR/backend/requirements-validation.txt"
fi

PLIP_ENV="agrodock-plip-cli"
if ! "$PKG_MGR" env list | grep -qE "(^|[[:space:]])${PLIP_ENV}([[:space:]]|$)"; then
  "$PKG_MGR" create -y -n "$PLIP_ENV" -c conda-forge python=3.11 plip || true
fi
PLIP_BIN="$("$PKG_MGR" run -n "$PLIP_ENV" which plip 2>/dev/null || true)"
if [ -n "$PLIP_BIN" ] && [ -x "$PLIP_BIN" ]; then
  mkdir -p "$TARGET_HOME/bin"
  ln -sf "$PLIP_BIN" "$TARGET_HOME/bin/plip"
  echo "  ✓ 独立 GPL 隔离 PLIP CLI 已就绪: $TARGET_HOME/bin/plip"
fi

# 判定 PyTorch Index
TORCH_INDEX_ARG=()
RESOLVED_CUDA="$CUDA_MODE"
if [ "$RESOLVED_CUDA" = "auto" ]; then
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    RESOLVED_CUDA="cu121"
  else
    RESOLVED_CUDA="cpu"
  fi
fi
case "$RESOLVED_CUDA" in
  cu121) TORCH_INDEX_ARG=(--index-url https://download.pytorch.org/whl/cu121) ;;
  cu118) TORCH_INDEX_ARG=(--index-url https://download.pytorch.org/whl/cu118) ;;
  cpu)   TORCH_INDEX_ARG=(--index-url https://download.pytorch.org/whl/cpu) ;;
esac

BOLTZ_PY=""
PROTENIX_PY=""
DIFFDOCK_PY=""

if [ "$TIER" = "standard" ] || [ "$TIER" = "pro" ]; then
  BOLTZ_VENV="$TARGET_HOME/venvs/boltz"
  if [ ! -x "$BOLTZ_VENV/bin/python" ]; then
    echo "  -> 配置隔离推理环境 boltz + ESM-2 (torch=$RESOLVED_CUDA)..."
    "$ENV_PY" -m venv "$BOLTZ_VENV"
    if ! ( "$BOLTZ_VENV/bin/pip" install --no-cache-dir "${TORCH_INDEX_ARG[@]}" torch && \
           "$BOLTZ_VENV/bin/pip" install --no-cache-dir "boltz>=2.0.0" "fair-esm>=2.0.0" ); then
      echo "  [警告] boltz 隔离环境安装失败，可在稍后手动重跑安装脚本补充。" >&2
      rm -rf "$BOLTZ_VENV"
    fi
  fi
  [ -x "$BOLTZ_VENV/bin/python" ] && BOLTZ_PY="$BOLTZ_VENV/bin/python"
fi

if [ "$TIER" = "pro" ]; then
  PROTENIX_VENV="$TARGET_HOME/venvs/protenix"
  if [ ! -x "$PROTENIX_VENV/bin/python" ]; then
    echo "  -> 配置隔离推理环境 protenix (torch=$RESOLVED_CUDA)..."
    "$ENV_PY" -m venv "$PROTENIX_VENV"
    if ! ( "$PROTENIX_VENV/bin/pip" install --no-cache-dir "${TORCH_INDEX_ARG[@]}" torch && \
           "$PROTENIX_VENV/bin/pip" install --no-cache-dir -r "$ROOT_DIR/backend/requirements-pro.txt" ); then
      echo "  [警告] protenix 隔离环境安装失败，Pro 将自动按降级策略运行。" >&2
      rm -rf "$PROTENIX_VENV"
    fi
  fi
  [ -x "$PROTENIX_VENV/bin/python" ] && PROTENIX_PY="$PROTENIX_VENV/bin/python"

  DIFFDOCK_VENV="$TARGET_HOME/venvs/diffdock"
  if [ ! -x "$DIFFDOCK_VENV/bin/python" ]; then
    echo "  -> 配置隔离推理环境 diffdock (torch=$RESOLVED_CUDA)..."
    "$ENV_PY" -m venv "$DIFFDOCK_VENV"
    if ! ( "$DIFFDOCK_VENV/bin/pip" install --no-cache-dir "${TORCH_INDEX_ARG[@]}" torch && \
           "$DIFFDOCK_VENV/bin/pip" install --no-cache-dir -r "$ROOT_DIR/backend/requirements-diffdock.txt" ); then
      echo "  [警告] diffdock 隔离环境安装失败，Pro 将自动按降级策略运行。" >&2
      rm -rf "$DIFFDOCK_VENV"
    fi
  fi
  [ -x "$DIFFDOCK_VENV/bin/python" ] && DIFFDOCK_PY="$DIFFDOCK_VENV/bin/python"
fi

# 4. 拉取模型与外部工具
if [ "$SKIP_MODELS" -eq 0 ]; then
  echo "[4/5] 按档位按需拉取第三方外部工具与权重 ($TIER)..."
  FETCH_RUN=("$ENV_PY" "$ROOT_DIR/scripts/fetch_models.py" --tier "$TIER" --target-dir "$TARGET_HOME")
  [ -n "$MIRROR_PREFIX" ] && FETCH_RUN+=(--mirror-prefix "$MIRROR_PREFIX")
  [ "$SKIP_GNINA" -eq 1 ] && FETCH_RUN+=(--skip-gnina)
  "${FETCH_RUN[@]}"
else
  echo "[4/5] 已跳过外部资产与权重拉取 (--skip-models)"
fi

# 5. 构建 Web 前端并写出 ~/.agrodock/env.sh + .agrodock_env
if [ "$SKIP_FRONTEND" -eq 0 ] && command -v npm >/dev/null 2>&1; then
  echo "[5/5] 安装并构建 Web 可视化前端..."
  (cd "$ROOT_DIR/frontend" && npm install --no-audit --no-fund && npm run build)
else
  echo "[5/5] 跳过前端构建（已传 --skip-frontend 或未找到 npm）"
fi

mkdir -p "$TARGET_HOME"
ENV_FILE="$TARGET_HOME/env.sh"
cat > "$ENV_FILE" <<EOF
# Auto-generated by AgroDock install.sh
export AGRODOCK_HOME="$TARGET_HOME"
export AGRODOCK_PYTHON="$ENV_PY"
export AGRODOCK_VALIDATION_PYTHON="$VAL_VENV/bin/python"
export PATH="$ENV_BIN_DIR:$TARGET_HOME/bin:\$PATH"
EOF
[ -n "$PLIP_BIN" ] && echo "export AGRODOCK_PLIP_BIN=\"$TARGET_HOME/bin/plip\"" >> "$ENV_FILE"
if [ -n "$BOLTZ_PY" ]; then
  echo "export AGRODOCK_BOLTZ_PYTHON=\"$BOLTZ_PY\"" >> "$ENV_FILE"
  echo "export AGRODOCK_ESMFOLD_PY=\"$BOLTZ_PY\"" >> "$ENV_FILE"
fi
[ -n "$PROTENIX_PY" ] && echo "export AGRODOCK_PROTENIX_PYTHON=\"$PROTENIX_PY\"" >> "$ENV_FILE"
[ -n "$DIFFDOCK_PY" ] && echo "export AGRODOCK_DIFFDOCK_PYTHON=\"$DIFFDOCK_PY\"" >> "$ENV_FILE"
[ -d "$TARGET_HOME/external/DiffDock-1.1" ] && echo "export AGRODOCK_DIFFDOCK_DIR=\"$TARGET_HOME/external/DiffDock-1.1\"" >> "$ENV_FILE"

cp "$ENV_FILE" "$ROOT_DIR/.agrodock_env"

echo ""
echo "安装完成！已生成环境配置文件: $ENV_FILE"
echo "运行自检与一键启动（无需手动传参）："
echo "  source \"$ENV_FILE\" && agrodock doctor"
echo "  bash \"$ROOT_DIR/scripts/start.sh\""
