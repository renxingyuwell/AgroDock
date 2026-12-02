#!/usr/bin/env bash
# AgroDock 容器统一启动入口：防 /data 挂载遮蔽内置工具 + 按需断点续传大模型权重 + 双端拉起
set -euo pipefail

DATA_DIR="${AGRODOCK_HOME:-/data}"
TOOLS_DIR="${AGRODOCK_TOOLS_DIR:-/opt/agrodock/tools}"
PROFILE="${AGRODOCK_PROFILE:-fast}"
AUTO_FETCH="${AGRODOCK_AUTO_FETCH_MODELS:-1}"
FRONTEND_DIR="${AGRODOCK_FRONTEND_DIST:-/app/frontend_dist}"
APP_DIR="${AGRODOCK_ROOT:-/app}"
BACKEND_PORT="${AGRODOCK_BACKEND_PORT:-8196}"
FRONTEND_PORT="${AGRODOCK_FRONTEND_PORT:-3034}"

mkdir -p "$DATA_DIR/workspace/results" "$DATA_DIR/models" "$DATA_DIR/external" "$DATA_DIR/bin" 2>/dev/null || true

# 将镜像内置的 Fast 工具（不受宿主机 /data 挂载遮蔽）软链至 /data，避免重复下载 2.1 GB
if [ -x "$TOOLS_DIR/bin/gnina" ] && [ ! -e "$DATA_DIR/bin/gnina" ]; then
  ln -sf "$TOOLS_DIR/bin/gnina" "$DATA_DIR/bin/gnina" 2>/dev/null || true
fi
if [ -d "$TOOLS_DIR/external/p2rank_2.5.1" ] && [ ! -e "$DATA_DIR/external/p2rank_2.5.1" ]; then
  ln -sf "$TOOLS_DIR/external/p2rank_2.5.1" "$DATA_DIR/external/p2rank_2.5.1" 2>/dev/null || true
fi

# Standard / Pro 档首次启动时若缺少权重，自动从官方源（或 AGRODOCK_MIRROR_PREFIX）断点续传拉取至持久 /data
if [ "$AUTO_FETCH" != "0" ] && { [ "$PROFILE" = "standard" ] || [ "$PROFILE" = "pro" ]; }; then
  echo "[AgroDock Entrypoint] 检查 ${PROFILE} 档模型权重与外置工具 ($DATA_DIR)..."
  FETCH_ARGS=(--tier "$PROFILE" --target-dir "$DATA_DIR")
  if [ -n "${AGRODOCK_MIRROR_PREFIX:-}" ]; then
    FETCH_ARGS+=(--mirror-prefix "$AGRODOCK_MIRROR_PREFIX")
  fi
  python "$APP_DIR/scripts/fetch_models.py" "${FETCH_ARGS[@]}"
fi

# 若调用方显式传入自定义命令（如 Apptainer 批处理或调试），直接透传执行
if [ "$#" -gt 0 ]; then
  exec "$@"
fi

if [ -d "$FRONTEND_DIR" ] && command -v node >/dev/null 2>&1; then
  (
    cd "$FRONTEND_DIR" && \
    HOSTNAME=0.0.0.0 PORT="$FRONTEND_PORT" AGRODOCK_API_TARGET="http://127.0.0.1:${BACKEND_PORT}" \
    node server.js
  ) &
fi

cd "$APP_DIR"
exec python -m agrodock.cli serve --host 0.0.0.0 --port "$BACKEND_PORT"
