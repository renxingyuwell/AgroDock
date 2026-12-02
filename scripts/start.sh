#!/usr/bin/env bash
# AgroDock 一键双端启动脚本（自动加载已安装环境并拉起 FastAPI :8196 + Next.js :3034）
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKEND_PORT="${AGRODOCK_BACKEND_PORT:-8196}"
FRONTEND_PORT="${AGRODOCK_FRONTEND_PORT:-3034}"
OPEN_BROWSER=0

# 自动加载 install.sh 写出的本地环境配置
if [ -f "$ROOT_DIR/.agrodock_env" ]; then
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.agrodock_env"
elif [ -f "${AGRODOCK_HOME:-$HOME/.agrodock}/env.sh" ]; then
  # shellcheck disable=SC1090
  source "${AGRODOCK_HOME:-$HOME/.agrodock}/env.sh"
fi

PYTHON_BIN="${AGRODOCK_PYTHON:-$(command -v python3)}"

while [ $# -gt 0 ]; do
  case "$1" in
    --python) PYTHON_BIN="${2:-$PYTHON_BIN}"; shift 2 ;;
    --backend-port) BACKEND_PORT="${2:-8196}"; shift 2 ;;
    --frontend-port) FRONTEND_PORT="${2:-3034}"; shift 2 ;;
    --open) OPEN_BROWSER=1; shift ;;
    -h|--help)
      echo "用法: $0 [--python /path/to/python] [--backend-port 8196] [--frontend-port 3034] [--open]"
      exit 0
      ;;
    *) echo "未知参数: $1" >&2; exit 2 ;;
  esac
done

PY_DIR="$(dirname "$PYTHON_BIN")"
TARGET_HOME="${AGRODOCK_HOME:-$HOME/.agrodock}"
export PATH="$PY_DIR:$TARGET_HOME/bin:$PATH"
export PYTHONPATH="$ROOT_DIR:$ROOT_DIR/backend"
export AGRODOCK_ROOT="$ROOT_DIR"
export AGRODOCK_API_TARGET="http://127.0.0.1:${BACKEND_PORT}"

cleanup() {
  [ -n "${BE_PID:-}" ] && kill "$BE_PID" 2>/dev/null || true
  [ -n "${FE_PID:-}" ] && kill "$FE_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "[AgroDock] 启动后端 API (:${BACKEND_PORT})..."
"$PYTHON_BIN" -m agrodock.cli serve --host 127.0.0.1 --port "$BACKEND_PORT" &
BE_PID=$!

for _ in $(seq 1 30); do
  if curl -fsS "http://127.0.0.1:${BACKEND_PORT}/health" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

if [ -d "$ROOT_DIR/frontend/node_modules" ] && command -v npm >/dev/null 2>&1; then
  echo "[AgroDock] 启动浏览器工作台 (:${FRONTEND_PORT})..."
  if [ -d "$ROOT_DIR/frontend/.next" ]; then
    (cd "$ROOT_DIR/frontend" && PORT="$FRONTEND_PORT" npx next start -p "$FRONTEND_PORT") &
  else
    (cd "$ROOT_DIR/frontend" && PORT="$FRONTEND_PORT" npx next dev -p "$FRONTEND_PORT") &
  fi
  FE_PID=$!
  URL="http://127.0.0.1:${FRONTEND_PORT}/"
  echo ""
  echo "========================================================"
  echo " AgroDock 已就绪！请在浏览器打开："
  echo "   工作台首页:   ${URL}"
  echo "   API 文档:     http://127.0.0.1:${BACKEND_PORT}/docs"
  echo " 按 Ctrl+C 停止全部服务"
  echo "========================================================"
  if [ "$OPEN_BROWSER" -eq 1 ]; then
    sleep 2
    if command -v xdg-open >/dev/null 2>&1; then
      xdg-open "$URL" >/dev/null 2>&1 || true
    elif command -v open >/dev/null 2>&1; then
      open "$URL" >/dev/null 2>&1 || true
    fi
  fi
else
  echo "[AgroDock] 后端 API 已就绪: http://127.0.0.1:${BACKEND_PORT}/docs（未检测到 frontend/node_modules 或 npm，仅启动后端）"
fi

wait
