#!/usr/bin/env bash
# ReportAnchor 통합 로컬 웹앱 원클릭 실행기 (macOS / Linux 호환, bash 3.2+)
# 표·그림 추출은 .env의 REPORTANCHOR_PDF_EXTRACTOR=table-figure와 Docling이 설치된 REPORTANCHOR_VLM_PYTHON으로 설정합니다.

set -euo pipefail

# Finder 더블클릭(.command) 시 Homebrew / uv 경로를 항상 포함
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

PORT=8765
PORT_EXPLICIT=0
NO_BROWSER=0
REBUILD_FRONTEND=0
PAUSE_ON_ERROR=0

while [ $# -gt 0 ]; do
  case "$1" in
    --port|-p)
      if [ $# -lt 2 ]; then
        echo "[실행 오류] --port 뒤에 포트 번호를 입력해 주세요." >&2
        exit 1
      fi
      PORT="$2"
      PORT_EXPLICIT=1
      shift 2
      ;;
    --no-browser)
      NO_BROWSER=1
      shift
      ;;
    --rebuild-frontend)
      REBUILD_FRONTEND=1
      shift
      ;;
    --pause-on-error)
      PAUSE_ON_ERROR=1
      shift
      ;;
    --help|-h)
      cat <<'EOF'
사용법: ./prototype/start-local.sh [옵션]
  --port, -p <포트>    서버 포트 지정 (기본값: 8765, 충돌 시 자동 전환)
  --no-browser         브라우저 자동 열기 생략
  --rebuild-frontend   React 웹 화면 강제 재빌드
  --pause-on-error     오류 시 터미널 창 대기 (Finder 더블클릭용)
EOF
      exit 0
      ;;
    *)
      echo "[실행 오류] 알 수 없는 옵션입니다: $1" >&2
      exit 1
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"       # prototype/
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"         # repo root
FRONTEND="$SCRIPT_DIR/frontend"
BACKEND="$SCRIPT_DIR/backend"
PYTHON="$REPO_ROOT/.venv/bin/python"
OPENER_PID=""

cleanup() {
  if [ -n "$OPENER_PID" ] && kill -0 "$OPENER_PID" 2>/dev/null; then
    kill "$OPENER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

fail() {
  echo "" >&2
  echo "[실행 오류] $1" >&2
  if [ "$PAUSE_ON_ERROR" -eq 1 ]; then
    echo "" >&2
    printf "계속하려면 Enter 키를 누르세요..." >&2
    read -r _ || true
  fi
  exit 1
}

open_url() {
  local target="$1"
  if command -v open >/dev/null 2>&1; then
    open "$target" >/dev/null 2>&1 || true
  elif command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$target" >/dev/null 2>&1 || true
  fi
}

is_reportanchor_health() {
  local url="$1"
  if command -v curl >/dev/null 2>&1; then
    curl -fsS --max-time 2 "$url" 2>/dev/null | grep -q '"ok"[[:space:]]*:[[:space:]]*true'
    return $?
  fi
  return 1
}

is_port_in_use() {
  local check_port="$1"
  if command -v lsof >/dev/null 2>&1; then
    lsof -nP -iTCP:"$check_port" -sTCP:LISTEN >/dev/null 2>&1
    return $?
  elif command -v nc >/dev/null 2>&1; then
    nc -z 127.0.0.1 "$check_port" >/dev/null 2>&1
    return $?
  fi
  return 1
}

ENV_COUNT=0
load_dotenv() {
  local env_file="$1"
  ENV_COUNT=0
  [ -f "$env_file" ] || return 0
  while IFS= read -r raw_line || [ -n "$raw_line" ]; do
    # CRLF 대비
    raw_line="${raw_line%$'\r'}"
    # 앞뒤 공백 제거
    local line
    line="$(printf '%s' "$raw_line" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//')"
    case "$line" in
      ""|\#*) continue ;;
    esac
    case "$line" in
      *=*)
        local key="${line%%=*}"
        local val="${line#*=}"
        key="$(printf '%s' "$key" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//')"
        val="$(printf '%s' "$val" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//')"
        # 안전한 변수명만 허용
        if printf '%s' "$key" | grep -Eq '^[A-Za-z_][A-Za-z0-9_]*$'; then
          case "$val" in
            \"*\") val="${val#\"}"; val="${val%\"}" ;;
            \'*\') val="${val#\'}"; val="${val%\'}" ;;
          esac
          if [ -z "${!key:-}" ]; then
            export "$key=$val"
            ENV_COUNT=$((ENV_COUNT + 1))
          fi
        fi
        ;;
    esac
  done < "$env_file"
  return 0
}

frontend_needs_build() {
  local index_html="$FRONTEND/dist/index.html"
  if [ "$REBUILD_FRONTEND" -eq 1 ] || [ ! -f "$index_html" ]; then
    return 0
  fi
  if [ -d "$FRONTEND/src" ]; then
    if [ -n "$(find "$FRONTEND/src" -type f -newer "$index_html" -print -quit 2>/dev/null)" ]; then
      return 0
    fi
  fi
  return 1
}

venv_ready() {
  [ -x "$PYTHON" ] || return 1
  "$PYTHON" -c "import sys, fastapi, uvicorn, pymupdf, kiwipiepy, langgraph; assert sys.version_info >= (3, 13); sys.platform != 'darwin' or __import__('keyring')" >/dev/null 2>&1
}

echo ""
echo "======================================================"
echo "  ReportAnchor 로컬 AI 보고서 검토 웹앱 (원클릭 실행)"
echo "======================================================"

# 1. 선택 .env 로드 및 포트 결정
load_dotenv "$REPO_ROOT/.env"
if [ "$ENV_COUNT" -gt 0 ]; then
  echo "[1/4] .env 파일에서 환경 설정 ${ENV_COUNT}건을 불러왔습니다."
else
  echo "[1/4] 실행 환경과 포트를 확인합니다..."
fi

if [ "$PORT_EXPLICIT" -eq 0 ] && [ -n "${REPORTANCHOR_PORT:-}" ]; then
  if printf '%s' "$REPORTANCHOR_PORT" | grep -Eq '^[0-9]+$' && [ "$REPORTANCHOR_PORT" -ge 1024 ] && [ "$REPORTANCHOR_PORT" -le 65535 ]; then
    PORT="$REPORTANCHOR_PORT"
  fi
fi

URL="http://127.0.0.1:$PORT"
HEALTH_URL="$URL/api/health"

if is_reportanchor_health "$HEALTH_URL"; then
  echo "ReportAnchor가 이미 실행 중입니다: $URL"
  [ "$NO_BROWSER" -eq 0 ] && open_url "$URL"
  exit 0
fi

if is_port_in_use "$PORT"; then
  ORIG_PORT="$PORT"
  FOUND=0
  cand=$((PORT + 1))
  max_port=$((PORT + 10))
  while [ "$cand" -le "$max_port" ]; do
    if is_reportanchor_health "http://127.0.0.1:$cand/api/health"; then
      echo "ReportAnchor가 포트 $cand 에서 이미 실행 중입니다: http://127.0.0.1:$cand"
      [ "$NO_BROWSER" -eq 0 ] && open_url "http://127.0.0.1:$cand"
      exit 0
    fi
    if ! is_port_in_use "$cand"; then
      PORT="$cand"
      FOUND=1
      break
    fi
    cand=$((cand + 1))
  done
  if [ "$FOUND" -eq 0 ]; then
    fail "포트 ${ORIG_PORT}~${max_port}이 모두 사용 중입니다. --port 옵션으로 다른 포트를 지정해 주세요."
  fi
  URL="http://127.0.0.1:$PORT"
  HEALTH_URL="$URL/api/health"
  echo "  (안내) 포트 ${ORIG_PORT}을 다른 프로그램이 사용 중이어서 포트 ${PORT}로 자동 전환합니다."
fi

# 2. 프론트엔드 빌드 확인
INDEX_HTML="$FRONTEND/dist/index.html"
if frontend_needs_build; then
  if ! command -v npm >/dev/null 2>&1; then
    if [ -f "$INDEX_HTML" ] && [ "$REBUILD_FRONTEND" -eq 0 ]; then
      echo "[2/4] npm이 없어 기존 빌드된 UI(dist)를 그대로 사용합니다."
    else
      fail "Node.js(npm)를 찾을 수 없습니다. macOS에서는 'brew install node' 또는 https://nodejs.org 에서 LTS 버전을 설치해 주세요."
    fi
  else
    echo "[2/4] 웹 화면(React)을 빌드합니다..."
    (
      cd "$FRONTEND"
      if [ ! -d "$FRONTEND/node_modules" ]; then
        echo "  프론트엔드 패키지를 설치합니다 (npm ci)..."
        npm ci --no-audit --no-fund
      fi
      npm run build
    ) || fail "프론트엔드 빌드에 실패했습니다."
  fi
else
  echo "[2/4] 웹 화면(dist)이 최신 상태입니다."
fi

# 3. 루트 Python 3.13 가상환경 (uv)
if ! venv_ready; then
  if ! command -v uv >/dev/null 2>&1; then
    fail "uv를 찾을 수 없습니다. macOS에서는 'brew install uv' 또는 'curl -LsSf https://astral.sh/uv/install.sh | sh' 로 설치해 주세요."
  fi
  echo "[3/4] 루트 Python 3.13 가상환경을 구성합니다 (uv sync --locked)..."
  (
    cd "$REPO_ROOT"
    uv sync --locked --python 3.13
  ) || fail "Python 3.13 가상환경 구성(uv sync)에 실패했습니다."
else
  echo "[3/4] Python 3.13 가상환경(.venv) 준비 완료."
fi

# 4. 서버 준비 시 브라우저 자동 열기 + 데몬 실행
echo "[4/4] 로컬 웹 서버를 시작합니다: $URL"
echo "  • 종료하려면 이 창에서 Ctrl+C 를 누르거나 창을 닫으세요."
echo "  • 브라우저가 열리지 않으면 위 주소를 직접 복사해 접속하세요."
echo ""

if [ "$NO_BROWSER" -eq 0 ]; then
  (
    i=0
    while [ "$i" -lt 160 ]; do
      if is_reportanchor_health "$HEALTH_URL"; then
        open_url "$URL"
        exit 0
      fi
      sleep 0.25
      i=$((i + 1))
    done
  ) &
  OPENER_PID=$!
fi

export REPORTANCHOR_PORT="$PORT"
cd "$BACKEND"
"$PYTHON" -m reportanchor || fail "서버가 비정상 종료되었습니다."
