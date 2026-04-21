#!/usr/bin/env bash
# Crypto Prediction Pricer — one-command runner
#
# Usage:
#   ./run.sh                   # interactive menu
#   ./run.sh setup             # install deps, verify env
#   ./run.sh check             # API status check
#   ./run.sh pricer            # run pricer once (full, with Deribit)
#   ./run.sh fast              # run pricer once (fast, no Deribit)
#   ./run.sh paper             # run one paper trading cycle
#   ./run.sh status            # show paper trading status
#   ./run.sh dashboard         # start web dashboard on :8080
#   ./run.sh loop              # continuous paper trading (30-min intervals)
#   ./run.sh reset             # wipe paper account and start fresh

set -e

# --- Colors ---
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
BLUE='\033[0;34m'
BOLD='\033[1m'
NC='\033[0m'  # No Color

# --- Paths ---
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

# --- Helpers ---
header() {
    echo ""
    echo -e "${BOLD}${BLUE}============================================================${NC}"
    echo -e "${BOLD}${BLUE}  $1${NC}"
    echo -e "${BOLD}${BLUE}============================================================${NC}"
    echo ""
}

ok()    { echo -e "${GREEN}✓${NC} $1"; }
warn()  { echo -e "${YELLOW}⚠${NC} $1"; }
err()   { echo -e "${RED}✗${NC} $1"; }

load_env() {
    if [ -f ".env" ]; then
        set -a
        # shellcheck disable=SC1091
        source .env
        set +a
        ok ".env loaded"
    else
        warn ".env not found — Kalshi will be disabled (OK, Kalshi books are empty anyway)"
    fi
}

check_python() {
    if ! command -v python3 >/dev/null 2>&1; then
        err "python3 not found. Install it first: https://www.python.org/downloads/"
        exit 1
    fi
    local version
    version=$(python3 -c 'import sys; print("{}.{}".format(sys.version_info.major, sys.version_info.minor))')
    ok "python3 $version"
}

check_deps() {
    local missing=()
    for pkg in requests cryptography flask; do
        if ! python3 -c "import $pkg" 2>/dev/null; then
            missing+=("$pkg")
        fi
    done
    if [ ${#missing[@]} -gt 0 ]; then
        warn "Missing: ${missing[*]}"
        echo "  Installing..."
        python3 -m pip install --quiet "${missing[@]}"
        ok "Installed ${missing[*]}"
    else
        ok "All dependencies present (requests, cryptography, flask)"
    fi
}

# --- Commands ---

cmd_setup() {
    header "Setup"
    check_python
    check_deps
    load_env

    if [ ! -f ".secrets/kalshi-private-key.pem" ]; then
        warn "No Kalshi private key in .secrets/"
        echo "    (That's fine — Kalshi crypto books are currently empty)"
    else
        ok "Kalshi private key present"
    fi

    if [ ! -f "pricer.db" ]; then
        warn "No database yet — it'll be created on first run"
    else
        local size
        size=$(wc -c < pricer.db | tr -d ' ')
        ok "Database exists ($(printf "%'d" "$size") bytes)"
    fi

    echo ""
    echo -e "${BOLD}Setup complete.${NC} Try:"
    echo "  ./run.sh check      # test all APIs"
    echo "  ./run.sh paper      # run a paper trading cycle"
    echo "  ./run.sh dashboard  # open the web dashboard"
}

cmd_check() {
    header "API Status Check"
    load_env >/dev/null 2>&1 || true
    python3 status_check.py 2>&1 | grep -v "NotOpenSSLWarning\|warnings.warn\|urllib3 v2"
}

cmd_pricer() {
    header "Running pricer (full, with Deribit)"
    load_env >/dev/null 2>&1 || true
    python3 main.py 2>&1 | grep -v "NotOpenSSLWarning\|warnings.warn\|urllib3 v2"
}

cmd_fast() {
    header "Running pricer (fast, no Deribit)"
    load_env >/dev/null 2>&1 || true
    python3 main.py --fast 2>&1 | grep -v "NotOpenSSLWarning\|warnings.warn\|urllib3 v2"
}

cmd_paper() {
    header "Running paper trading cycle"
    load_env >/dev/null 2>&1 || true
    python3 main.py --paper 2>&1 | grep -v "NotOpenSSLWarning\|warnings.warn\|urllib3 v2"
}

cmd_status() {
    header "Paper Trading Status"
    python3 main.py --paper-status 2>&1 | grep -v "NotOpenSSLWarning\|warnings.warn\|urllib3 v2"
}

cmd_dashboard() {
    header "Starting dashboard"
    load_env >/dev/null 2>&1 || true
    echo "  Dashboard:  http://localhost:8080"
    echo "  Press Ctrl+C to stop"
    echo ""
    python3 dashboard.py 2>&1 | grep -v "NotOpenSSLWarning\|warnings.warn\|urllib3 v2"
}

cmd_loop() {
    header "Continuous paper trading (30 min intervals)"
    load_env >/dev/null 2>&1 || true
    echo "  Press Ctrl+C to stop"
    echo ""
    while true; do
        echo ""
        echo -e "${BLUE}[$(date '+%Y-%m-%d %H:%M:%S')] Running cycle...${NC}"
        python3 main.py --paper 2>&1 | grep -v "NotOpenSSLWarning\|warnings.warn\|urllib3 v2"
        echo ""
        echo -e "${YELLOW}Sleeping 30 minutes...${NC}"
        sleep 1800
    done
}

cmd_reset() {
    header "Reset paper trading account"
    read -p "This wipes ALL paper positions and account history. Continue? [yes/NO]: " confirm
    if [ "$confirm" = "yes" ]; then
        python3 -c "from paper_trader import reset_paper_account; reset_paper_account()"
        ok "Paper account reset to \$1,000"
    else
        echo "Cancelled."
    fi
}

cmd_menu() {
    header "Crypto Prediction Market Pricer"
    echo "  What do you want to do?"
    echo ""
    echo "    1) Setup        — install deps, verify env"
    echo "    2) Check APIs   — test all data source connections"
    echo "    3) Run pricer   — full pipeline with Deribit (1-2 min)"
    echo "    4) Run fast     — skip Deribit (10 sec)"
    echo "    5) Paper trade  — one cycle: price, enter, mark-to-market"
    echo "    6) Status       — show paper trading account summary"
    echo "    7) Dashboard    — start web UI at http://localhost:8080"
    echo "    8) Loop         — continuous paper trading every 30 min"
    echo "    9) Reset        — wipe paper account, start fresh"
    echo "    0) Quit"
    echo ""
    read -p "  Choice [0-9]: " choice
    echo ""
    case "$choice" in
        1) cmd_setup ;;
        2) cmd_check ;;
        3) cmd_pricer ;;
        4) cmd_fast ;;
        5) cmd_paper ;;
        6) cmd_status ;;
        7) cmd_dashboard ;;
        8) cmd_loop ;;
        9) cmd_reset ;;
        0|q|Q|"") echo "Bye."; exit 0 ;;
        *) err "Invalid choice: $choice"; exit 1 ;;
    esac
}

# --- Entry point ---

case "${1:-menu}" in
    setup)     cmd_setup ;;
    check)     cmd_check ;;
    pricer)    cmd_pricer ;;
    fast)      cmd_fast ;;
    paper)     cmd_paper ;;
    status)    cmd_status ;;
    dashboard) cmd_dashboard ;;
    loop)      cmd_loop ;;
    reset)     cmd_reset ;;
    menu)      cmd_menu ;;
    help|-h|--help)
        cat <<'USAGE'
Usage:
  ./run.sh                   interactive menu
  ./run.sh setup             install deps, verify env
  ./run.sh check             API status check
  ./run.sh pricer            run pricer once (full, with Deribit)
  ./run.sh fast              run pricer once (fast, no Deribit)
  ./run.sh paper             run one paper trading cycle
  ./run.sh status            show paper trading status
  ./run.sh dashboard         start web dashboard on :8080
  ./run.sh loop              continuous paper trading (30-min intervals)
  ./run.sh reset             wipe paper account and start fresh
USAGE
        ;;
    *)
        err "Unknown command: $1"
        echo "Try: ./run.sh help"
        exit 1
        ;;
esac
