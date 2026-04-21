"""
Web dashboard for the paper trading engine.

Inspired by your friend's Kalshi bot dashboard. Shows:
  - Overview: Total account value, cash, deployed, win rate, Sharpe, drawdown
  - Trades: All paper positions (open and closed) with P&L
  - Signals: Breakdown of performance by signal source (Deribit, structural, etc.)
  - Performance: Account value chart + cycle history

Usage:
    python3 dashboard.py                 # serve on localhost:8080
    python3 dashboard.py --port 5000     # custom port
    python3 dashboard.py --host 0.0.0.0  # bind all interfaces

Dependencies: flask (install with `pip3 install flask`)
"""

import argparse
import json
from datetime import datetime, timezone

from flask import Flask, jsonify, render_template_string

from persistence import get_db, DB_PATH, get_backtest_runs, get_backtest_trades
from paper_trader import (
    get_performance_metrics,
    get_account_history,
    get_open_positions,
    STARTING_BANKROLL,
)


app = Flask(__name__)


# ---------------------------------------------------------------------------
# HTML template
# ---------------------------------------------------------------------------

DASHBOARD_HTML = """
<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Crypto Prediction Pricer — Dashboard</title>
    <style>
        body {
            font-family: -apple-system, system-ui, sans-serif;
            background: #0f1419;
            color: #e8ecef;
            margin: 0;
            padding: 0;
        }
        .header {
            background: #1a1f2e;
            padding: 16px 32px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            border-bottom: 1px solid #2a3045;
        }
        .header-left { display: flex; align-items: center; gap: 16px; }
        .header-logo {
            width: 40px; height: 40px;
            background: #2d5ef0;
            border-radius: 8px;
            display: flex; align-items: center; justify-content: center;
            font-weight: bold;
        }
        .brand { font-size: 20px; font-weight: 600; }
        .paper-badge {
            background: #1e3a5f;
            color: #7ab8ff;
            padding: 4px 10px;
            border-radius: 4px;
            font-size: 12px;
            font-weight: 600;
        }
        .tabs {
            display: flex;
            gap: 24px;
            margin-left: 40px;
        }
        .tab {
            color: #9ca7b8;
            cursor: pointer;
            padding: 8px 0;
            border-bottom: 2px solid transparent;
            font-size: 14px;
        }
        .tab.active { color: #4fc3a1; border-bottom-color: #4fc3a1; }
        .updated { color: #6b7280; font-size: 12px; }
        .container {
            padding: 24px 32px;
            max-width: 1400px;
            margin: 0 auto;
        }
        .status-bar {
            background: #1a1f2e;
            padding: 14px 20px;
            border-radius: 8px;
            margin-bottom: 24px;
            display: flex;
            gap: 32px;
            align-items: center;
        }
        .status-running {
            color: #4fc3a1;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .status-dot {
            width: 8px; height: 8px;
            background: #4fc3a1;
            border-radius: 50%;
        }
        .status-label { color: #6b7280; font-size: 13px; }
        .status-value { color: #e8ecef; font-weight: 500; }
        .metrics-grid {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 16px;
            margin-bottom: 24px;
        }
        .metric-card {
            background: #1a1f2e;
            padding: 20px;
            border-radius: 8px;
            border: 1px solid #2a3045;
        }
        .metric-label {
            color: #6b7280;
            font-size: 11px;
            text-transform: uppercase;
            letter-spacing: 0.8px;
            margin-bottom: 8px;
        }
        .metric-value {
            font-size: 32px;
            font-weight: 700;
        }
        .metric-sub {
            color: #6b7280;
            font-size: 12px;
            margin-top: 4px;
        }
        .value-positive { color: #4fc3a1; }
        .value-negative { color: #ef5b6b; }
        .value-neutral { color: #e8ecef; }
        .value-warning { color: #f4c430; }
        .section {
            background: #1a1f2e;
            padding: 24px;
            border-radius: 8px;
            margin-bottom: 24px;
            border: 1px solid #2a3045;
        }
        .section-title {
            font-size: 16px;
            font-weight: 600;
            margin-bottom: 4px;
        }
        .section-subtitle {
            color: #6b7280;
            font-size: 13px;
            margin-bottom: 16px;
        }
        table {
            width: 100%;
            border-collapse: collapse;
        }
        th {
            text-align: left;
            color: #6b7280;
            font-size: 11px;
            text-transform: uppercase;
            letter-spacing: 0.8px;
            padding: 10px 12px;
            border-bottom: 1px solid #2a3045;
        }
        td {
            padding: 12px;
            border-bottom: 1px solid #232838;
            font-size: 13px;
        }
        tr:last-child td { border-bottom: none; }
        .signal-badge {
            padding: 3px 8px;
            border-radius: 4px;
            font-size: 11px;
            font-weight: 600;
        }
        .signal-deribit { background: #2d5ef0; color: white; }
        .signal-structural { background: #9333ea; color: white; }
        .signal-cross_platform_arb { background: #f59e0b; color: white; }
        .signal-cross_market { background: #06b6d4; color: white; }
        .signal-midpoint { background: #4b5563; color: #d1d5db; }
        .signal-unknown { background: #4b5563; color: #d1d5db; }
        .side-yes { color: #4fc3a1; font-weight: 600; }
        .side-no { color: #ef5b6b; font-weight: 600; }
        #chart-container { width: 100%; height: 320px; }
        .empty {
            text-align: center;
            color: #6b7280;
            padding: 40px;
        }
    </style>
</head>
<body>
    <div class="header">
        <div class="header-left">
            <div class="header-logo">P</div>
            <div class="brand">Pricer</div>
            <div class="paper-badge">PAPER</div>
            <div class="tabs">
                <div class="tab active">Overview</div>
                <div class="tab">Trades</div>
                <div class="tab">Signals</div>
                <div class="tab">Performance</div>
                <div class="tab" onclick="loadBacktest()">Backtest</div>
            </div>
        </div>
        <div class="updated">Updated <span id="updated-time">—</span></div>
    </div>

    <div class="container">
        <div class="status-bar">
            <div class="status-running">
                <div class="status-dot"></div>
                <span>Paper Trading</span>
            </div>
            <div><span class="status-label">Mode:</span> <span class="status-value">Paper</span></div>
            <div><span class="status-label">Cycles:</span> <span class="status-value" id="cycles-count">0</span></div>
            <div><span class="status-label">Value:</span> <span class="status-value" id="status-value">$0</span></div>
        </div>

        <div class="metrics-grid">
            <div class="metric-card">
                <div class="metric-label">Total Account Value</div>
                <div class="metric-value value-neutral" id="total-value">$0</div>
                <div class="metric-sub" id="pnl-vs-start">—</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Cash</div>
                <div class="metric-value" style="color: #7ab8ff" id="cash-value">$0</div>
                <div class="metric-sub" id="deployed-sub">—</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Win Rate</div>
                <div class="metric-value value-positive" id="win-rate">0%</div>
                <div class="metric-sub" id="wl-sub">— resolved</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Sharpe Ratio</div>
                <div class="metric-value" id="sharpe-value">0.00</div>
                <div class="metric-sub">target &gt;1.5</div>
            </div>
        </div>

        <div class="metrics-grid">
            <div class="metric-card">
                <div class="metric-label">Open Positions</div>
                <div class="metric-value value-neutral" id="open-count">0</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Max Drawdown</div>
                <div class="metric-value value-negative" id="max-dd">0.0%</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Avg Win</div>
                <div class="metric-value value-positive" id="avg-win">$0.00</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Avg Loss</div>
                <div class="metric-value value-negative" id="avg-loss">$0.00</div>
            </div>
        </div>

        <div class="section">
            <div class="section-title">Account Value Over Time</div>
            <div class="section-subtitle">mark-to-market (best bid for open positions)</div>
            <canvas id="chart-container"></canvas>
        </div>

        <div class="section">
            <div class="section-title">Open Positions</div>
            <div class="section-subtitle">mark-to-market unrealized P&amp;L</div>
            <table>
                <thead>
                    <tr>
                        <th>Market</th>
                        <th>Signal</th>
                        <th>Side</th>
                        <th>Entry</th>
                        <th>Mark</th>
                        <th>Capital</th>
                        <th>Unrealized</th>
                        <th>Confidence</th>
                    </tr>
                </thead>
                <tbody id="open-positions-body">
                    <tr><td colspan="8" class="empty">No open positions</td></tr>
                </tbody>
            </table>
        </div>

        <div class="section">
            <div class="section-title">Performance by Signal Source</div>
            <div class="section-subtitle">Which signal types are actually making money?</div>
            <table>
                <thead>
                    <tr>
                        <th>Signal Source</th>
                        <th>Open</th>
                        <th>Closed</th>
                        <th>Win Rate</th>
                        <th>Total P&amp;L</th>
                        <th>Avg Confidence</th>
                    </tr>
                </thead>
                <tbody id="signal-breakdown-body">
                    <tr><td colspan="6" class="empty">No signal data yet</td></tr>
                </tbody>
            </table>
        </div>

        <div class="section">
            <div class="section-title">Closed Positions</div>
            <div class="section-subtitle">realized P&amp;L, last 20</div>
            <table>
                <thead>
                    <tr>
                        <th>Market</th>
                        <th>Signal</th>
                        <th>Side</th>
                        <th>Entry</th>
                        <th>Exit</th>
                        <th>P&amp;L</th>
                    </tr>
                </thead>
                <tbody id="closed-positions-body">
                    <tr><td colspan="6" class="empty">No closed positions yet</td></tr>
                </tbody>
            </table>
        </div>

        <div class="section" id="backtest-section" style="display:none">
            <div class="section-title">Backtest History</div>
            <div class="section-subtitle">simulated fractional Kelly on resolved markets</div>
            <div id="backtest-content"><p class="empty">Loading...</p></div>
        </div>
    </div>

    <script>
    function fmtMoney(v) {
        if (v == null) return '—';
        const sign = v < 0 ? '-' : '';
        return sign + '$' + Math.abs(v).toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2});
    }
    function fmtSignedMoney(v) {
        if (v == null) return '—';
        const sign = v >= 0 ? '+' : '-';
        return sign + '$' + Math.abs(v).toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2});
    }
    function fmtPct(v) { if (v == null) return '—'; return (v * 100).toFixed(1) + '%'; }
    function colorClass(v) {
        if (v == null || v === 0) return 'value-neutral';
        return v > 0 ? 'value-positive' : 'value-negative';
    }

    function drawChart(history) {
        const canvas = document.getElementById('chart-container');
        const ctx = canvas.getContext('2d');
        const rect = canvas.getBoundingClientRect();
        canvas.width = rect.width * window.devicePixelRatio;
        canvas.height = 320 * window.devicePixelRatio;
        ctx.scale(window.devicePixelRatio, window.devicePixelRatio);
        const w = rect.width;
        const h = 320;

        ctx.fillStyle = '#1a1f2e';
        ctx.fillRect(0, 0, w, h);

        if (!history || history.length < 2) {
            ctx.fillStyle = '#6b7280';
            ctx.font = '14px sans-serif';
            ctx.textAlign = 'center';
            ctx.fillText('Need at least 2 cycles to draw chart', w/2, h/2);
            return;
        }

        const values = history.map(h => h.total_value);
        const minV = Math.min(...values, 1000) * 0.95;
        const maxV = Math.max(...values, 1000) * 1.05;
        const padX = 60, padY = 30;

        // Axis labels
        ctx.fillStyle = '#6b7280';
        ctx.font = '11px sans-serif';
        ctx.textAlign = 'right';
        for (let i = 0; i <= 4; i++) {
            const y = padY + (h - padY * 2) * i / 4;
            const v = maxV - (maxV - minV) * i / 4;
            ctx.fillText('$' + v.toFixed(0), padX - 8, y + 4);
            ctx.strokeStyle = '#232838';
            ctx.beginPath();
            ctx.moveTo(padX, y);
            ctx.lineTo(w - 20, y);
            ctx.stroke();
        }

        // Line
        ctx.strokeStyle = '#ef5b6b';
        ctx.fillStyle = 'rgba(239, 91, 107, 0.1)';
        ctx.lineWidth = 2;
        ctx.beginPath();
        history.forEach((pt, i) => {
            const x = padX + (w - padX - 20) * i / (history.length - 1);
            const y = padY + (h - padY * 2) * (1 - (pt.total_value - minV) / (maxV - minV));
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
        });
        ctx.stroke();
        // Fill under
        ctx.lineTo(padX + (w - padX - 20), h - padY);
        ctx.lineTo(padX, h - padY);
        ctx.closePath();
        ctx.fill();

        // Starting value reference line
        const startY = padY + (h - padY * 2) * (1 - (1000 - minV) / (maxV - minV));
        ctx.strokeStyle = '#4b5563';
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(padX, startY);
        ctx.lineTo(w - 20, startY);
        ctx.stroke();
        ctx.setLineDash([]);
    }

    async function refresh() {
        const [metrics, open, closed, signals, history] = await Promise.all([
            fetch('/api/metrics').then(r => r.json()),
            fetch('/api/positions/open').then(r => r.json()),
            fetch('/api/positions/closed').then(r => r.json()),
            fetch('/api/signals').then(r => r.json()),
            fetch('/api/history').then(r => r.json()),
        ]);

        document.getElementById('updated-time').textContent = new Date().toLocaleTimeString();
        document.getElementById('cycles-count').textContent = '#' + metrics.cycles_run;
        document.getElementById('status-value').textContent = fmtMoney(metrics.current_value);

        // Metrics
        const totalEl = document.getElementById('total-value');
        totalEl.textContent = fmtMoney(metrics.current_value);
        totalEl.className = 'metric-value ' + colorClass(metrics.pnl_vs_start);
        document.getElementById('pnl-vs-start').textContent =
            fmtSignedMoney(metrics.pnl_vs_start) + ' vs $' + Math.round(""" + str(int(STARTING_BANKROLL)) + """) + ' start';

        document.getElementById('cash-value').textContent = fmtMoney(metrics.current_cash);
        document.getElementById('deployed-sub').textContent =
            fmtMoney(metrics.deployed) + ' in ' + metrics.open_positions + ' open positions';

        const winRateEl = document.getElementById('win-rate');
        winRateEl.textContent = Math.round(metrics.win_rate * 100) + '%';
        winRateEl.className = 'metric-value ' + (metrics.win_rate >= 0.55 ? 'value-positive' : metrics.win_rate >= 0.45 ? 'value-warning' : 'value-negative');
        document.getElementById('wl-sub').textContent =
            metrics.total_closed + ' resolved · target &gt;55%';

        const sharpeEl = document.getElementById('sharpe-value');
        sharpeEl.textContent = metrics.sharpe_ratio.toFixed(2);
        sharpeEl.className = 'metric-value ' + (metrics.sharpe_ratio >= 1.5 ? 'value-positive' : metrics.sharpe_ratio >= 0 ? 'value-warning' : 'value-negative');

        document.getElementById('open-count').textContent = metrics.open_positions;
        document.getElementById('max-dd').textContent = (metrics.max_drawdown * 100).toFixed(1) + '%';
        document.getElementById('avg-win').textContent = fmtSignedMoney(metrics.avg_win);
        document.getElementById('avg-loss').textContent = fmtSignedMoney(metrics.avg_loss);

        // Chart
        drawChart(history);

        // Open positions
        const openBody = document.getElementById('open-positions-body');
        if (open.length === 0) {
            openBody.innerHTML = '<tr><td colspan="8" class="empty">No open positions</td></tr>';
        } else {
            openBody.innerHTML = open.map(p => `
                <tr>
                    <td title="${p.question}">${p.question.slice(0, 50)}${p.question.length > 50 ? '…' : ''}</td>
                    <td><span class="signal-badge signal-${p.signal_source || 'unknown'}">${p.signal_source || 'unknown'}</span></td>
                    <td><span class="side-${p.side.toLowerCase()}">${p.side}</span></td>
                    <td>$${p.entry_price.toFixed(3)}</td>
                    <td>$${(p.current_price || p.entry_price).toFixed(3)}</td>
                    <td>${fmtMoney(p.capital_deployed)}</td>
                    <td class="${colorClass(p.unrealized_pnl)}">${fmtSignedMoney(p.unrealized_pnl)}</td>
                    <td>${(p.confidence * 100).toFixed(0)}%</td>
                </tr>
            `).join('');
        }

        // Closed positions
        const closedBody = document.getElementById('closed-positions-body');
        if (closed.length === 0) {
            closedBody.innerHTML = '<tr><td colspan="6" class="empty">No closed positions yet</td></tr>';
        } else {
            closedBody.innerHTML = closed.map(p => `
                <tr>
                    <td title="${p.question}">${p.question.slice(0, 50)}${p.question.length > 50 ? '…' : ''}</td>
                    <td><span class="signal-badge signal-${p.signal_source || 'unknown'}">${p.signal_source || 'unknown'}</span></td>
                    <td><span class="side-${p.side.toLowerCase()}">${p.side}</span></td>
                    <td>$${p.entry_price.toFixed(3)}</td>
                    <td>$${(p.close_price || 0).toFixed(3)}</td>
                    <td class="${colorClass(p.realized_pnl)}">${fmtSignedMoney(p.realized_pnl)}</td>
                </tr>
            `).join('');
        }

        // Signals breakdown
        const sigBody = document.getElementById('signal-breakdown-body');
        if (signals.length === 0) {
            sigBody.innerHTML = '<tr><td colspan="6" class="empty">No signal data yet</td></tr>';
        } else {
            sigBody.innerHTML = signals.map(s => `
                <tr>
                    <td><span class="signal-badge signal-${s.signal_source || 'unknown'}">${s.signal_source || 'unknown'}</span></td>
                    <td>${s.open_count}</td>
                    <td>${s.closed_count}</td>
                    <td>${s.closed_count > 0 ? Math.round(s.win_rate * 100) + '%' : '—'}</td>
                    <td class="${colorClass(s.total_pnl)}">${fmtSignedMoney(s.total_pnl)}</td>
                    <td>${(s.avg_confidence * 100).toFixed(0)}%</td>
                </tr>
            `).join('');
        }
    }

    async function loadBacktest() {
        const section = document.getElementById('backtest-section');
        section.style.display = 'block';
        section.scrollIntoView({behavior: 'smooth'});
        const data = await fetch('/api/backtest').then(r => r.json());
        const el = document.getElementById('backtest-content');
        if (!data.runs || data.runs.length === 0) {
            el.innerHTML = '<p class="empty">No backtest runs yet. Run python3 backtester.py to generate data.</p>';
            return;
        }
        el.innerHTML = data.runs.map(r => `
            <div style="margin-bottom:24px; padding:16px; background:#11151e; border-radius:6px; border:1px solid #2a3045">
                <div style="display:flex; gap:32px; flex-wrap:wrap; margin-bottom:12px">
                    <span><span style="color:#6b7280;font-size:11px;text-transform:uppercase">Run</span><br><b>#${r.id}</b> &nbsp;<span style="color:#6b7280;font-size:12px">${r.timestamp}</span></span>
                    <span><span style="color:#6b7280;font-size:11px;text-transform:uppercase">Trades</span><br><b>${r.total_trades}</b></span>
                    <span><span style="color:#6b7280;font-size:11px;text-transform:uppercase">Win Rate</span><br><b class="${r.hit_rate >= 0.55 ? 'value-positive' : 'value-warning'}">${(r.hit_rate*100).toFixed(1)}%</b></span>
                    <span><span style="color:#6b7280;font-size:11px;text-transform:uppercase">Total P&L</span><br><b class="${r.total_pnl >= 0 ? 'value-positive' : 'value-negative'}">${fmtSignedMoney(r.total_pnl)}</b></span>
                    <span><span style="color:#6b7280;font-size:11px;text-transform:uppercase">ROI</span><br><b class="${r.roi >= 0 ? 'value-positive' : 'value-negative'}">${(r.roi*100).toFixed(1)}%</b></span>
                    <span><span style="color:#6b7280;font-size:11px;text-transform:uppercase">Wagered</span><br><b>${fmtMoney(r.total_wagered)}</b></span>
                    <span><span style="color:#6b7280;font-size:11px;text-transform:uppercase">Avg Edge</span><br><b>${(r.avg_edge*100).toFixed(1)}%</b></span>
                    <span><span style="color:#6b7280;font-size:11px;text-transform:uppercase">Max Drawdown</span><br><b class="value-negative">${fmtMoney(r.max_drawdown)}</b></span>
                    <span><span style="color:#6b7280;font-size:11px;text-transform:uppercase">Markets</span><br><b>${r.markets_tested}</b></span>
                </div>
                <table style="font-size:12px">
                    <thead><tr><th>Market</th><th>Date</th><th>Side</th><th>Entry</th><th>Edge</th><th>Bet</th><th>P&L</th></tr></thead>
                    <tbody>${(r.trades || []).map(t => `
                        <tr>
                            <td title="${t.question}">${t.question.slice(0,50)}${t.question.length>50?'…':''}</td>
                            <td>${t.entry_date}</td>
                            <td><span class="side-${t.side.toLowerCase()}">${t.side}</span></td>
                            <td>${t.entry_price.toFixed(3)}</td>
                            <td>${(t.edge*100).toFixed(1)}%</td>
                            <td>${fmtMoney(t.bet_amount)}</td>
                            <td class="${t.pnl >= 0 ? 'value-positive' : 'value-negative'}">${fmtSignedMoney(t.pnl)}</td>
                        </tr>
                    `).join('')}</tbody>
                </table>
            </div>
        `).join('');
    }

    refresh();
    setInterval(refresh, 10000);  // refresh every 10s
    window.addEventListener('resize', () => drawChart(window._lastHistory || []));
    </script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template_string(DASHBOARD_HTML)


@app.route("/api/metrics")
def api_metrics():
    return jsonify(get_performance_metrics())


@app.route("/api/positions/open")
def api_positions_open():
    return jsonify(get_open_positions())


@app.route("/api/positions/closed")
def api_positions_closed():
    with get_db() as conn:
        rows = conn.execute("""
            SELECT * FROM paper_positions
            WHERE status = 'closed'
            ORDER BY close_date DESC
            LIMIT 20
        """).fetchall()
        return jsonify([dict(r) for r in rows])


@app.route("/api/signals")
def api_signals():
    """Breakdown of performance by signal source."""
    with get_db() as conn:
        rows = conn.execute("""
            SELECT
                signal_source,
                SUM(CASE WHEN status = 'open' THEN 1 ELSE 0 END) as open_count,
                SUM(CASE WHEN status = 'closed' THEN 1 ELSE 0 END) as closed_count,
                SUM(CASE WHEN status = 'closed' AND realized_pnl > 0 THEN 1 ELSE 0 END) as wins,
                COALESCE(SUM(realized_pnl), 0) +
                    COALESCE(SUM(CASE WHEN status = 'open' THEN unrealized_pnl ELSE 0 END), 0) as total_pnl,
                AVG(confidence) as avg_confidence
            FROM paper_positions
            GROUP BY signal_source
            ORDER BY total_pnl DESC
        """).fetchall()
        result = []
        for r in rows:
            d = dict(r)
            d["win_rate"] = (d["wins"] / d["closed_count"]) if d["closed_count"] else 0.0
            d["avg_confidence"] = d["avg_confidence"] or 0.0
            d["total_pnl"] = d["total_pnl"] or 0.0
            result.append(d)
        return jsonify(result)


@app.route("/api/history")
def api_history():
    return jsonify(get_account_history())


@app.route("/api/backtest")
def api_backtest():
    runs = get_backtest_runs(limit=10)
    for run in runs:
        run["trades"] = get_backtest_trades(run["id"])
    return jsonify({"runs": runs})


def main():
    parser = argparse.ArgumentParser(description="Paper trading dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    print("=" * 60)
    print("  Dashboard starting at http://{}:{}".format(args.host, args.port))
    print("=" * 60)
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
