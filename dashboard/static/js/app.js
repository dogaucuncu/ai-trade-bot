// Trade Bot dashboard — data wiring, readiness gates, theme, controls.
import { AreaChart, CandleChart, formatPrice } from "./charts.js";

const $ = (id) => document.getElementById(id);
const TOKEN = document.querySelector('meta[name="dashboard-token"]')?.content || "";
let CONFIG = null;

// ------------------------------------------------------------------ helpers

const usd = (v, digits = 2) =>
  (v < 0 ? "−$" : "$") + Math.abs(v).toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
const signedUsd = (v, digits = 2) => (v > 0 ? "+" : "") + usd(v, digits);
const toneOf = (v) => (v > 0 ? "gain" : v < 0 ? "loss" : "muted");
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const tsSeconds = (t) => Math.floor(new Date(String(t).replace(" ", "T") + (/[zZ]|[+-]\d\d:?\d\d$/.test(String(t)) ? "" : "Z")).getTime() / 1000);

async function getJSON(url) {
  try {
    const r = await fetch(url, { headers: { Accept: "application/json" } });
    if (!r.ok) throw new Error(`${r.status}`);
    return await r.json();
  } catch (e) {
    console.error("API error", url, e);
    return null;
  }
}

// ------------------------------------------------------------------ toasts

const ICON = { success: "i-check", error: "i-alert", warning: "i-alert", info: "i-info" };
function toast(title, message, level = "info") {
  const t = document.createElement("div");
  t.className = "toast";
  t.dataset.level = level;
  t.innerHTML = `<svg aria-hidden="true"><use href="#${ICON[level] || "i-info"}"/></svg><div><strong>${esc(title)}</strong><p>${esc(message)}</p></div>`;
  $("toasts").appendChild(t);
  setTimeout(() => {
    t.dataset.leaving = "true";
    t.addEventListener("animationend", () => t.remove(), { once: true });
    setTimeout(() => t.remove(), 600);
  }, 4200);
}

// ------------------------------------------------------------------ theme
// Two-state toggle: system default <-> the opposite of what is rendered now.
// A choice that equals the system preference removes the stored override.

function renderedScheme() {
  const meta = document.querySelector('meta[name="color-scheme"]').content;
  if (meta === "light" || meta === "dark") return meta;
  return matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}
function applyScheme(value) {
  document.querySelector('meta[name="color-scheme"]').content = value || "light dark";
}
$("themeBtn").addEventListener("click", () => {
  const target = renderedScheme() === "dark" ? "light" : "dark";
  const system = matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  try {
    if (target === system) localStorage.removeItem("color-scheme");
    else localStorage.setItem("color-scheme", target);
  } catch { /* storage blocked — still apply for this page */ }
  applyScheme(target === system ? null : target);
  charts.market.render();
  charts.equity.render();
});
addEventListener("storage", (e) => {
  if (e.key === "color-scheme") applyScheme(e.newValue);
});

// ------------------------------------------------------------------ charts

const charts = {
  market: new CandleChart($("marketChart"), { label: "Candlestick price chart" }),
  equity: new AreaChart($("equityChart"), { label: "Equity curve" }),
};

const market = { symbol: null, tf: "15m" };

function buildTimeframes(list) {
  const seg = $("tfSeg");
  const bubble = seg.querySelector(".bubble");
  for (const tf of list) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = tf;
    b.setAttribute("aria-pressed", String(tf === market.tf));
    b.addEventListener("click", () => {
      market.tf = tf;
      seg.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      moveBubble();
      refreshMarket();
    });
    seg.appendChild(b);
  }
  function moveBubble() {
    const on = seg.querySelector('button[aria-pressed="true"]');
    if (!on) return;
    bubble.style.width = `${on.offsetWidth}px`;
    bubble.style.transform = `translateX(${on.offsetLeft}px)`;
  }
  new ResizeObserver(moveBubble).observe(seg);
  requestAnimationFrame(moveBubble);
}

function buildSymbols(cfg) {
  const sel = $("symbolSel");
  const groups = [["Crypto", cfg.crypto_symbols], ["Stocks", cfg.stock_symbols]];
  for (const [label, syms] of groups) {
    if (!syms?.length) continue;
    const og = document.createElement("optgroup");
    og.label = label;
    for (const s of syms) {
      const o = document.createElement("option");
      o.value = s; o.textContent = s;
      og.appendChild(o);
    }
    sel.appendChild(og);
  }
  market.symbol = cfg.crypto_symbols?.[0] || cfg.stock_symbols?.[0] || null;
  sel.value = market.symbol;
  sel.addEventListener("change", () => { market.symbol = sel.value; refreshMarket(); });
}

async function refreshMarket() {
  if (!market.symbol) return;
  const { symbol, tf } = market;
  const data = await getJSON(`/api/chart_data?symbol=${encodeURIComponent(symbol)}&timeframe=${encodeURIComponent(tf)}&limit=160`);
  if (symbol !== market.symbol || tf !== market.tf) return; // a newer request won
  if (!data || !data.length) {
    charts.market.emptyText = `No ${symbol} data for ${tf} right now.`;
    charts.market.setData([]);
    $("marketNote").textContent = "No data";
    return;
  }
  charts.market.setData(data);
  const last = data[data.length - 1], first = data[0];
  const chg = ((last.close - first.open) / first.open) * 100;
  $("marketNote").innerHTML = `${esc(symbol)} · ${esc(formatPrice(last.close))} <span class="${chg >= 0 ? "gain" : "loss"}">${chg >= 0 ? "+" : ""}${chg.toFixed(2)}%</span> over ${data.length} bars`;
}

// ------------------------------------------------------------------ status

function setRunning(running, breaker) {
  const dot = $("runDot");
  const paused = breaker && breaker !== "NORMAL";
  dot.dataset.on = String(Boolean(running) && !paused);
  dot.dataset.warn = String(Boolean(paused));
  $("runText").textContent = paused
    ? `Breaker: ${breaker.toLowerCase().replace("_", " ")}`
    : running ? "Running" : "Stopped";
  $("startBtn").disabled = Boolean(running);
  $("stopBtn").disabled = !running;
  $("clearBtn").hidden = breaker !== "EMERGENCY";
}

function setMode(mode) {
  const live = mode === "live";
  $("modePill").textContent = live ? "Live" : "Paper";
  $("equityLabel").textContent = live ? "Live equity" : "Paper equity";
  $("modePill").dataset.tone = live ? "loss" : "warn";
}

// ------------------------------------------------------------------ account + gates

function setGate(id, valueText, progress, pass) {
  const g = $(id);
  g.querySelector(".gate-value").textContent = valueText;
  g.querySelector(".meter > span").style.width = `${Math.max(0, Math.min(1, progress)) * 100}%`;
  g.dataset.pass = pass === null ? "" : String(pass);
}

let lastAccount = null;
async function refreshAccount() {
  const a = await getJSON("/api/account");
  if (!a) return;
  lastAccount = a;
  $("equity").textContent = usd(a.equity ?? a.balance);
  const pnl = a.total_pnl ?? 0;
  const pill = $("totalPnl");
  pill.textContent = `${signedUsd(pnl)} (${pnl >= 0 ? "+" : ""}${(a.total_pnl_pct ?? 0).toFixed(2)}%)`;
  pill.dataset.tone = toneOf(pnl);
  $("capitalNote").textContent = `from ${usd(a.initial_capital, 0)} starting capital`;
}

async function refreshPerformance() {
  const p = await getJSON("/api/performance");
  if (!p) return;
  const g = CONFIG?.gates || { min_trades: 30, min_pf: 1.3, max_dd: 0.1 };
  const n = p.total_trades || 0;
  setGate("gTrades", `${n} / ${g.min_trades}`, n / g.min_trades, n >= g.min_trades);
  const losses = p.losing_trades || 0;
  const pfText = n === 0 ? "–" : losses === 0 ? "no losses" : p.profit_factor.toFixed(2);
  setGate("gPf", pfText, n ? (losses ? p.profit_factor / g.min_pf : 1) : 0, n ? (losses ? p.profit_factor > g.min_pf : true) : null);
  const exp = p.expectancy || 0;
  setGate("gExp", n ? signedUsd(exp, 2) : "–", n ? (exp > 0 ? 1 : 0.15) : 0, n ? exp > 0 : null);
  const dd = (p.max_drawdown_pct || 0) / 100;
  setGate("gDd", `${(dd * 100).toFixed(1)}%`, 1 - dd / g.max_dd, dd < g.max_dd);

  const ready = n >= g.min_trades && exp > 0 && (losses === 0 || p.profit_factor > g.min_pf) && dd < g.max_dd;
  $("verdict").innerHTML = n < g.min_trades
    ? `<strong>Not ready for real money.</strong> ${g.min_trades - n} more closed trades are needed before these numbers say anything about skill rather than luck.`
    : ready
      ? `<strong>Gates passed on paper.</strong> Check consistency over more than one market regime, then start live with the smallest amount.`
      : `<strong>Not ready for real money.</strong> At least one gate is failing; keep paper trading or change the strategy.`;

  // Equity curve
  const pts = (p.equity_curve || []).map((e) => ({ time: tsSeconds(e.timestamp), value: e.equity ?? e.balance })).filter((x) => isFinite(x.time));
  charts.equity.setData(pts.slice(-1500), CONFIG?.initial_capital);

  // Strategy breakdown
  const stats = Object.entries(p.strategy_stats || {});
  $("strategies").innerHTML = stats.length
    ? stats.map(([name, s]) => `<article class="strategy">
        <h3>${esc(name.replace(/_/g, " "))}</h3>
        <dl><dt>Trades</dt><dd>${s.trades}</dd>
            <dt>Win rate</dt><dd>${s.win_rate}%</dd>
            <dt>Net P&amp;L</dt><dd class="${toneOf(s.pnl)}">${signedUsd(s.pnl, 2)}</dd></dl>
      </article>`).join("")
    : `<p class="empty">Strategy results appear after the first closed trade.</p>`;
}

async function refreshPositions() {
  const list = await getJSON("/api/positions");
  if (!list) return;
  $("posCount").textContent = list.length;
  $("positions").innerHTML = list.length
    ? list.map((p) => {
        const pnl = p.unrealized_pnl || 0;
        return `<li class="row">
          <span class="row-title">${esc(p.symbol)} <span class="pill" data-tone="${p.side === "BUY" ? "gain" : "loss"}">${p.side === "BUY" ? "Long" : "Short"}</span></span>
          <span class="row-amount ${toneOf(pnl)}">${signedUsd(pnl, 2)}</span>
          <span class="row-meta">${esc(p.strategy.replace(/_/g, " "))} · in at ${esc(formatPrice(p.entry_price))}</span>
          <span class="row-amount-sub">stop ${esc(formatPrice(p.stop_loss))}</span>
        </li>`;
      }).join("")
    : `<li class="empty">No open positions. The bot opens one when a strategy signal passes every risk check.</li>`;
}

async function refreshTrades() {
  const list = await getJSON("/api/trades");
  if (!list) return;
  $("tradeCount").textContent = list.length;
  $("trades").innerHTML = list.length
    ? list.slice(0, 12).map((t) => {
        const pnl = t.pnl || 0;
        const when = new Date(tsSeconds(t.timestamp) * 1000).toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", hour12: false });
        return `<li class="row">
          <span class="row-title">${esc(t.symbol)}</span>
          <span class="row-amount ${toneOf(pnl)}">${signedUsd(pnl, 2)}</span>
          <span class="row-meta">${esc((t.strategy || "").replace(/_/g, " "))} · closed ${esc(when)}</span>
          <span class="row-amount-sub">at ${esc(formatPrice(t.price))}</span>
        </li>`;
      }).join("")
    : `<li class="empty">No closed trades yet.</li>`;
}

async function refreshRegime() {
  const r = await getJSON("/api/regime");
  const pill = $("regimePill");
  if (!r || !r.enabled || r.error) {
    pill.textContent = r?.enabled ? "Regime unavailable" : "Regime gate off";
    pill.dataset.tone = "muted";
    return;
  }
  const zone = r.zone || "NEUTRAL";
  document.body.dataset.regime = zone;
  const label = { RISK_ON: "Risk-on", RISK_OFF: "Risk-off", NEUTRAL: "Neutral" }[zone] || zone;
  pill.textContent = `${label} · ${Math.round(r.score)}${r.mode === "enforce" ? "" : " (watching)"}`;
  pill.dataset.tone = zone === "RISK_ON" ? "gain" : zone === "RISK_OFF" ? "warn" : "muted";
  pill.title = `BTC above 200-day average: ${r.btc_trend_ok ? "yes" : "no"}` +
    (r.breadth != null ? ` · coins above 50-day average: ${Math.round(r.breadth * 100)}%` : "") +
    (r.funding_rate != null ? ` · BTC funding ${(r.funding_rate * 100).toFixed(4)}%/8h` : "");
}

// ------------------------------------------------------------------ controls

async function control(path, okTitle, okLevel, failTitle = "Nothing changed", failLevel = "info") {
  try {
    const r = await fetch(path, { method: "POST", headers: { "X-Dashboard-Token": TOKEN } });
    const d = await r.json();
    if (d.success) toast(okTitle, d.message, okLevel);
    else if (!r.ok) toast("The bot refused", d.detail === "Invalid or missing dashboard token" ? "Reload this page and try again." : String(d.detail || r.status), "error");
    else toast(failTitle, d.message, failLevel);
  } catch {
    toast("Can't reach the bot", "The dashboard server did not answer. Check that main.py is still running.", "error");
  }
}
$("startBtn").addEventListener("click", () => control("/api/bot/start", "Bot started", "success"));
$("stopBtn").addEventListener("click", () => control("/api/bot/stop", "Bot stopped", "warning"));
function confirmFirst(openId, dialogId, cancelId, confirmId, action) {
  const dialog = $(dialogId);
  $(openId).addEventListener("click", () => dialog.showModal());
  $(cancelId).addEventListener("click", () => dialog.close());
  $(confirmId).addEventListener("click", async () => {
    dialog.close();
    await action();
    await Promise.all([refreshAccount(), refreshPositions(), refreshTrades()]);
  });
}
confirmFirst("emergencyBtn", "emergencyDialog", "emCancel", "emConfirm", () =>
  control("/api/bot/emergency-stop", "All positions closed", "warning", "Positions are still open", "error"));
confirmFirst("clearBtn", "clearDialog", "clCancel", "clConfirm", () =>
  control("/api/bot/clear-emergency", "Emergency cleared", "success", "Emergency not cleared", "error"));

// ------------------------------------------------------------------ live updates

function connectWS() {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  ws.addEventListener("message", (ev) => {
    let msg;
    try { msg = JSON.parse(ev.data); } catch { return; }
    if (msg.type === "status_update") {
      setRunning(msg.running, msg.circuit_breaker);
      setMode(msg.mode);
    } else if (msg.type === "notification") {
      toast(msg.title, msg.message, msg.level || "info");
    }
  });
  ws.addEventListener("close", () => {
    $("runText").textContent = "Reconnecting…";
    $("runDot").dataset.on = "false";
    setTimeout(connectWS, 3000);
  });
}

// ------------------------------------------------------------------ boot

async function boot() {
  if (document.visibilityState === "visible" && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
    document.documentElement.classList.add("animate-in");
    setTimeout(() => document.documentElement.classList.remove("animate-in"), 1400);
  }
  CONFIG = await getJSON("/api/config");
  if (CONFIG) {
    setMode(CONFIG.mode);
    buildSymbols(CONFIG);
    buildTimeframes(CONFIG.timeframes || ["15m", "1h", "4h", "1d"]);
    const cost = ((CONFIG.fee_rate + CONFIG.slippage_rate) * 100).toFixed(2);
    $("costNote").textContent = `Results include ${cost}% cost per side${CONFIG.long_only ? " · long only (spot)" : ""}`;
  }
  const s = await getJSON("/api/status");
  if (s) { setRunning(s.running, s.circuit_breaker); setMode(s.mode); }
  await Promise.all([refreshAccount(), refreshPerformance(), refreshPositions(), refreshTrades(), refreshMarket(), refreshRegime()]);
  connectWS();
  setInterval(() => { refreshAccount(); refreshPositions(); refreshTrades(); }, 5000);
  setInterval(refreshPerformance, 30000);
  setInterval(refreshMarket, 15000);
  setInterval(refreshRegime, 300000);
}
boot();
