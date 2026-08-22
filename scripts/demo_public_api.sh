#!/usr/bin/env zsh
set -euo pipefail

demo_url="https://stock-research-agent.vincent-xu-work.workers.dev"

print -P "%F{cyan}1. Cloudflare Container health%f"
curl --silent --show-error --fail --max-time 30 "$demo_url/health"
print "\n"

print -P "%F{cyan}2. Public abuse protection%f"
unauthorized_status=$(curl --silent --output /dev/null --max-time 30 --write-out '%{http_code}' \
  -X POST "$demo_url/research" \
  -H 'content-type: application/json' \
  -d '{"symbol":"2330"}')
print "POST /research without token -> HTTP $unauthorized_status\n"

print -P "%F{cyan}3. Authorized, backtest-accountable research%f"
research_token=$(security find-generic-password \
  -a cloudflare-demo \
  -s stock-research-agent-api \
  -w)
research_response=$(curl --silent --show-error --fail --max-time 90 \
  -X POST "$demo_url/research" \
  -H 'content-type: application/json' \
  -H "authorization: Bearer $research_token" \
  -d '{"symbol":"2330","question":"現在適合波段進場嗎？"}')
print -rn -- "$research_response" | uv run python -c '
import json, sys
p = json.load(sys.stdin)
d, b = p["decision"], p["backtest"]
symbol = p["symbol"]
direction, confidence = d["direction"], d["confidence"]
n_trades, win_rate, expectancy = b["n_trades"], b["win_rate"], b["avg_net_return"]
provider_status = p["llm_calls"][-1]["status"]
print(f"symbol: {symbol}")
print(f"decision: {direction}  confidence: {confidence}")
print(f"backtest: {n_trades} trades  win rate: {win_rate:.0%}  expectancy: {expectancy:.2%}")
print(f"provider mode: {provider_status} (public demo is cost-safe)")
print("disclaimer: 僅供研究，不構成投資建議。")
'
print ""

print -P "%F{cyan}4. Real LLM observability%f"
latest_trace=$(find runs/langfuse-live -type f -name '*.json' -print0 | xargs -0 ls -1t | head -1)
uv run python -c '
import json, sys
p = json.load(open(sys.argv[1], encoding="utf-8"))
o = p["observability"]
call = o["calls"][-1]
model, latency = call["reported_model"], call["latency_ms"] / 1000
cost = o["cost"]["total_cost_usd"]
trace_url = o["langfuse"]["trace_url"]
print(f"model: {model}  latency: {latency:.1f}s")
print(f"provider-reported cost: US${cost:.6f}")
print(f"Langfuse: {trace_url}")
' "$latest_trace"
