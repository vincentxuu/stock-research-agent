# Deployment

The repository is deployed on Cloudflare Containers. The Worker is the public authentication
boundary and forwards accepted requests to a `basic` container running FastAPI on port `8000`.

- Public service: `https://stock-research-agent.vincent-xu-work.workers.dev`
- Public endpoints: `GET /health`, `GET /docs`
- Protected endpoint: `POST /research` with `Authorization: Bearer <RESEARCH_API_TOKEN>`
- Cloudflare application ID: `a0370cf3-3ba3-495c-bf26-7638c153534f`
- Deployed Worker version: `9bd8b68a-d59b-4b01-8b30-74c7ac154f8f`
- Container image digest: `sha256:697d0e4795890f1c347b88f6b236b6a7b9d3aa6eb77cceb75af30e146db9a293`

The current public deployment sets `STOCK_AGENT_NO_LLM=1`. It demonstrates the full market-data,
analysis, backtest, reflection, and API path without exposing a paid LLM call to internet traffic.
Real Claude + Langfuse observability has been verified separately from the local CLI.

## Local production smoke test

```bash
docker build -t stock-research-agent .
docker run --rm -p 8000:8000 \
  -e STOCK_AGENT_NO_LLM=1 \
  stock-research-agent
curl --fail http://127.0.0.1:8000/health
curl --fail -X POST http://127.0.0.1:8000/research \
  -H 'content-type: application/json' \
  -d '{"symbol":"2330","question":"現在適合波段進場嗎？"}'
```

The research endpoint calls external market-data providers even when LLM calls are disabled, so
its readiness smoke test requires outbound network access. `/health` intentionally does not prove
Yahoo, FinMind, Anthropic, Claude CLI, or Langfuse availability.

## Runtime contract

- Run one ASGI process per container with `uvicorn stock_agent.api:app`.
- Inject secrets through the hosting platform's secret manager; do not bake them into the image.
- `ANTHROPIC_API_KEY` is optional. Without it, the provider chain may use a locally installed
  Claude CLI; the minimal container does not include that CLI and therefore falls back to
  lexicon/template output.
- `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are optional. Set `LANGFUSE_BASE_URL` only when
  the default Langfuse endpoint is not correct.
- The API does not persist decision artifacts. Container restarts therefore do not lose API-owned
  state, but they also do not provide the CLI's append-only research history.
- The Worker protects `/research` with a timing-safe Bearer token comparison. `/health` and `/docs`
  intentionally remain public.
- `/research` is synchronous and does not yet have a queue or per-client rate limit. Keep the public
  deployment on the no-LLM path until those controls exist.

## Cloudflare operations

```bash
npm install
npm run cf:types
npx tsc --noEmit
npx wrangler deploy --dry-run
npx wrangler deploy
```

Configure secrets without writing their values into tracked files:

```bash
npx wrangler secret put RESEARCH_API_TOKEN
npx wrangler secret put LANGFUSE_PUBLIC_KEY
npx wrangler secret put LANGFUSE_SECRET_KEY
```

The demo deployment token is stored in macOS Keychain under service
`stock-research-agent-api`, account `cloudflare-demo`. Use it without printing it:

```bash
research_token="$(security find-generic-password \
  -s stock-research-agent-api -a cloudflare-demo -w)"
curl --fail -X POST \
  https://stock-research-agent.vincent-xu-work.workers.dev/research \
  -H 'content-type: application/json' \
  -H "authorization: Bearer ${research_token}" \
  -d '{"symbol":"2330","question":"現在適合波段進場嗎？"}'
unset research_token
```

`wrangler.jsonc` declares only non-secret values. Worker secrets are explicitly passed into the
container by `cloudflare/worker.ts`; `.env` is for local development and remains ignored by Git and
the container build context.
