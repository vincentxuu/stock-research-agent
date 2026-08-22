import { Container } from "@cloudflare/containers";

const INSTANCE_NAME = "portfolio-api";

async function tokenMatches(provided: string, expected: string): Promise<boolean> {
  const encoder = new TextEncoder();
  const [providedHash, expectedHash] = await Promise.all([
    crypto.subtle.digest("SHA-256", encoder.encode(provided)),
    crypto.subtle.digest("SHA-256", encoder.encode(expected)),
  ]);
  return crypto.subtle.timingSafeEqual(providedHash, expectedHash);
}

async function isAuthorized(request: Request, expected: string): Promise<boolean> {
  const authorization = request.headers.get("authorization") ?? "";
  const prefix = "Bearer ";
  const provided = authorization.startsWith(prefix) ? authorization.slice(prefix.length) : "";
  return tokenMatches(provided, expected);
}

export class StockResearchContainer extends Container<Env> {
  defaultPort = 8000;
  requiredPorts = [8000];
  sleepAfter = "10m";
  enableInternet = true;
  pingEndpoint = "/health";

  constructor(ctx: DurableObjectState<{}>, env: Env) {
    super(ctx, env);
    this.envVars = {
      STOCK_AGENT_NO_LLM: env.STOCK_AGENT_NO_LLM,
      LANGFUSE_PUBLIC_KEY: env.LANGFUSE_PUBLIC_KEY,
      LANGFUSE_SECRET_KEY: env.LANGFUSE_SECRET_KEY,
      LANGFUSE_BASE_URL: env.LANGFUSE_BASE_URL,
    };
  }
}

export default {
  async fetch(request, env): Promise<Response> {
    const url = new URL(request.url);
    if (url.pathname === "/research" && !(await isAuthorized(request, env.RESEARCH_API_TOKEN))) {
      return Response.json({ detail: "Unauthorized" }, { status: 401 });
    }

    try {
      const container = env.STOCK_RESEARCH.getByName(INSTANCE_NAME);
      await container.startAndWaitForPorts();
      return await container.fetch(request);
    } catch (error) {
      console.error(
        JSON.stringify({
          message: "container request failed",
          path: url.pathname,
          error_type: error instanceof Error ? error.name : "UnknownError",
        }),
      );
      return Response.json({ detail: "Service temporarily unavailable" }, { status: 503 });
    }
  },
} satisfies ExportedHandler<Env>;
