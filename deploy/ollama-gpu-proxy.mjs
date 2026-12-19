#!/usr/bin/env bun
/**
 * Transparent reverse proxy for Ollama on a shared GPU host.
 *
 * Keeps Ollama reachable at the existing 0.0.0.0:11434 address while Ollama
 * itself listens on 127.0.0.1:11435. Read-only/management endpoints pass
 * straight through without disturbing qwen3-asr-engine. Inference endpoints
 * that allocate GPU memory call POST /v1/unload on qwen3-asr-engine first
 * (fail-open so Ollama never breaks if ASR is stopped).
 */

import http from "node:http";
import { readFileSync } from "node:fs";

const LISTEN_HOST = process.env.PROXY_LISTEN_HOST || "0.0.0.0";
const LISTEN_PORT = Number(process.env.PROXY_LISTEN_PORT || "11434");
const UPSTREAM = new URL(process.env.OLLAMA_UPSTREAM || "http://127.0.0.1:11435");
const QASR_UNLOAD_URL =
  process.env.QASR_UNLOAD_URL || "http://127.0.0.1:8090/v1/unload?wait=1&timeout=60";
const QASR_API_KEYS_FILE = process.env.QASR_API_KEYS_FILE || "/opt/qwen3-asr/api-keys";

const GPU_PATHS = new Set([
  "/api/generate",
  "/api/chat",
  "/api/embed",
  "/api/embeddings",
  "/v1/chat/completions",
  "/v1/completions",
  "/v1/embeddings",
]);

function readApiKey() {
  if (process.env.QASR_API_KEY) return process.env.QASR_API_KEY.trim();
  try {
    const lines = readFileSync(QASR_API_KEYS_FILE, "utf8").split(/\r?\n/);
    for (const raw of lines) {
      const line = raw.trim();
      if (line && !line.startsWith("#")) return line;
    }
  } catch (err) {
    console.warn(`[ollama-gpu-proxy] failed to read API key from ${QASR_API_KEYS_FILE}: ${err.message}`);
  }
  return "";
}

async function yieldQasrGpu(pathname) {
  const key = readApiKey();
  if (!key) {
    console.warn(`[ollama-gpu-proxy] no API key found; skipping unload for ${pathname}`);
    return;
  }
  const t0 = performance.now();
  try {
    const resp = await fetch(QASR_UNLOAD_URL, {
      method: "POST",
      headers: { Authorization: `Bearer ${key}` },
      signal: AbortSignal.timeout(65_000),
    });
    const dt = (performance.now() - t0).toFixed(1);
    if (!resp.ok) {
      const body = await resp.text().catch(() => "");
      console.warn(`[ollama-gpu-proxy] unload returned ${resp.status} (${dt}ms) for ${pathname}: ${body.slice(0, 160)}`);
      return;
    }
    const data = await resp.json().catch(() => ({}));
    if (data.was_loaded) {
      console.log(`[ollama-gpu-proxy] yielded qwen3-asr GPU memory for ${pathname} in ${dt}ms`);
    }
  } catch (err) {
    const dt = (performance.now() - t0).toFixed(1);
    console.warn(`[ollama-gpu-proxy] unload request failed (${dt}ms, fail-open) for ${pathname}: ${err.message}`);
  }
}

const server = http.createServer(async (req, res) => {
  const reqUrl = new URL(req.url || "/", `http://${req.headers.host || "localhost"}`);
  if (req.method === "POST" && GPU_PATHS.has(reqUrl.pathname)) {
    await yieldQasrGpu(reqUrl.pathname);
  }

  const headers = { ...req.headers };
  headers.host = UPSTREAM.host;

  const upReq = http.request(
    {
      protocol: UPSTREAM.protocol,
      hostname: UPSTREAM.hostname,
      port: UPSTREAM.port || 80,
      method: req.method,
      path: req.url,
      headers,
    },
    (upRes) => {
      res.writeHead(upRes.statusCode || 502, upRes.headers);
      upRes.pipe(res);
    },
  );

  upReq.on("error", (err) => {
    console.error(`[ollama-gpu-proxy] upstream error: ${err.message}`);
    if (!res.headersSent) {
      res.writeHead(502, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: `ollama upstream unreachable: ${err.message}` }));
    } else {
      res.destroy(err);
    }
  });

  req.on("aborted", () => upReq.destroy());
  res.on("close", () => {
    if (!res.writableEnded) upReq.destroy();
  });

  req.pipe(upReq);
});

server.requestTimeout = 0;
server.headersTimeout = 0;
server.keepAliveTimeout = 60_000;

server.listen(LISTEN_PORT, LISTEN_HOST, () => {
  console.log(
    `[ollama-gpu-proxy] listening on ${LISTEN_HOST}:${LISTEN_PORT} -> ${UPSTREAM.origin} (unload: ${QASR_UNLOAD_URL})`,
  );
});

for (const sig of ["SIGINT", "SIGTERM"]) {
  process.on(sig, () => {
    server.close(() => process.exit(0));
    setTimeout(() => process.exit(0), 2000).unref();
  });
}
