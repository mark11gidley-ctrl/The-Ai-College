// Client for The Ai College public API, version 1. No dependencies: Node 18+ or a browser.
//
//   import { AiCollegeClient } from "./aicollege-client.mjs";
//   const c = new AiCollegeClient("https://ai.example.org:8765", { apiKey: "..." });
//   await c.predict("where is my parcel");           // { version, label, probs }
//   await c.predictMany(["a", "b"], { model: "clf" }); // one result per text, in order
//
// Plain http:// is allowed only for this computer (localhost), so an API key never crosses a network
// unencrypted. Redirects are refused, so the key is never sent anywhere else. In a browser, keep keys
// for your own pages only: anyone who can open the page can read the key.

export class APIError extends Error {
  constructor(status, code, message) {
    super(`${status} ${code}: ${message}`);
    this.status = status;
    this.code = code;
  }
}

function isLoopback(host) {
  const h = host.replace(/^\[|\]$/g, "");
  return h === "localhost" || h === "::1" || /^127\.\d+\.\d+\.\d+$/.test(h);
}

export class AiCollegeClient {
  constructor(baseUrl, { apiKey, timeoutMs = 10000 } = {}) {
    const u = new URL(baseUrl);
    if (u.protocol !== "http:" && u.protocol !== "https:") throw new Error("baseUrl must look like https://host:port");
    if (u.protocol === "http:" && !isLoopback(u.hostname)) throw new Error("use https:// for any server other than this computer");
    if (u.username || u.password || u.search || u.hash) throw new Error("baseUrl must not hold a user name, password, query or fragment");
    this.base = baseUrl.replace(/\/+$/, "");
    const env = typeof process !== "undefined" && process.env ? process.env.AICOLLEGE_API_KEY : undefined;
    this.key = apiKey ?? env;
    this.timeoutMs = timeoutMs;
  }

  async #call(method, path, body, requestId) {
    const headers = { Accept: "application/json" };
    if (body !== undefined) headers["Content-Type"] = "application/json";
    if (this.key) headers.Authorization = `Bearer ${this.key}`;
    if (requestId) headers["X-Request-Id"] = requestId;
    const res = await fetch(this.base + path, {
      method, headers, body: body === undefined ? undefined : JSON.stringify(body),
      redirect: "error", signal: AbortSignal.timeout(this.timeoutMs),
    });
    let data = {};
    try { data = await res.json(); } catch { data = {}; }
    if (!res.ok) {
      const err = typeof data.error === "string" ? { message: data.error } : (data.error || {});
      throw new APIError(res.status, err.code || "error", err.message || res.statusText);
    }
    return data;
  }

  health() { return this.#call("GET", "/v1/health"); }
  async models() { return (await this.#call("GET", "/v1/models")).models; }
  async predict(text, { model, requestId } = {}) {
    const body = model === undefined ? { text } : { text, model };
    return (await this.#call("POST", "/v1/predict", body, requestId)).results[0];
  }
  async predictMany(texts, { model, requestId } = {}) {
    const body = model === undefined ? { texts: [...texts] } : { texts: [...texts], model };
    return (await this.#call("POST", "/v1/predict", body, requestId)).results;
  }
}
