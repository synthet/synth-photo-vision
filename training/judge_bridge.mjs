// Run in an isolated directory containing only blind evidence. JSON on stdin/stdout.
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { join } from "node:path";

const input = JSON.parse(readFileSync(0, "utf8"));
const library = name => import(pathToFileURL(join(input.dist, name + ".js")).href);
const { validatePortableSchema, validateAgainst, providerSchema, schemaHash } =
  await library("services/structuredOutput");
const { schema, judge, model, instructions } = input;
if (validatePortableSchema(schema).length) throw Error("unsupported schema");
const digest = schemaHash(schema);
const accounting = {};
const MAX_TOKENS = 8192; // Covers the model's thinking as well as the JSON reply.
const CLI_TIMEOUT_MS = 240000; // Keep below the process limit in ai_judges.bridge().

async function api(provider) {
  const openai = provider === "openai";
  const key = process.env[openai ? "OPENAI_API_KEY" : "ANTHROPIC_API_KEY"];
  if (!key || !model) throw Error("missing credentials or model");
  const data = readFileSync("frame.jpg").toString("base64");
  const format = { type: "json_schema", schema: providerSchema(schema) };
  const body = openai ? {
    model, store: false, max_completion_tokens: MAX_TOKENS,
    messages: [{ role: "user", content: [{ type: "text", text: instructions },
      { type: "image_url", image_url: { url: "data:image/jpeg;base64," + data } }] }],
    response_format: { type: "json_schema", json_schema: { name: "bird", strict: true, schema: format.schema } }
  } : {
    model, max_tokens: MAX_TOKENS, output_config: { format },
    messages: [{ role: "user", content: [{ type: "image", source: { type: "base64", media_type: "image/jpeg", data } },
      { type: "text", text: instructions }] }]
  };
  const url = openai ? "https://api.openai.com/v1/chat/completions" : "https://api.anthropic.com/v1/messages";
  const headers = openai ? { authorization: "Bearer " + key } : { "x-api-key": key, "anthropic-version": "2023-06-01" };
  const response = await fetch(url, { method: "POST", redirect: "error", signal: AbortSignal.timeout(120000),
    headers: { ...headers, "content-type": "application/json" }, body: JSON.stringify(body) });
  if (response.status === 429) throw Error("rate_limited");
  if (response.status === 503) throw Error("transient");
  if (!response.ok) throw Error("provider failure");
  const result = await response.json();
  accounting.usage = result.usage;
  if (openai ? result.choices[0].finish_reason !== "stop" : result.stop_reason !== "end_turn")
    throw Error("incomplete response");
  return JSON.parse(openai ? result.choices[0].message.content : result.content.find(b => b.type === "text").text);
}

async function run() {
  if (input.action === "validate") return input.value;
  const dryRun = input.action === "probe";
  if (!dryRun && input.action !== "authorized") throw Error("invalid mode");
  if (judge === "openai" || judge === "anthropic") {
    if (dryRun) return;
    return api(judge);
  }
  const { swarmRunRequest, swarmRunInputSchema } = await library("tools/swarmRun");
  const [harness, transport = "cli"] = judge.split(":");
  process.env.WORKSPACE_ROOT = process.cwd();
  const access = transport === "acp" ? " Use the listed image path if no image attachment is available." : "";
  const request = swarmRunInputSchema.parse({
    harnesses: [harness], transport, mode: "judge", files: ["frame.jpg"], dryRun,
    budgetUsd: judge === "claude" ? input.claudeCap : undefined,
    model, timeoutMs: CLI_TIMEOUT_MS, task: instructions + access + "\nJSON Schema:\n" + JSON.stringify(schema)
  });
  const response = await swarmRunRequest(request);
  const row = response.harnesses[0];
  if (Number.isFinite(row?.costUsd)) accounting.costUsd = row.costUsd;
  if (!response.ok || !row?.ok || row.id !== harness || row.transport !== transport ||
      row.denials > 0 || (row.outcome && row.outcome !== "ok")) {
    const code = row?.error?.code ?? response.error?.code ?? row?.outcome;
    throw Error(/^[a-z_]{3,40}$/.test(code ?? "") ? code : "harness_failed");
  }
  // Some models wrap the JSON in one code block. Anything else around it is still refused.
  if (!dryRun) return JSON.parse(response.reply.trim().replace(/^```(?:json)?\s*\n([\s\S]*)\n```$/, "$1"));
}

try {
  const value = await run();
  const errors = input.action === "probe" ? [] : validateAgainst(schema, value);
  console.log(JSON.stringify({ ...accounting, ...(errors.length ? { failure: "schema" } : { digest, value }) }));
} catch (e) {
  const reason = /^[a-z_]{3,40}$/.test(e.message) ? e.message : "unavailable_or_invalid_response";
  console.log(JSON.stringify({ ...accounting, failure: reason }));
}
