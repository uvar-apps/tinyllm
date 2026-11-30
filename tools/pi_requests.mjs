// The HTTP requests the pi coding agent sent in a recorded session, rebuilt with pi's own request code.
//
//     bun tools/pi_requests.mjs <session.jsonl> <recorder url> [pi-ai dist directory]
//
// For each assistant reply in the session (~/.pi/agent/sessions/<cwd>/<id>.jsonl), the conversation before it goes
// through pi-ai's `streamSimple` (the openai-completions API, with the tinyllm provider's compat settings from
// ~/.pi/agent/models.json), against a recorder (tools/pi_replay.py record) that keeps the request body pi sends and
// answers with an empty reply. Prints one line per request: the reply's index, pi's recorded prompt tokens
// (`usage.input`) and output tokens. tools/pi_replay.py then sends the recorded bodies to a server.
import { readFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";

const [session, recorder, dist = join(homedir(), ".bun/install/global/node_modules/@earendil-works/pi-ai/dist")] =
  process.argv.slice(2);
const { streamSimple } = await import(join(dist, "api/openai-completions.js"));

const entries = readFileSync(session, "utf8").trim().split("\n").map((line) => JSON.parse(line));
const messages = entries.filter((e) => e.type === "message").map((e) => e.message);
const levels = entries.filter((e) => e.type === "thinking_level_change").map((e) => e.thinkingLevel);
const models = JSON.parse(readFileSync(join(homedir(), ".pi/agent/models.json"), "utf8"));
const provider = models.providers.tinyllm;
const model = {
  ...provider.models[0],
  provider: "tinyllm",
  api: "openai-completions",
  baseUrl: recorder,
  compat: provider.compat,
  input: provider.models[0].input ?? ["text"],
  maxTokens: provider.models[0].maxTokens ?? 32768,
};

let index = 0;
for (let i = 0; i < messages.length; i++) {
  const reply = messages[i];
  if (reply.role !== "assistant") continue;
  const context = { messages: messages.slice(0, i) };
  const reasoning = reply.thinkingLevel ?? levels.at(-1);
  const events = streamSimple(model, context, { apiKey: "recorded", reasoning, headers: { "x-replay-index": String(index) } });
  for await (const _ of events) {
    // the recorder's empty reply
  }
  console.log(`${index} prompt ${reply.usage?.input ?? 0} output ${reply.usage?.output ?? 0} stop ${reply.stopReason}`);
  index++;
}
