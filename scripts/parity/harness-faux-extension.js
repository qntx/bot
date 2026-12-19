// A pi extension used by generate-harness.ts: registers upstream's faux provider (provider `faux`,
// api `faux-cli`, models from the script) with an API key, so `pi -p --provider faux --model …`
// runs the real CLI against scripted responses. The script is the JSON file named by
// PI_FAUX_SCRIPT: `{ models: [{ id, reasoning?, input? }], responses: [AssistantMessage] }`. When
// PI_FAUX_LOG is set, every request appends one JSON line `{ context, options: { reasoning,
// sessionId } }` to that file (plus `options.apiKey` when PI_FAUX_LOG_API_KEY is set). PI_FAUX_API_KEY
// replaces the provider's own `apiKey` ("faux-key"); empty registers the provider without one, so
// auth.json, models.json and the runtime key decide.
// Loaded by pi's jiti loader, which aliases `@earendil-works/pi-ai` to pi's own instance.
import { appendFileSync, readFileSync } from "node:fs";

import { createFauxCore } from "@earendil-works/pi-ai";

/** @typedef {{ models: unknown; responses: unknown[] }} FauxScript */

/**
 * The extension entry point; `pi` is pi's extension runtime API, typed here only as far as this
 * extension uses it.
 *
 * @param {{ registerProvider: (provider: string, config: object) => void }} pi
 * @returns {void}
 */
export default function fauxExtension(pi) {
  const scriptText = readFileSync(process.env.PI_FAUX_SCRIPT, "utf8");
  /** @type {FauxScript} */
  // oxlint-disable-next-line no-unsafe-type-assertion -- the script is written by the generator itself
  const script = /** @type {FauxScript} */ (JSON.parse(scriptText));
  const core = createFauxCore({
    api: "faux-cli",
    provider: "faux",
    models: script.models,
    tokenSize: { min: 4, max: 4 },
  });
  const log = process.env.PI_FAUX_LOG;
  const apiKey = process.env.PI_FAUX_API_KEY ?? "faux-key";
  core.setResponses(
    script.responses.map((message) => (context, options) => {
      if (log !== undefined) {
        const request = {
          context,
          options: {
            reasoning: options?.reasoning,
            sessionId: options?.sessionId,
            ...(process.env.PI_FAUX_LOG_API_KEY === undefined ? {} : { apiKey: options?.apiKey }),
          },
        };
        appendFileSync(log, `${JSON.stringify(request)}\n`);
      }
      return structuredClone(message);
    }),
  );
  pi.registerProvider("faux", {
    baseUrl: core.models[0].baseUrl,
    ...(apiKey === "" ? {} : { apiKey }),
    api: core.api,
    models: core.models.map((model) => ({
      id: model.id,
      name: model.name,
      reasoning: model.reasoning,
      input: model.input,
      cost: model.cost,
      contextWindow: model.contextWindow,
      maxTokens: model.maxTokens,
      rank: model.rank,
      label: model.label,
    })),
    streamSimple: core.streamSimple,
  });
}
