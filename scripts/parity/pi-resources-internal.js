// Resource-loading internals of @earendil-works/pi-coding-agent@1.10.0
// that its package entry point does not export, re-exported from the installed artifact's dist/ for
// generate-resources.ts.
export {
  expandPromptTemplate,
  loadPromptTemplates,
  parseCommandArgs,
  substituteArgs,
} from "../../node_modules/@earendil-works/pi-coding-agent/dist/core/prompt-templates.js";
export { buildSystemPromptSections } from "../../node_modules/@earendil-works/pi-coding-agent/dist/core/system-prompt.js";
export { BUILTIN_SLASH_COMMANDS } from "../../node_modules/@earendil-works/pi-coding-agent/dist/core/slash-commands.js";
