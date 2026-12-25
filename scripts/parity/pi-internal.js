// Functions that @earendil-works/pi-ai@1.10.0 does not export from its
// package entry point; re-exported from the installed artifact's dist/
// so vectors are generated from the published package on any machine.
// This is a .js shim so `tsc --noEmit` never descends into the dist
// sources.
export {
  splitErrorToolResultImages,
  transformMessages,
} from "../../node_modules/@earendil-works/pi-ai/dist/api/transform-messages.js";
export { sanitizeSurrogates } from "../../node_modules/@earendil-works/pi-ai/dist/utils/sanitize-unicode.js";
export { ownedSlice } from "../../node_modules/@earendil-works/pi-ai/dist/utils/text.js";
export {
  calculateContextTokens,
  estimateContextTokens,
  estimateMessageTokens,
  estimateTextAndImageContentTokens,
  estimateTextTokens,
} from "../../node_modules/@earendil-works/pi-ai/dist/utils/estimate.js";
export {
  adjustMaxTokensForThinking,
  clampMaxTokensToContext,
  clampReasoning,
  clampThinkingBudgetToAnswerRoom,
  resolveSamplingParams,
  thinkingBudgetForLevel,
  DEFAULT_THINKING_BUDGETS,
} from "../../node_modules/@earendil-works/pi-ai/dist/api/simple-options.js";
export { retryProviderRequest } from "../../node_modules/@earendil-works/pi-ai/dist/utils/provider-retry.js";
export {
  formatProviderError,
  normalizeProviderError,
  truncateErrorText,
} from "../../node_modules/@earendil-works/pi-ai/dist/utils/error-body.js";
export { providerHeadersToRecord } from "../../node_modules/@earendil-works/pi-ai/dist/utils/headers.js";
export {
  resolveHttpProxyUrlForTarget,
  UNSUPPORTED_PROXY_PROTOCOL_MESSAGE,
} from "../../node_modules/@earendil-works/pi-ai/dist/utils/node-http-proxy.js";
export {
  findEnvKeys,
  getEnvApiKey,
} from "../../node_modules/@earendil-works/pi-ai/dist/env-api-keys.js";
export {
  getConfigValueEnvVarName,
  getConfigValueEnvVarNames,
  getMissingConfigValueEnvVarNames,
  isCommandConfigValue,
  isConfigValueConfigured,
  resolveConfigValue,
} from "../../node_modules/@earendil-works/pi-coding-agent/dist/core/resolve-config-value.js";
export {
  AuthStorage,
  ReadOnlyAuthStorage,
} from "../../node_modules/@earendil-works/pi-coding-agent/dist/core/auth-storage.js";
export { serializeSessionBranch } from "../../node_modules/@earendil-works/pi-coding-agent/dist/core/session-export.js";
// Built-in tool internals of @earendil-works/pi-coding-agent@1.10.0,
// used by generate-tools.ts.
export {
  applyEditsToNormalizedContent,
  applyReplacementsToOriginal,
  generateEditDiff,
  normalizeForFuzzyMatch,
  normalizeToLF,
} from "../../node_modules/@earendil-works/pi-coding-agent/dist/core/tools/edit-diff.js";
export {
  sliceHead,
  sliceTail,
} from "../../node_modules/@earendil-works/pi-coding-agent/dist/core/tools/truncate.js";
export {
  expandPath,
  resolveReadPath,
  resolveToCwd,
} from "../../node_modules/@earendil-works/pi-coding-agent/dist/core/tools/path-utils.js";
export { detectSupportedImageMimeType } from "../../node_modules/@earendil-works/pi-coding-agent/dist/utils/mime.js";
// Compaction internals of @earendil-works/pi-coding-agent that its package entry does not export, used by
// generate-compaction.ts.
export {
  completeSummarization,
  estimateContextTokens as estimateCompactionContextTokens,
  estimateProjectedContextTokens,
  getSummarizationFailure,
  prepareCompaction,
} from "../../node_modules/@earendil-works/pi-coding-agent/dist/core/compaction/compaction.js";
export {
  computeFileLists,
  createFileOps,
  extractFileOpsFromMessage,
  formatFileOperations,
} from "../../node_modules/@earendil-works/pi-coding-agent/dist/core/compaction/utils.js";
