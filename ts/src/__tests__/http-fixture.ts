import upstreamContract from "../../../config/codex-upstream-contract.json";
import { resetCodexVersionCache } from "../codex-version.js";

// Fetch stubs only cover HTTP. Keep these suites offline, including version lookup.
export function useHttpFixture(): void {
  process.env.CODEX_AS_API_TRANSPORT = "http";
  resetCodexVersionCache({
    fetchImpl: async () => Response.json({ name: "@openai/codex", version: upstreamContract.upstream.version }),
  });
}
