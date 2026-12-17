// The Cloudflare credentials' names (docs/control/README.md "Secrets"): CLOUDFLARE_ACCOUNT_ID and
// CLOUDFLARE_API_TOKEN, with the old names CF_ACCOUNT_ID / CLOUDFLARE_API_KEY read while the new ones are unset, so
// a deploy before the secrets are re-put keeps working; the scrub removes the token under either name.
import { describe, expect, it } from "vitest";
import { cfAccountId, cfApiToken, type Env } from "../../src/env";
import { scrub } from "../../src/util";

const mk = (over: Partial<Env>): Env => over as Env;

describe("Cloudflare credential names", () => {
  it("the new names", () => {
    expect(cfAccountId(mk({ CLOUDFLARE_ACCOUNT_ID: "acct-new" }))).toBe("acct-new");
    expect(cfApiToken(mk({ CLOUDFLARE_API_TOKEN: "tok-new" }))).toBe("tok-new");
  });
  it("the old names as fallbacks", () => {
    expect(cfAccountId(mk({ CF_ACCOUNT_ID: "acct-old" }))).toBe("acct-old");
    expect(cfApiToken(mk({ CLOUDFLARE_API_KEY: "tok-old" }))).toBe("tok-old");
  });
  it("the new name wins when both are set", () => {
    expect(cfAccountId(mk({ CLOUDFLARE_ACCOUNT_ID: "acct-new", CF_ACCOUNT_ID: "acct-old" }))).toBe("acct-new");
    expect(cfApiToken(mk({ CLOUDFLARE_API_TOKEN: "tok-new", CLOUDFLARE_API_KEY: "tok-old" }))).toBe("tok-new");
  });
  it("neither: undefined (empty strings count as unset)", () => {
    expect(cfAccountId(mk({}))).toBeUndefined();
    expect(cfApiToken(mk({ CLOUDFLARE_API_TOKEN: "" }))).toBeUndefined();
  });
  it("scrub removes the token under either name", () => {
    const env = mk({ CLOUDFLARE_API_TOKEN: "cf_new_0123456789", CLOUDFLARE_API_KEY: "cf_old_0123456789" });
    expect(scrub(env, "a cf_new_0123456789 b cf_old_0123456789")).toBe("a [redacted] b [redacted]");
  });
});
