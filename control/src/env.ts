// Bindings, secrets and vars of the fv-control Worker (wrangler.toml,
// docs/control/README.md). Secrets are `wrangler secret put`; nothing here
// ever reaches D1, a log line or a response.

export interface Env {
  // --- bindings
  DB: D1Database; // fv-control
  JOBS_DB?: D1Database; // fv-jobs (releases, deployments; direct workers' jobs), read only
  /** The edge's D1 (EDGE_D1_DATABASE_ID): edge workers' jobs, read only (the Jobs view, src/jobs.ts). */
  EDGE_DB?: D1Database;
  LOGS: R2Bucket; // fv-control-logs
  METRICS?: AnalyticsEngineDataset; // fv_control_metrics
  CLUSTER_OPS: DurableObjectNamespace; // ClusterOps, one per cluster
  ASSETS?: Fetcher; // public/
  /** The edge Worker as a service binding: a Worker cannot fetch another workers.dev Worker of its account (error 1042). */
  EDGE?: Fetcher;

  // --- secrets (never logged, never returned)
  RUNPOD_API_KEY: string;
  /** Dedicated shared secret for trusted fv-edge -> fv-control serverless dispatch. Unset disables it. */
  FV_CONTROL_TOKEN?: string;
  /** Comma-separated endpoint row IDs/names explicitly enabled for fv-edge queue dispatch. */
  FV_EDGE_SERVERLESS_ENDPOINTS?: string;
  /** Scoped Cloudflare API token (Account Analytics Read): the Analytics Engine SQL API (charts). */
  CLOUDFLARE_API_TOKEN?: string;
  /** The old secret name of CLOUDFLARE_API_TOKEN, read while it is unset (wrangler reads CLOUDFLARE_API_KEY as the
   * Global API Key, so the token moved to CLOUDFLARE_API_TOKEN; `cfApiToken`). */
  CLOUDFLARE_API_KEY?: string;
  GITHUB_PAT?: string;
  /** Fine-grained PAT, Administration read/write + Actions read: the build pods' GitHub runners (docs/dev/build-pods-fv-control.md). Unset: GITHUB_PAT. */
  GITHUB_RUNNER_PAT?: string;
  /** An R2 S3 key scoped to the build cache bucket (sccache + deps seeds), put into build pods' env. Unset: no R2 cache. */
  BUILD_CACHE_R2_ACCESS_KEY_ID?: string;
  BUILD_CACHE_R2_SECRET_ACCESS_KEY?: string;
  /** CloudRift API key (docs/ops/cloudrift.md). Unset: the CloudRift provider is off. */
  CLOUDRIFT_API_KEY?: string;
  /** GMI Cloud API key (docs/serve/deploy-gmi-brev.md). Unset: the gmi provider is off. */
  GMI_API_KEY?: string;
  /** NVIDIA Brev API key / token (docs/serve/deploy-gmi-brev.md). Unset: the brev provider is off. */
  BREV_API_TOKEN?: string;
  /** JSON {KEY: value} of the worker secrets Runpod pods get as {{ RUNPOD_SECRET_… }} references
   * (FV_CF_ACCOUNT_ID, FV_R2_*, …): GMI / Brev pods get these values instead. Unset: they go without. */
  FV_PROVIDER_SECRET_ENV?: string;
  /** A read-only R2 S3 key of the weights bucket (docs/ops/r2-weights.md §4): fv-control presigns the pods' weight
   * URLs with it (weights_source r2); pods never get it. Unset: weights_source r2 is refused. */
  WEIGHTS_R2_ACCESS_KEY_ID?: string;
  WEIGHTS_R2_SECRET_ACCESS_KEY?: string;
  /** Cloudflare API token with Tunnel edit (account) and DNS edit (FV_TUNNEL_ZONE): named pod tunnels (tunnels.ts).
   * Unset: GMI / Brev pods use quick tunnels. */
  CF_TUNNEL_API_TOKEN?: string;
  /** 32+ random bytes, base64: seals cluster secrets and secret env values in D1 (AES-256-GCM). */
  CONTROL_KEK: string;
  /** 32+ random bytes: signs session cookies and CSRF tokens (HMAC-SHA256); also the passphrase pepper. */
  SESSION_SECRET: string;
  /** pbkdf2-sha256$<iter>$<salt b64>$<hash b64> of the owner passphrase (passphrase mode). */
  OWNER_PASSPHRASE_HASH?: string;
  /** The edge Worker's FV_INTERNAL_TOKEN (control_plane = edge: every worker's). */
  EDGE_INTERNAL_TOKEN?: string;
  /** The edge Worker's FV_ADMIN_TOKEN (keys, the families view). */
  EDGE_ADMIN_TOKEN?: string;

  // --- vars
  ENVIRONMENT?: string; // staging | production
  /** The Cloudflare account id (`cfAccountId`). */
  CLOUDFLARE_ACCOUNT_ID?: string;
  /** The old var name of CLOUDFLARE_ACCOUNT_ID, read while it is unset. */
  CF_ACCOUNT_ID?: string;
  /** Cloudflare Access: when both are set, every request needs a valid Access JWT. */
  ACCESS_TEAM_DOMAIN?: string; // https://<team>.cloudflareaccess.com
  ACCESS_AUD?: string;
  OWNER_EMAILS?: string; // comma list allowed through Access (empty: any Access identity)
  GITHUB_REPO?: string; // owner/repo
  RELEASE_WORKFLOW?: string; // release.yml
  SERVE_REPO?: string; // ghcr.io/zaitrarrio/fastvideo-rs-serve
  // Upstream bases (tests point them at a mock server).
  /** Runpod REST v2 (`https://api.runpod.io/v2`: pods, templates, serverless endpoints, billing, the catalog). v1
   * (`rest.runpod.io/v1`) is retired. `RUNPOD_REST2` was the v2 base while v1 was still in use and is still read. */
  RUNPOD_REST?: string;
  RUNPOD_REST2?: string;
  RUNPOD_GRAPHQL?: string;
  RUNPOD_HAPI?: string;
  GITHUB_API?: string;
  GHCR?: string;
  CF_API?: string;
  /** `https://{pod}-8000.proxy.runpod.net`; tests: a mock. */
  POD_URL_TEMPLATE?: string;
  /** Public base URL of this Worker (log ingest URL given to pods). */
  PUBLIC_URL?: string;
  /** The account's default balance floor in $ (CLAUDE.md: stop before $8). */
  BALANCE_FLOOR?: string;
  /** control_plane = edge: the edge Worker's public URL (docs/serve/edge-control-plane.md). */
  EDGE_URL?: string;
  /** The edge's D1 database id (its `api_keys` and the workers' job store); FV_D1_DATABASE_ID of edge workers. */
  EDGE_D1_DATABASE_ID?: string;
  /** The edge's outputs bucket (its OUTPUTS binding): FV_R2_BUCKET of edge workers, whose result URLs are presigned there. Unset: edge workers get no R2. */
  EDGE_OUTPUTS_BUCKET?: string;
  /** CloudRift: API base (tests: a mock), protocol version, the unit of an
   * instance's resource_info.cost_per_hour (cents, the live unit on
   * 2026-10-06, by default; usd only if CloudRift changes it) and the
   * CloudRift balance floor in $ (default BALANCE_FLOOR). */
  CLOUDRIFT_API?: string;
  CLOUDRIFT_API_VERSION?: string;
  CLOUDRIFT_COST_UNIT?: string;
  CLOUDRIFT_BALANCE_FLOOR?: string;
  /** GMI Cloud (docs/serve/deploy-gmi-brev.md §2): API base (tests: a mock), the
   * product ids pods may use (comma list; the owner gets them from GMI), the
   * default IDC, the monthly budget in $ (no balance API: unset refuses
   * launches), and what `price` of /v1/containers/products is divided by to
   * get $/hr (UNVERIFIED unit; default 100, cents). */
  GMI_API?: string;
  GMI_PRODUCTS?: string;
  GMI_DEFAULT_IDC?: string;
  GMI_BUDGET_USD?: string;
  GMI_PRICE_DIVISOR?: string;
  /** NVIDIA Brev (§3): API base (the CLI's, SRC; tests: a mock), the org id,
   * the instance types pods may use (comma list: the allow-list), $/hr
   * overrides as JSON {"<type>": usd} (else the live instance-type list), the
   * monthly budget in $ (parked instances' storage counts). */
  BREV_API_URL?: string;
  BREV_ORG_ID?: string;
  BREV_INSTANCE_TYPES?: string;
  BREV_PRICES?: string;
  BREV_BUDGET_USD?: string;
  /** Keep-on-stop (brev-park.ts): seconds a restarted parked instance may take to run again before it is held
   * for the owner and a fresh one is made (default 900). */
  BREV_RESTART_TIMEOUT_S?: string;
  /** A warm restart: how long to wait for a workspace still STOPPING before its start (default 60). */
  BREV_STOPPING_WAIT_S?: string;
  /** "0": a weights_source r2 boot takes the aux files (TAE, LPIPS) from their pinned URLs instead of R2's auxiliary/* trees. */
  WEIGHTS_R2_AUX?: string;
  /** A started workspace still STOPPED this long gets the start once more (default 180; 0 never). */
  BREV_RESTART_RETRY_S?: string;
  /** A warm restart whose start Brev failed for capacity (environment.tasks: InsufficientCapacity): starts sent again
   * (default 3) and the seconds between them (default 75); still failing, the VM stays parked and a fresh one is made. */
  BREV_CAPACITY_RETRIES?: string;
  BREV_CAPACITY_RETRY_S?: string;
  /** A started workspace still STOPPED this long raises brev_restart_stuck (default 300). */
  BREV_RESTART_ALERT_S?: string;
  /** Keep-on-stop: seconds after a Brev instance was held (failed boot / restart) before a launch may reuse it
   * (default 900; Unpark reuses it at once). */
  BREV_HELD_REUSE_AFTER_S?: string;
  /** "0": create every Brev workspace with isStoppable false (default: true for a type the listing marks stoppable;
   * brev-cli's entity says the flag is "used for autostop only", UNVERIFIED whether the server's stop needs it). */
  BREV_IS_STOPPABLE?: string;
  /** Owner rule 2026-10-13 (brev-park.ts): a Brev VM whose stop does not succeed is deleted. A stop Brev accepted must
   * leave the VM STOPPED within this many seconds, else it is deleted (default 600). */
  BREV_STOP_TIMEOUT_S?: string;
  /** A stop that came while the VM was still DEPLOYING: seconds to wait for it to leave DEPLOYING (then the stop is
   * sent) before it is deleted (default 900). */
  BREV_DEPLOYING_WAIT_S?: string;
  /** Seconds between the tries of a stop Brev answers with a transient error (3 tries; default 3). */
  BREV_STOP_RETRY_S?: string;
  /** The R2 weights store (r2weights.ts, docs/ops/r2-weights.md): its bucket (default fv-weights), the S3 endpoint
   * (default https://<CLOUDFLARE_ACCOUNT_ID>.r2.cloudflarestorage.com; tests: a mock), the presigned URLs' lifetime in s
   * (default 3600, 300-21600), and published trees beyond scripts/gpu/weights-r2.tsv as JSON {dest: {rev, files,
   * bytes, manifest_sha256, source}} (tests; an owner's stopgap until the next deploy). */
  WEIGHTS_R2_BUCKET?: string;
  WEIGHTS_R2_ENDPOINT?: string;
  WEIGHTS_R2_URL_TTL_S?: string;
  WEIGHTS_R2_EXTRA_TREES?: string;
  /** JSON {"<volume id>": "<data centre>"}: network volumes the owner made as R2 caches for serverless endpoints with
   * weights_source r2 (docs/ops/r2-weights.md §9.4; add-only, filled from R2). Unset: no cache volume (the default). */
  FV_SLS_R2_CACHE_VOLUMES?: string;
  /** "1": the owner approves Hub downloads at boot (weights_source = hub). Unset: refused (CLAUDE.md: large downloads need approval). */
  FV_HUB_DOWNLOADS_APPROVED?: string;
  /** Tests: the URLs a GMI / Brev pod may report as its endpoint (default: Cloudflare quick tunnels, https://<x>.trycloudflare.com). */
  FV_ENDPOINT_URL_RE?: string;
  /** Named pod tunnels (tunnels.ts, docs/serve/deploy-gmi-brev.md §6.4): the host of a GMI / Brev pod
   * (`{pod}-fv-pods.example.com`: one level below the zone, which Universal SSL covers) and its zone. Unset (or
   * CF_TUNNEL_API_TOKEN unset): quick tunnels. */
  FV_TUNNEL_HOST_TEMPLATE?: string;
  FV_TUNNEL_ZONE?: string;
  /** Tests: the URL a pod's named tunnel answers at (default `https://{host}`). */
  FV_TUNNEL_URL_TEMPLATE?: string;
  /** "1": the cron does nothing (tests drive it by hand). */
  CRON_DISABLED?: string;
}

export type Vars = {
  actor: string; // who: access:<email> | owner | token:<name>
  authKind: "access" | "session" | "token" | "ingest";
  sessionId?: string;
  scope?: "read" | "admin" | "ci";
};

/** The Cloudflare account id: CLOUDFLARE_ACCOUNT_ID, else the old name CF_ACCOUNT_ID (undefined: neither). */
export function cfAccountId(e: Env): string | undefined {
  return e.CLOUDFLARE_ACCOUNT_ID || e.CF_ACCOUNT_ID || undefined;
}
/** The scoped Cloudflare API token: CLOUDFLARE_API_TOKEN, else the old secret name CLOUDFLARE_API_KEY. */
export function cfApiToken(e: Env): string | undefined {
  return e.CLOUDFLARE_API_TOKEN || e.CLOUDFLARE_API_KEY || undefined;
}

export const defaults = {
  runpodRest: (e: Env) => e.RUNPOD_REST || e.RUNPOD_REST2 || "https://api.runpod.io/v2",
  runpodGraphql: (e: Env) => e.RUNPOD_GRAPHQL || "https://api.runpod.io/graphql",
  runpodHapi: (e: Env) => e.RUNPOD_HAPI || "https://hapi.runpod.net/v1",
  githubApi: (e: Env) => e.GITHUB_API || "https://api.github.com",
  ghcr: (e: Env) => e.GHCR || "https://ghcr.io",
  cfApi: (e: Env) => e.CF_API || "https://api.cloudflare.com/client/v4",
  githubRepo: (e: Env) => e.GITHUB_REPO || "zaitrarrio/fastvideo-rs",
  releaseWorkflow: (e: Env) => e.RELEASE_WORKFLOW || "release.yml",
  serveRepo: (e: Env) => e.SERVE_REPO || "ghcr.io/zaitrarrio/fastvideo-rs-serve",
  podUrl: (e: Env, pod: string) => (e.POD_URL_TEMPLATE || "https://{pod}-8000.proxy.runpod.net").replaceAll("{pod}", pod),
  balanceFloor: (e: Env) => Number(e.BALANCE_FLOOR || "8"),
  cloudriftFloor: (e: Env) => Number(e.CLOUDRIFT_BALANCE_FLOOR || e.BALANCE_FLOOR || "8"),
};
