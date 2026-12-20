# fv-control: the cluster controller

Status: staging, 2026-09-29. Code: `control/` (a Cloudflare Worker), the CLI
`scripts/serve/fv-control.sh`, and log shipping in fv-serve
(`crates/fastvideo-serve/src/log_ship.rs`).

**Staging:** <https://fv-control-staging.maximalize.workers.dev> (Worker
`fv-control-staging` on the account's workers.dev).

fv-control starts and stops clusters of fv-serve workers on Runpod, behind
the edge Worker (the only entry point; the gateway pod was retired
2026-10-06, [edge-control-plane.md](../serve/edge-control-plane.md)) or
called directly. It also:

- keeps env vars at four levels: account, cluster, pool and pod;
- shows each pod's logs;
- tracks what every pod in the account costs;
- gives a dashboard of balance, burn, idle time, excessive spend and
  CPU/GPU utilisation, with alerts.

Everything the UI does is also a JSON API.

## 1. Architecture

```
browser / fv-control.sh / agents ──► Worker fv-control-staging (Hono, TypeScript)
                                       │  /api/*  JSON API (auth below)
                                       │  /ingest/v1/logs  (per-cluster ingest token)
                                       │  static dashboard (public/, Workers static assets)
         cron * * * * * ──────────────►│  collector.ts: snapshot every pod, costs, alerts, backstops
                                       ├─► D1 fv-control   clusters, pods, env, costs, alerts, audit, log tail
                                       ├─► D1 fv-jobs      releases, deployments; direct workers' jobs (read only)
                                       ├─► D1 edge's       edge workers' jobs (EDGE_DB, read only)
                                       ├─► R2 fv-control-logs   log archive (NDJSON, 30-day lifecycle)
                                       ├─► Analytics Engine fv_control_metrics   per-minute samples
                                       └─► Durable Object ClusterOps (one per cluster)
                                             an operation at a time, a step machine on alarms
                                             (up, down, extend, scale, roll, restart),
                                             and live-tail WebSockets (hibernation API)
   Runpod REST + GraphQL + pod log endpoint, GHCR, GitHub, the edge (service binding EDGE), direct workers' admin routes
```

**Language: TypeScript (Hono), not workers-rs.** The reasons:

- The controller is an HTTP/JSON and CRUD application. It shares no code
  with the Rust crates. What it took from the retired `runpod-cluster.sh`
  is shell logic: payloads, env and the boot commands.
- WebCrypto does everything the controller needs, with no dependencies.
  That covers AES-GCM, PBKDF2 and HMAC.
  Its unit tests run the same code under Node.
- The iteration loop is `tsc` + vitest + `wrangler dev` in this container
  in seconds. A Rust build on the build pod takes minutes. The Worker's
  bundle is 54 KiB gzip and it starts in 2 ms.
- The workers-rs dispatcher in `crates/fastvideo-edge` is a hot-path
  scheduler, where Rust pays off. The controller is a separate Worker with
  its own bindings and deploys. The two share no code or state.

**Why one Durable Object per cluster.** A rolling redeploy waits up to 30
min for a new worker and 15 min for a drain. The DO keeps the operation in
its storage and advances it one step per alarm (10 ms to 20 s apart), and
it runs at most one operation per cluster. D1 holds the cluster's spec and
state, and each operation's log (`operations`), so the UI and the cron see
the same thing.

### Files

| file | |
|---|---|
| `control/src/index.ts` | routes (the API) and the cron entry |
| `control/src/auth.ts` | Access JWT, passphrase sessions, CSRF, API tokens |
| `control/src/cluster/spec.ts` | the cluster definition, templates and pool presets |
| `control/src/cluster/catalog.json` | editor suggestions: recipes, model ids, fal apps, engine env keys |
| `control/gen-configs.mjs` | generates `worker-configs.ts`, the R2 and Hub tables from `configs/serve` and the weights TSVs, the family-manifest tables from `families/*.toml` (below), and `launch-gen.ts` from fv-deploy's JSON Schemas |
| `control/src/families-gen.ts`, `control/src/families.ts` | GENERATED: the family manifests (families, variants, every name a config may use, trees, GPU needs); the helpers over them |
| `control/src/cluster/payloads.ts` | boot commands, env, pod payloads (edge and direct workers): a GPU worker is a `Launch` (`workerLaunch`) |
| `control/src/launch-gen.ts`, `control/src/launch.ts` | GENERATED from fv-deploy's schemas (`crates/fastvideo-deploy/schemas`): the `Launch` types and zod validators; the Runpod pod / template / endpoint bodies of a `Launch`, by the Rust provider's rules ([ADR-0018 §7](../adr/0018-fv-deploy.md)) |
| `control/src/cluster/ops.ts` | create / patch / delete, price projection, admin token, probes |
| `control/src/cluster/do.ts` | `ClusterOps`: the operations |
| `control/src/cluster/preflight.ts` | image preflight: each image's revision against the features the spec needs (§4) |
| `control/src/cluster/upwait.ts` | the early verdict of `up`: per-pool status, summary, outcome (§4) |
| `control/src/podlogs.ts` | Runpod container / system log capture from boot, the boot diagnosis (§6) |
| `control/src/boottime.ts` | the boot timeline of every controller pod (§6a) |
| `control/src/standalone.ts`, `control/public/standalone.js` | standalone pods ([standalone-pods.md](standalone-pods.md)) |
| `control/src/collector.ts` | the per-minute snapshot, costs, alerts, backstops, retention |
| `control/src/envvars.ts` | env layers |
| `control/src/logs.ts` | ingest, search, download |
| `control/src/metrics.ts` | Analytics Engine writes and SQL, the Prometheus parser |
| `control/src/github.ts`, `ghcr.ts`, `releases.ts` | release dispatch, CI, image tags, drift |
| `control/migrations/0001_init.sql` | the D1 schema |
| `control/src/serverless/` | Runpod serverless endpoints ([serverless.md](serverless.md)) |
| `control/public/` | the dashboard (no framework, SVG charts) |

### Generated from the family manifests

`families/*.toml` (layer 2, [ADR-0008](../adr/0008-family-manifest-layer-2.md))
is the source of model identity; `control/gen-configs.mjs` derives the
control-plane and script copies from it (plan A4). What the generator owns:

| output | what |
|---|---|
| `control/src/families-gen.ts` (whole file) | `MANIFEST_FAMILIES`, `MANIFEST_VARIANTS` (tier, served names, public names, tasks, recipe name, `trees`, `weight_trees` = trees without `auxiliary/`, `main_tree` = the tree a config's `weights` path replaces, `gpu`), `MODEL_NAMES` (every name a serve config's `[[models]] variant` or a pool model's `recipe` may use, resolved as the engine's `model_from_config` does since plan A3: tier alias → first variant of its tier in file order, variant id, served name; a variant's `recipe_name` is what the capabilities report, not a config name). There is no recipe-alias table: the engine resolves exactly these names |
| `control/src/volumes.ts` region `EU_TREES` | copied from `scripts/gpu/volumes.sh` `FV_EU_VOLUME_TREES` (an ops fact: what `r2-fill-volume.sh` wrote; the shell stays the hand-written source) |
| `scripts/gcp/families.tsv` columns `weight_trees`, `served` | from each row's Runpod twin config's `[[models]] variant`s (the rows themselves: `deploy/deploy.toml`, below) |
| `scripts/gpu/verify-weights.sh` region `variant_trees` | the `variant:<id>` cells: a variant's trees as the manifest names them |

Consumers derive from the tables instead of restating: `recipe-trees.ts`
(`required` = the variant's `weight_trees`; hand-written: the pre-quantized
trees and the notes),
`presets.ts` (`weights` and `min_vram_gb` of every model preset come from
its models' recipes), `schemas.ts` (the `family` enum).

Cross-checks (`crossChecks`, run by `--check`): every manifest tree is a dest
of `weights-manifest.tsv` / `weights-r2.tsv`; `cluster/catalog.json` names
only families, models and recipes the manifests know (no exceptions since
plan A3 made `longlive-1.3b` and `h3-lightx2v-turbo-v01` variants);
`volumes.sh` names
published trees; `serverless/serves.ts` `RECIPES` gives every name the
manifests' tier. Since plan A3 the engine accepts no other names (the
contract names `4step-vsa`, `8step`, `sol_h3`, `trim-8step`, an empty recipe
and the `family` key are gone; a config names the variant).

### Generated from the deployment data

`deploy/deploy.toml` ([ADR-0011](../adr/0011-deploy-section.md), plan C1) is
the source of deployment data: the image variants, the pool presets (the
deployment unit: one pool, one image variant, one worker config, its models,
queue, timeouts and disk), the family presets (members, hand-chosen card
class, what they leave out), the GCP rows, the dispatch family of each model
family and the autoscale pools. `crates/fastvideo-manifest` (module
`deploy`) types and validates it against the family manifests; the generator
owns:

| output | what |
|---|---|
| `control/src/deploy-gen.ts` (whole file) | `DEPLOY_IMAGES`, `DEPLOY_PRESETS` (each model resolved to its variant and family; `inline`: the image does not carry the config), `DEPLOY_FAMILY_PRESETS`, `DISPATCH_FAMILY` |
| `control/src/enums.ts` regions | `SERVE_IMAGES` (the built images: `cuda`, `cpu`), `POOL_PRESET_IDS` (model presets, then family presets) |
| `control/src/cluster/worker-configs.ts` | every `configs/serve/runpod*.toml`, sent inline (`FV_WORKER_TOML_B64`) at boot: no serve image bakes a config |
| `scripts/serve/variants.sh` region | the image table, `FV_IMAGES`, `FV_CUDA_IMAGE` |
| `configs/autoscale.toml` region | the `[[autoscale.pools]]`, copied with their comments |
| `docs/serve/images.md` region | the image table |
| `scripts/gcp/families.tsv` (whole file) | the `[[gcp]]` rows; `weight_trees` / `served` from each row's Runpod twin config |

`docker/gpucheck.Dockerfile` is not generated: its hand-written `serve-cuda` / `serve-cpu` stages are checked against the data (`deployChecks`).

`presets.ts` builds `STANDARD_POOLS`, `MODEL_PRESETS` and `FAMILY_PRESETS`
from `deploy-gen.ts` (weights and `min_vram_gb` of a model preset still come
from the family manifests); its family rules (`H3_FAMILY_MEMBERS`, …) stay
code and `test/unit/templates.test.ts` compares them with the listed
members. `deployChecks` (run by `--check`): the named configs exist, the
hand-written `serve-cpu` stage and `serve-image.yml`'s build lists name the
image variants, the GCP cells are `verify-weights.sh` cells, the autoscale
prices cover the pools' GPU types, the only volume is the EU one.

Still hand-written (ADR-0011 §7): the autoscaler's own settings and prices,
the `serve-cpu` stage and the CI build lists (cross-checked), the
component-level `verify-weights.sh` cells, `EDGE_FAMILIES` (routing code),
`TEMPLATES` / `WAN_FAMILY_LEFT_OUT` / `H3_DRAFT`, `regions.ts`,
`catalog.json`'s descriptions. Adding a preset: a `[[presets]]` table in
`deploy/deploy.toml` naming variant ids, its config under `configs/serve`,
then `node gen-configs.mjs`.

```bash
cd control
node gen-configs.mjs            # rewrite (after the cross-checks pass)
node gen-configs.mjs --check    # CI: .github/workflows/control.yml, test/unit/payloads.test.ts
```

## 2. Auth

The controller holds the account's Runpod key, so every route but
`/healthz`, `/api/auth/*` and the ingest endpoint needs auth. It supports
two modes.

**Cloudflare Access (preferred).** This mode is on when the vars
`ACCESS_TEAM_DOMAIN` (`https://<team>.cloudflareaccess.com`) and
`ACCESS_AUD` (the application's AUD tag) are set:

- Every `/api` request needs a valid `Cf-Access-Jwt-Assertion` (or
  `CF_Authorization` cookie). The Worker checks it: RS256 against the
  team's JWKS, `aud`, `iss` and `exp`.
- The identity must be in `OWNER_EMAILS` when that is set.
- Scripts use an Access service token, which Access turns into a JWT.
- The Access application must bypass `/ingest/*`: pods authenticate
  there with their cluster's ingest token.

**Owner passphrase (the fallback, and what staging uses).**

- `OWNER_PASSPHRASE_HASH` is a Worker secret:
  `pbkdf2-sha256$100000$salt$hash`. The passphrase is first HMAC'ed with
  the `SESSION_SECRET` pepper, then run through PBKDF2-SHA256 (Workers
  allow at most 100 000 iterations).
- The passphrase is generated with about 125 bits of entropy, which is
  what makes it hard to guess. The KDF slows down guessing if the hash
  and pepper ever leak.
- Login sets `__Host-fvc_session` (HttpOnly, Secure, SameSite=Strict,
  12 h). The cookie is an HMAC-signed session id, backed by the `sessions`
  table, so logout revokes it.
- Every mutating request on a session needs `x-csrf-token` (an HMAC of the
  session id, returned by login and `/api/auth/me`) and a same-origin
  `Origin`.
- Rate limits (in D1): 5 login attempts per IP per 15 min, and 30 per
  hour in total.

**API tokens** (Settings → API tokens, or `POST /api/tokens` from a
session) are for `fv-control.sh` and agents:

- A token is `fvc_…`, stored as SHA-256, with scope `read` or `admin` and
  a 90-day expiry. It can be revoked.
- A read token cannot mutate, and no token can mint tokens.
- Tokens work in passphrase mode. Behind Access they also need a service
  token.

**Audit.** Every mutating action writes a row to `audit`: who, what, when,
before and after, ok, detail and IP. That includes failed logins, token
mints, spec and env changes (secret values masked), every operation,
admin-token reveals, key mints, release dispatches, policy changes and
the policy engine's own actions (`policy:*`).

**Choice for staging: passphrase.** Zero Trust is not enabled on the
account (`access/apps` answers "Access is not enabled"), and the deploy
token has no Access permissions. To switch to Access:

1. Enable Zero Trust in the dashboard.
2. Create a self-hosted Access application for
   `fv-control-staging.maximalize.workers.dev`, with an allow policy for
   the owner's email and a bypass for `/ingest/*`.
3. Set `ACCESS_TEAM_DOMAIN`, `ACCESS_AUD` and `OWNER_EMAILS` as vars and
   redeploy.

**How the owner logs in.** Open the URL and enter the passphrase stored in
`/root/.config/fv/fv-control-staging-passphrase` (mode 600, on the agent
container). To rotate it: hash a new passphrase with `hashPassphrase` in
`control/test/harness.mjs` (using the same `SESSION_SECRET`), then run
`wrangler secret put OWNER_PASSPHRASE_HASH --env staging`.

### Secrets

These are Worker secrets (`wrangler secret put/bulk --env staging`). They
are never in code, D1, logs or responses. `scrub()` removes them from every
upstream error message, audit detail and ingested log line.

| secret | use |
|---|---|
| `RUNPOD_API_KEY` | Runpod REST, GraphQL and the pod log endpoint. It is also passed to each edge worker as `FV_BACKSTOP_API_KEY` for its watchdog |
| `CLOUDFLARE_API_TOKEN` | a scoped Cloudflare API token: the Analytics Engine SQL API (charts). Its old name `CLOUDFLARE_API_KEY` is read while `CLOUDFLARE_API_TOKEN` is unset (see below) |
| `GITHUB_PAT` | `release.yml` dispatch, CI status |
| `GITHUB_RUNNER_PAT` | optional, build pods (§8a): fine-grained, Administration read/write + Actions read on the repository; mints runner registration tokens, lists and removes runners, reads queued jobs and `scripts/dev/build-pod-server.py` / `build-pod.sh` at `main`. Unset: `GITHUB_PAT` is used |
| `BUILD_CACHE_R2_ACCESS_KEY_ID`, `BUILD_CACHE_R2_SECRET_ACCESS_KEY` | optional, build pods (§8a): an R2 key scoped to the bucket `fv-build-cache`, put into each build pod's env for sccache and the deps seeds |
| `CONTROL_KEK` | 32 bytes; AES-256-GCM for cluster secrets and secret env values in D1 (associated data = the row) |
| `SESSION_SECRET` | 32 bytes; session and CSRF HMACs, passphrase pepper |
| `OWNER_PASSPHRASE_HASH` | see above |
| `EDGE_INTERNAL_TOKEN`, `EDGE_ADMIN_TOKEN` | the edge Worker's `FV_INTERNAL_TOKEN` and `FV_ADMIN_TOKEN` (`control_plane: "edge"` clusters, below). With `EDGE_URL`, `EDGE_D1_DATABASE_ID` and `EDGE_OUTPUTS_BUCKET`, set by `scripts/serve/fv-control.sh edge-link staging` from `scripts/serve/cf-edge.sh`'s state |

A cluster's own secrets are generated by the controller and sealed in D1:
internal token, URL-signing key, a direct cluster's admin token, and the
log ingest token (also stored as a SHA-256).
Local copies of the staging values are in `/root/.config/fv/` (mode 600):
`fv-control-staging-secrets.json`, `fv-control-staging-passphrase` and
`fv-control-token` (the CLI's API token).

### Cloudflare credentials

The Cloudflare credentials have one pair of names everywhere (owner
decision, 2026-12-17): `CLOUDFLARE_ACCOUNT_ID` (the account id) and
`CLOUDFLARE_API_TOKEN` (a scoped API token, wrangler's name; wrangler reads
`CLOUDFLARE_API_KEY` as the Global API Key, which also wants
`CLOUDFLARE_EMAIL`, so a scoped token under that name breaks it). The
Worker's var is `CLOUDFLARE_ACCOUNT_ID` (`wrangler.toml`) and its secret
`CLOUDFLARE_API_TOKEN`. A Worker deployed before the secret is re-put keeps
working: it reads the old names `CF_ACCOUNT_ID` / `CLOUDFLARE_API_KEY` while
the new ones are unset (`cfAccountId` / `cfApiToken` in `src/env.ts`). To
move: `wrangler secret put CLOUDFLARE_API_TOKEN --env staging` (the same
value), then `wrangler secret delete CLOUDFLARE_API_KEY --env staging`.
`CF_TUNNEL_API_TOKEN` is a different credential (Tunnel + DNS edit) and
keeps its name. Pods' Runpod secrets (`fv_cf_account_id`,
`fv_cf_api_token`, `fv_cf_stream_api_token`) and fv-serve's `FV_CF_*`
variables are unchanged; fv-serve also reads `CLOUDFLARE_ACCOUNT_ID` /
`CLOUDFLARE_API_TOKEN` when its `FV_CF_*` names are unset.

The owner's token (`/root/.config/fv/cf_api_token`) deploys the Worker
and is also the Worker's `CLOUDFLARE_API_TOKEN`. It **cannot mint tokens**:
`/user/tokens` and `/accounts/<id>/tokens` answer 9109 "Unauthorized". So
no narrower `fv-control-staging-*` token was created.

To let agents create least-privilege tokens, add **User → API Tokens:
Edit** (or **Account → Account API Tokens: Edit**) to the base token. Then
create:

| name | permissions | purpose |
|---|---|---|
| `fv-control-staging-deploy` | Account: Workers Scripts Edit, D1 Edit, Workers R2 Storage Edit, Account Analytics Read | deploys (shareable with the fastvideo-edge DO agent: same scopes) |
| `fv-control-staging-runtime` | Account Analytics Read | the Worker's `CLOUDFLARE_API_TOKEN` (read-only AE SQL) |

To enable Cloudflare Access, the token also needs **Access: Apps and
Policies Edit**, **Access: Organizations, Identity Providers, and Groups
Edit** and **Access: Service Tokens Edit**, and Zero Trust must be
enabled once in the dashboard.

## 3. Deployment

```bash
scripts/serve/fv-control.sh deploy staging     # npm ci, tsc, unit tests, D1 migrations, wrangler deploy
```

Resources, created once:

- D1 `fv-control` (`b883b6a2-…`).
- R2 `fv-control-logs`, with lifecycle rule `expire-logs` (prefix
  `logs/`, 30 days).
- The Analytics Engine dataset `fv_control_metrics`, created on the first
  write.
- DO class `ClusterOps` (SQLite-backed).
- Cron `* * * * *`.

`wrangler.toml` binds D1 `fv-jobs` read-only as `JOBS_DB`, for releases,
the deployment registry and direct workers' jobs, and the edge's D1
(`fv-edge-staging`, the database `EDGE_D1_DATABASE_ID` names) read-only as
`EDGE_DB`, for edge workers' jobs (the Jobs view, §8c). The default (dev)
environment binds local stand-ins of both. `PUBLIC_URL` is the address pods ship logs
to.

A production controller would be an `[env.production]` block with its own
D1, R2, secrets and URL. It also needs Access first.

## 4. Clusters

A **spec** (`control/src/cluster/spec.ts`) holds:

- `control_plane`: `edge` (default) or `direct`. An **edge cluster**: the
  edge Worker (`EDGE_URL`) is its only entry point and
  every worker is an API front behind it
  ([edge-control-plane.md](../serve/edge-control-plane.md)). The workers
  get the edge's internal token and URL, `FV_DISPATCH_FRONT=1`, their
  families (from each model's family: `h3`, `ltx2` → `ltx`, causal `wan`
  recipes → `sfwan`, other `wan` → `wan`, fake models → `fake`; a pool's
  `family` overrides), direct uploads through the edge, the edge's D1
  (`EDGE_D1_DATABASE_ID`) instead of the account's job store, and the
  edge's outputs bucket (`EDGE_OUTPUTS_BUCKET`) as `FV_R2_BUCKET`, where
  their results land and their result URLs are presigned (never the
  account's production bucket; without it they get no R2). fv-control
  reaches the edge through the `EDGE` service binding: a Worker cannot
  fetch another `workers.dev` Worker of its account (error 1042). Their boot (`EDGE_WORKER_BOOT`) exports the pod's own proxy
  URL as `FV_DISPATCH_ENDPOINT` and runs a backstop watchdog: at the
  deadline or below `min_balance` each worker deletes its own pod (the
  cron's deadline backstop holds as well). `up` checks the edge (`register`)
  before any pod is made and waits until each pool has a ready front in the
  edge's families view. Keys, the admin token and the pools view are the
  edge's. One edge cluster runs at a time; a second one's `up` fails.
  An `extend` moves fv-control's deadline; the
  workers keep their launch deadline until they are restarted
  (`Env: apply`).

- `image`: exactly one of `channel` (`stable`, `latest`, …), `sha`, or
  `ref`. A channel or sha gives per-variant images (`<variant>-<channel>`,
  `<variant>-sha-<sha>`). A ref gives one all-in-one image. Images are
  resolved to digests at start, and `:stable` falls back to `:latest` as
  in the scripts.
- `regions`: `eu` is volume `bz0ofkfx45` in EU-RO-1 (RTX PRO 6000; H3 + LTX trees only since 2026-10-13, other presets default to `weights_source r2`). The
  default and the only available region is `["eu"]`. `us` (US-CA-2) is
  unavailable: Runpod deleted its weights volume (`s2k01690bi`) on about
  2026-10-05, and the owner chose EU only (2026-10-06). A spec that names
  `us` is rejected with a 400, not silently trimmed, so a saved cluster never
  changes placement behind the owner's back. A stored spec that still names
  `us` cannot start, scale, roll or restart (409) until it is edited, and
  placement skips `us` in any case. When US is rebuilt, setting
  `US_VOLUME_ID` in `control/src/cluster/regions.ts` brings the region back
  (`docs/ops/runpod-volumes.md`).
  `regions` places only the Runpod pools that mount the weights volume.
- `data_centers` (optional; owner 2026-10-14): where the Runpod pools
  *without* the weights volume run. That is a GPU pool with
  `weights_source` `r2`, `hub` or `none`, or with `weights_source` unset
  when its default is `r2` (a preset whose trees are not on the EU volume:
  wan, fastwan21, sfwan, longlive, the FastH3 Trim and H3 LoRA presets), or
  a CPU pool with `volume` off. The list is any Runpod data centres, tried in
  order, each with every GPU type of the pool in order. A last `"any"` sends
  no `dataCenterIds`, so Runpod places the pod. A pool's own `data_centers`
  win. Unset: the regions' data centre (EU-RO-1), as before.
  - Pools that mount the volume (the H3 and LTX presets by default) stay in
    `regions`. They are valid next to `data_centers`; the editor warns that
    they run in EU-RO-1.
  - GMI / Brev pools ignore both and run at their provider.
  - `cluster/payloads.ts poolDataCenters` / `workerPlacements` place the
    pods; the stock outlook asks Runpod for each named data centre and says
    "then any data centre" for `"any"`.
  - Stored specs without the field read and place exactly as before
    (`regions: ["eu"]` stays the default).
- `pools[].provider`: `runpod` (default), `gmi` or `brev`, per pool. A
  cluster may mix them or use one only; nothing at the cluster level is
  Runpod-only (`regions` keeps its nominal default). The provider gates
  hold: a provider is off until its keys are set, and `weights_source hub`
  needs `hub_download_approved` and the Worker's
  `FV_HUB_DOWNLOADS_APPROVED=1`. The cluster page lists where each pool
  runs (provider, data centres or volume region) under Placement and in
  each pool's header.
- `auth`: `keys` (default) or `none`: a direct cluster's client auth
  (`FV_AUTH_MODE`). An edge cluster uses the edge's own setting.
- A spec stored before the gateway was retired (a `gateway` block,
  `control_plane: "gateway"`) is read as today's: `enabled: false` gives
  `direct`, anything else `edge`; `gateway.auth` becomes `auth`; the pool
  variant `gateway` becomes `cpu`.
- `pools`: `id`, `count`, `compute` GPU/CPU (the CUDA or the CPU serve
  image), `config` (a `configs/serve` name) or `config_toml`, always sent at
  boot as `FV_WORKER_TOML_B64` (the images bake no config, ADR-0011; a stored
  pool's `variant` is read and dropped, `enums.ts` `legacyVariant`), GPU
  types, regions, static caps (`models` or `fake_models`), and queue and
  timeout limits.
- `cap_s` (backstop), `min_balance` (the edge workers' watchdog floor),
  `balance_floor` (the controller's floor, at least $8), `min_start`,
  `max_gpu_dph`, `auto_stop_idle_min`, `log_shipping`.

The `standard` template is one worker each in h3-turbo, h3-max, ltx and
wan (wan5b). The `tiny-cpu` template is one CPU worker on the `cpu` image
with the fake engine. `longlive` is the LongLive pool alone.

**Family templates: one pod per family** (owner decision 2026-10-18: "for
the presets means all of the weights for a model family and it's variants
are installed onto 1 [pod]"). `h3`, `fasth3`, `ltx`, `wan` and `streaming`
are ONE pool each (one worker by default): a **family preset**
(`FAMILY_PRESETS` in `src/presets.ts`) whose worker config
(`configs/serve/runpod-family-*.toml`, sent inline) lists every variant of
the family, so one fv-serve process on one GPU serves them all. The first
model is resident; every other one is `resident = false` with
`[engine] swap = true`: one DiT at a time, and a request for another variant
unloads the resident one and loads it from the pod's disk (each variant with
its own technique profile and load-time settings: the engine's
`ProcessPlan` and `settings::scope_model`, docs/serve/design.md "Family
pools"). The pool's weights are the union of its members' trees (the
r2 container disk is sized for the union), its GPU fits the largest member,
and the edge routes every variant's model id to it
(`FV_DISPATCH_MODEL_FAMILIES` from the pool's models). The members are derived
from the model presets and the serve catalog (`H3_FAMILY_MEMBERS`, …);
`test/unit/templates.test.ts` fails when a preset's models are missing from
its family's config.

| template | pool | models (resident first) | weights (default source, size, container disk) | GPU | not on it (why) |
|---|---|---|---|---|---|
| `h3` | `h3-family` | 18: fasth3 (turbo), sol-h3 (max), the 480p draft, Ref2V turbo / max, the three TAEH3 previews, Trim (bf16 / NVFP4 / NVFP4 + FP4 attention), the NVFP4 tier (V2, 4-step), the three Turbo LoRAs, VDN-H3 50 / 8-step | r2 (the EU volume lacks the NVFP4, Trim, LoRA and VDN trees): about 396 GB, 485 GB disk | 96 GB, NVFP4 tensor cores: RTX PRO 6000 (B200 fits but is over `max_gpu_dph`) | fasth3-8step-dense (its 148 GB tree: 654 GB of disk); the MXFP8 pre-quantized trees (77 GB: 573 GB of disk; turbo and max quantize at load instead) |
| `fasth3` | `fasth3-family` | 10: fasth3, the draft, the three previews, Trim ×3, V2 NVFP4, 4-step NVFP4 | r2: about 371 GB with turbo's pre-quantized trees, 457 GB disk | RTX PRO 6000 / B200 (NVFP4) | fasth3-8step-dense (disk) |
| `ltx` | `ltx-family` | 4: ltx-turbo, ltx-pro, the guided A2V, Ref2V | the EU volume (about 165 GB) | 80-96 GB, ~38 GB host RAM | ltx-draft (its NVFP4 linears are a process-wide load setting the others do not share) |
| `wan` | `wan` (the preset) | 2: FastWan 2.2 5B turbo, Wan 2.2 5B max | r2 | 32 GB+ | fastwan21 (`FASTVIDEO_VSA=1` is process-wide; its own pool); sfwan / longlive (an SF-Wan pipeline stays resident once loaded: the `streaming` template) |
| `streaming` | `streaming-family` | 2: sfwan21-1.3b, longlive-1.3b (NON-COMMERCIAL) | r2: about 36 GB | 80 GB class (both SF-Wan pipelines stay resident: 26-33 GB peak each) | — |

**GPU validation (2026-10-18, `scripts/gpu/family-pool-validate.sh`, one
RTX PRO 6000 Server, pod `674mivzgycg1u3`, 10 min, about $0.41; raw results
in `artifacts/serve/e2e/family-pool-h3/`).** One fv-serve process (release
build of this branch on the `h3-max` serve image) with
`runpod-family-h3.toml` unchanged, weights from R2 (h3-base, the FastH3
LoRA, fasth3-v2-nvfp4, auxiliary/tae: 206 GB in about 5 min; no
pre-quantized trees, as the preset ships). 480p T2V, seed 1, one after the
other through the native API:

| # | model | what | job run (s) | of which load (s) | denoise (s) | output |
|---|---|---|---|---|---|---|
| boot | fasth3 | resident at start (turbo) | — | 31.9 | — | ready 33 s after start |
| 1 | fasth3 | turbo, resident | 9.2 | 0 | 6.3 | 2 864 229 B |
| 2 | sol-h3 | max: swaps turbo out | 44.7 | 35.7 | 6.0 | 3 619 560 B |
| 3 | sol-h3 | max, resident | 8.6 | 0 | 6.1 | 3 619 560 B (same) |
| 4 | fasth3-v2-nvfp4 | NVFP4 release, no profile: swap across profiles | 36.0 | 23.3 | 10.0 | 3 342 740 B |
| 5 | fasth3 | back to turbo | 43.8 | 34.5 | 6.3 | 2 864 229 B (same as #1) |

Each swap freed the whole previous model (100.5 GB free before every load
of the 96 GB card's 101.3 GB), each model loaded with its own profile
(`h3 technique profile: … (this model's own)`: VSA for turbo, the Sol-H3
engine route for max, none and the release's NVFP4 FFN for V2), and the
repeated requests gave the same output size. A swap costs about 35 s for an
MXFP8 tier quantizing at load (about 23 s for the NVFP4 release). Not
exercised on a GPU: the family's other variants (Ref2V, Trim, the LoRAs,
VDN-H3, the previews), and the `fasth3`, `ltx` and `streaming` family pools
(their configs pass the engine's `shipped_configs_parse` /
`ProcessPlan` checks only).

What a family pool leaves out is in the template's title and `left_out`
(`GET /api/v1/templates`, the deploy catalog), never silent. On GMI / Brev a
family pool may take a larger disk than Runpod's 500 GB.

Stored specs keep the pools they were saved with (a spec stores its pools,
never its template): a cluster saved with the earlier one-pool-per-preset
`h3` template (16 pools) reads, validates and runs unchanged, and every model
preset (`h3-turbo`, `fasth3-v2-nvfp4`, …) stays addable as a pool of its
own. The NVFP4, Trim and LoRA presets load trees that are only in R2: their
pools default to `weights_source r2`.

### 4b. One-click deploy (`#/deploy`)

The console's Deploy page (`ui/forms/deploy.ts`, API in `src/deploy.ts`):

1. **Cluster**: a new one (name, control plane) or an existing cluster.
2. **Model families**: any of the catalog's families (h3, ltx2, wan), or
   "All families".
3. **Per family**: its pools (one preset, the family's standard pool by
   default, or a template of the family: `h3`, `fasth3`, `ltx`, `wan`,
   `streaming`, `longlive`; a family template is ONE pod serving every
   variant, and the form says which models it serves and what it leaves
   out), workers per pool, the provider, the weights, and
   the instance types in the launch form's table (`itable.ts`, the same
   component: Runpod an ordered multi-pick with fallbacks and the data
   centres, GMI / Brev one product; Brev with its disk).
4. **Review** (`POST /api/v1/deploy/plan`, nothing saved): every pool that
   will be created (id, family, preset, workers, where, models), the
   problems at their family, the price projection, or for an existing
   cluster the configuration page's plan (`planSpec`). The checks are the
   configuration page's (`checkSpec`: schema, `normalizeSpec`, live checks).
5. **Deploy** (`POST /api/v1/deploy/apply`): a new cluster is defined and
   started (one pool per family, or the template's pools); an existing one
   gets the pools added through the spec document (`saveDoc`, its version
   from the plan: a save in between answers 409), pool ids made unique
   (`h3-turbo-2`), and is started when it was stopped. A running cluster
   gets the new pools' workers through Scale (the configuration page's
   rule), which the result says.

`GET /api/v1/deploy/catalog` lists the families with their presets and
templates and the clusters. The older one-recipe API (`/api/v1/deploy`,
`/deploy/validate`, `/deploy/recipes`) stays.

![The review: what will be created](img/deploy-review.png)
![Families with their instance types](img/deploy-families-instance-types.png)

**Pool presets** (`POOL_PRESETS` in `spec.ts`; the dashboard's "Add pool"):
the four standard pools plus `ltx-pro` (`ltx25-distill-dense`, recipe
`ltx-pro`; Sage attention on by default on sm_120), `ltx-a2v`, `ltx-ref2v`,
`h3-ref2v`, `fasth3-trim` (FastH3 Trim 8-step on the `h3-max` image, served `h3-trim`;
weights from R2), `h3-larry-turbo` / `h3-lightx2v-turbo` (MiniMax-H3 with a Turbo LoRA folded in
at load, on the `h3-max` image; the adapters from R2, docs/ports/h3-turbo-loras.md), `fastwan21` (the `wan` image, FastWan 2.1 1.3B), `sfwan` (SF-Wan
streaming) and `longlive` (LongLive-1.3B on the `sfwan` image;
**non-commercial** weights), then the family presets `h3-family`,
`fasth3-family`, `ltx-family` and `streaming-family` (§4: one pod, every
variant). They reuse the image variants CI builds; a
config the variant's image does not carry rides inline (`config_toml`,
generated from `configs/serve` by `node gen-configs.mjs`). A pool entry
with a preset's id and nothing else gets the preset. Recipes outside the
fv-serve catalog (the LongLive-Plug `*-plug-*` recipes) are refused: a
worker resolves every pool model against the catalog at start.

**Configuration page** (`#/clusters/new`, `#/cluster/<id>/config`; Clusters →
New cluster / Configure / Clone; `control/ui/cluster/`). Every spec field as a
form, or the raw JSON (CodeMirror, the same schema). As you type,
`POST /api/clusters/validate {spec, id?}` runs the API's own checks (the zod
schema, then `normalizeSpec`, then the name: fixed for an existing cluster,
free for a new one) and returns every problem with its field path, shown at
that field, plus non-blocking warnings. When the spec is valid,
`POST /api/clusters/<id|new>/price {spec}` prices the draft and adds
`availability`: per pool, Runpod's stock (`stockStatus`, and
`maxUnreservedGpuCount` where reported) for each GPU type × data centre it
may land on, and a warning when pools want more of one GPU in one DC than
Runpod reports free (the 2026-10-06 start found no RTX PRO 6000 in
EUR-IS-1 for 2 of 4 pools). Saving shows the diff against the saved spec and
the plan, and saves with the loaded version (409 on a stale edit). The page
starts, stops, extends and scales (a pool whose count differs from its
running workers gets "Scale to N"), follows the running operation's log, and
shows the effective env of every pod (or what a new worker of each pool
would get). The cluster page keeps the raw document with history and
restore.

**Operations** (`POST /api/clusters/<id>/<op>`, one at a time per cluster;
each op's log is in `/api/ops/<id>`):

| op | what it does |
|---|---|
| `start` | Price check (below). Resolve the digests and set the deadline (now + `cap_s`). Edge: check the edge (`register`) first. Create the workers: each region × GPU type in order; a pod over `max_gpu_dph` is deleted at once. Wait until every pool has a ready worker (edge: a ready front in the edge's families view; direct: each worker's `/health`; ≤ 30 min) |
| `stop` | Delete every pod, verify that each is gone (retrying up to 5 times), then clear the state |
| `extend {minutes}` | Refused if the account's burn would take the balance below the floor before the new deadline. Moves fv-control's deadline; edge workers keep their launch deadline until restarted |
| `scale {pool, count}` | Up: projection, create, wait until ready. Down: drain (`POST /fv/v1/internal/drain`), wait until idle (≤ 15 min), delete it |
| `roll {target, pools?}` | Rolling redeploy: new workers, wait for `/health` AVAILABLE with the target digest (edge: ready at the edge), drain the old ones, wait until idle, delete them. Aborts by deleting the new pods. Needs at least 40 min before the deadline and `min_start` |
| `restart {pods?, pools?}` | Rolling env apply: PATCH workers one at a time, each only after the previous one answers again. With `pods` and/or `pools`: just those, whether or not their env changed; the dashboard's "Restart…" picks them |

**Image preflight** (`cluster/preflight.ts`, every `start`, before any pod
is made). Each image's `org.opencontainers.image.revision` label is checked
with GitHub's compare API against the commits that introduced what the spec
asks of it: an edge cluster needs the edge fronts (73d770d, 2026-10-06), and
an older image is **refused**; a direct cluster without direct workers
(6764df8) or log shipping (7ca2e4a) gets a warning. A label or answer that
cannot be read is a warning, never a refusal. `start {skip_image_check:
true}` overrides a refusal (logged).

Why: on 2026-10-06 the owner's edge cluster `h3-and-ltx` started on channel
`stable` = 2cd1ba0 (2026-09-29), a build from before the edge fronts. Its
fv-serve exits at config load on `FV_AUTH_MODE=trust-edge` ("unknown variant
`trust-edge`, expected one of `none`, `keys`, `trust-gateway`", exit 2,
reproduced from the image's binary), before tracing and log shipping start:
the two RTX PRO 6000 pods crash-looped for 14 min with no log and no ready
front. (The CPU pool had no `cpu-stable` tag and fell back to `cpu-latest`,
a post-edge build, so it came up: "1/3".) `stable` must be promoted to a
post-edge build (an owner decision) before edge clusters can use it.

**Early failure** (`cluster/upwait.ts`, `waitReady` in `cluster/do.ts`).
Each pool of an `up` is `starting`, `ready`, `failed` or `no_stock`
(`state.pools`, shown in `GET /api/clusters/<id>` and as the `pool_failed`
alert). While it waits, every 20 s the controller captures and diagnoses each
starting pod's Runpod log (§6): a **crash loop** (an fv-serve exit line, a
missing entrypoint, a panic twice in the tail), an **image error** (pull
denied, manifest unknown) or a pod **stuck** without container output for 15
min fails that pod at once: it is deleted (its log and timeline are kept)
and its pool is `failed` when it has no pod left. A pull still running 6 min
after it started is a slow host: the pod is deleted and **re-placed** (twice
at most). Pools without stock are retried every 3 min while others start.
The wait ends as soon as nothing is starting, not after 30 min, and its error
names every pool that did not come up and why. Its progress line lists the
pools by state (`ready 1/5: fake | starting: h3-max (pulling) | failed:
h3-turbo (crash loop: …) | no stock: h3-ref2v`).

**Direct clusters** (`control_plane: "direct"`): `start` creates only
the workers, and clients call each one at its pod URL. The controller makes
the cluster's admin token and passes it to every worker as `FV_ADMIN_TOKEN`
with `FV_WORKER_DIRECT=1`, so the workers check API keys themselves.
Minted keys live in the shared D1 `api_keys` table. Minting goes to one
worker; a revocation goes to all of them. See
[gateway-less-auth.md](gateway-less-auth.md).

**Payloads.** Workers expose `8000/http` and `70000/tcp` (GPU); the
network volume is mounted at `/workspace`. The env carries the Runpod
secret references, `FV_IMAGE_*`, the log-shipping variables and, on edge
workers, the backstop (`FV_CLUSTER_DEADLINE`, `FV_MIN_BALANCE`,
`FV_BACKSTOP_API_KEY`). Unit tests check the boot commands
(`EDGE_WORKER_BOOT`, the direct worker's) and the generated configs.

**fv-boot** ([ADR-0014](../adr/0014-fv-boot.md)). The serve images carry
`/opt/fastvideo-rs/bin/fv-boot`, the one boot sequence in Rust (driver check,
config, weights plan, sidecar, tunnel and reports, watchdog, exec fv-serve),
driven by the env fv-control already sends. Every shell boot fv-control sends
(`WORKER_BOOT`, `EDGE_WORKER_BOOT`, `WATCHDOG_WORKER_BOOT`, `PROVIDER_BOOT`,
`SLS_BOOT`, `SLS_R2_BOOT`, `SLS_HUB_BOOT`) starts with `PREFER_FV_BOOT_SH`
(`src/fv-boot.ts`): an image with fv-boot runs it, an image from before it
runs the rest of the script, so fv-control and the images can be deployed in
either order. `FV_BOOT_LEGACY=1` in any env layer forces the shell boot (the
rollback switch; fv-boot honours it too where the image entrypoint runs, with
`fv-entry.sh`'s steps only). Recommended rollout (ADR-0014 §6): deploy with
`FV_BOOT_LEGACY=1` in the account layer and lift it per pool after a check of
that kind of host. The shell bodies are deleted, and fv-control sends env
only, once every image a pool, endpoint or channel can start carries fv-boot
(plan C2b). `test/unit/fv-boot-protocol.test.ts` checks fv-control against
the report bodies and log markers fv-boot sends
(`crates/fastvideo-deploy/fixtures/boot-protocol.json`).

**Price check and floor.** `POST /api/clusters/<id>/price` and every
`start`:

- For each pod, the $/hr of the most expensive GPU type it may land on
  (Runpod `securePrice`), or the CPU flavor's estimate.
- The account's current burn plus the cluster's, times the hours to the
  deadline.
- Refused if the balance is below `min_start`, or the projection is below
  `max(balance_floor, BALANCE_FLOOR=8)`.
- Scale-up and extend apply the same check.

**Backstops**, three and independent:

1. Each edge worker's watchdog deletes its own pod at the deadline, or
   below `min_balance`.
2. The controller's cron: a cluster past its deadline gets a `stop`,
   cancelling any running operation. If the DO fails, the pods are
   deleted directly.
3. The balance floor rule: below the floor, the cron stops every
   controller cluster.

## 5. Environment variables

| level | scope id | applies to |
|---|---|---|
| account ("Runpod level") | – | every controller cluster's pods |
| cluster | cluster id | that cluster's pods |
| pool | `<cluster id>:<pool id>` | every worker of that pool, including new ones (scale-up, roll) and after restarts |
| pod | Runpod pod id | that pod |

- **Resolution:** pod > pool > cluster > account > system. The system keys
  (`RESERVED_KEYS` in `payloads.ts`) are the controller's own: tokens,
  deadline, pod list, pool URLs, boot config, `FV_IMAGE_*`,
  `FV_GITHUB_TOKEN`, log shipping. Setting them is refused with 400.
- Keys that must be secret (`ENV_VALUE_TYPES` kind `secret` in
  `enums.ts`): a plain value is refused unless it is a `{{ RUNPOD_SECRET_… }}`
  reference. Today: `FV_CF_STREAM_API_TOKEN`, the Cloudflare Stream token
  that makes Cloudflare the default output of live streams
  (docs/serve/stream-outputs.md "fv-control"; `FV_CF_ACCOUNT_ID` is already
  every pod's, from the Runpod secret `fv_cf_account_id`). Serverless
  specs take it as `"FV_CF_STREAM_API_TOKEN": "{{ RUNPOD_SECRET_fv_cf_stream_api_token }}"`.
  **Done (owner, 2026-10-13):** the Runpod secret `fv_cf_stream_api_token`
  exists (step 3 of the owner setup in docs/serve/stream-outputs.md), so
  that reference resolves on pods and endpoints; never put the value itself
  in a spec or variable.
- A secret variable (`secret: true`) is sealed in D1 and shows as
  `••••••••` in every view and in the audit log. System secrets are masked
  the same way. Runpod secret references (`{{ RUNPOD_SECRET_… }}`) are
  shown and flagged as references.
- `GET /api/clusters/<id>/env` returns each pod's effective env: masked,
  with its source and what it overrides. It also returns `needs_restart`:
  the pods whose applied env hash (recorded at create or PATCH) differs from
  the desired one. Runpod applies an env change only by a PATCH, which
  restarts the container.
- "Apply with a rolling restart" (Env page, or `POST …/restart`) runs the
  `restart` operation.

## 6. Logs

**What Runpod exposes:** the public REST API has no log route
(`/v1/pods/<id>/logs` is 400). The console's endpoint
`https://hapi.runpod.net/v1/pod/<id>/logs` answers with the API key:
`{container: [...], system: [...]}`, a tail only (seen on 2026-10-06: the
whole system log, ~950 lines, and ~650 container lines), with no search, and
gone with the pod. It is undocumented. The controller shows it as "Runpod
container log" for any pod, including external ones, and scrubs secrets
from it.

**Logs from boot** (`podlogs.ts`). The controller copies that tail of every
controller pod (cluster workers and standalone pods) into its own store:
every minute from the cron, and every 20 s while an `up` waits for the pod.
New lines only (a per-pod cursor of timestamp and count,
`pod_log_cursors`, migration `0007_pod_logs.sql`), scrubbed, into D1 `log_lines` with target
`runpod.container` / `runpod.system` and into R2 next to the shipped lines.
So a pod has logs from its first system line (image pull) whatever its
image ships: an image error, a crash before tracing, an image without log
shipping. The same tail gives the pod's boot diagnosis (`pulling`,
`starting`, `running`, `error`, `crashloop`, `image_error`, `stuck`,
`slow_pull`) in `GET /api/pods/<id>/status`.

That alone has no structure, so **fv-serve also ships its logs**
(`crates/fastvideo-serve/src/log_ship.rs`, off by default):

- A tracing layer turns each event into
  `{ts, level, target, fields: {message, …, plus the enclosing spans'
  fields such as job_id and session_id}}`.
- It `try_send`s into a 10 000-line queue and drops when the queue is
  full. It never blocks.
- A tokio task POSTs `{pod, lines}` batches to `FV_LOG_SHIP_URL` with
  `Authorization: Bearer $FV_LOG_SHIP_TOKEN`, every `FV_LOG_SHIP_INTERVAL_MS`
  (2 s) or every `FV_LOG_SHIP_BATCH` (200) lines.
- It stops at `FV_LOG_SHIP_MAX_PER_MIN` (6000) lines per minute. Dropped
  lines are counted and reported in a WARN line.
- It retries 5xx and 429 errors twice with backoff.
- It never ships the HTTP client's own events.
- It is filtered by `FV_LOG_SHIP_LEVEL` (info) after `RUST_LOG`.
- The controller sets these variables on every pod when the spec has
  `log_shipping` (the default). Images built before this change ignore
  them.

**Ingest** (`POST /ingest/v1/logs`):

- It needs the cluster's ingest token, and the pod must belong to that
  cluster.
- Limits: 1 MiB and 2000 lines per batch, 600 batches per minute per
  cluster.
- Each batch goes to R2 at `logs/<cluster>/<pod>/<day>/<hour>/<ts>.ndjson`,
  kept 30 days (bucket lifecycle).
- The lines also go to D1 `log_lines`, the searchable 24 h tail, and to
  the cluster's DO for live-tail WebSockets.

**Log explorer** (Logs page; `control/ui/logs/`, bundled as `public/logs.js`,
loaded on that page only). One list over every log fv-control keeps:

| source (`src`) | what | where |
|---|---|---|
| `pod` | every D1 log line of a pod: what it ships (target: its tracing target), its Runpod container / system log captured from boot (`runpod.container`, `runpod.system`) and the controller's lines about it (`fv-control.boot`: boot milestones); cluster workers and standalone pods (pool `pod`) | D1 `log_lines`, 24 h |
| `op` | the operations' step logs; levels inferred from the text | D1 `operations.log` |
| `audit` | the audit log; failed rows are `error` | D1 `audit` |
| `runpod` | Runpod's own container/system tail of one pod, read live (a controller pod's tail is also in `pod`, captured from boot) | Runpod, the current tail (seen: ~950 system, ~650 container lines) |
| `archive` | one pod's R2 NDJSON, older than the D1 tail (they never overlap) | R2, 30 days |

- **Filters** (all in the URL, so a view is a link): sources, cluster, pool,
  pod, operation, levels (a set; shift-click a level: it and above), time
  range (`5m`…`7d` or absolute UTC), and text or a regex (`.*`), case
  sensitive or not (`Aa`). *filter* mode searches server-side; *find* mode
  keeps every line and highlights matches (n / N jump).
- **Order and grouping:** oldest or newest first; sort by level, source or
  pod; group by pod or level. Pod colors come from the chart palette (both
  themes); warn and error rows are tinted.
- **Select:** click (details: every field, links, copy line / JSON / link),
  shift-click or drag (a range), ctrl-click (add); Ctrl+C copies the
  selection as text.
- **Navigate:** a virtualized list that loads older and newer pages as you
  scroll; a level histogram of the range (click: jump there); jump to a time
  (`t`); context of N lines around a line (`c`, same pod / operation);
  pins (this session) and bookmarks (this browser) of lines and views;
  live tail (`l`) with pause / resume (space) that keeps your scroll
  position; follow one pod (`f`).
- **Keys:** j / k (shift: extend), g / G, `/`, n / N (no search: next warn or
  error), Enter, Esc, c, p, b, f, t, l, space, `?` for the list.
- **Download:** the filtered result (NDJSON or text, server-side, up to
  50 000 lines), the loaded lines, the selection, or a pod's raw archive day.

**API** (all GET; same parameters: `src`, `cluster`, `pool`, `pod`, `op`,
`lv` or `level`, `since` / `until` (unix ms, ISO 8601, or `15m` / `2h` /
`7d`), `q`, `re=1`, `cs=1`):

| route | |
|---|---|
| `/api/logs/query?order=&limit=&cursor=` | one page (≤ 1000) of merged lines `{uid, source, ts, level, cluster_id, cluster, pool, pod_id, pod_name, target, msg, fields}`, ordered by (ts, uid); `next` is the keyset cursor. A regex or case-sensitive search uses the longest literal of the pattern as a LIKE pre-filter (D1 has no REGEXP) and checks in the Worker; it stops at a scan budget and says so (`partial`, `searched_until`) |
| `/api/logs/live?tail=` | new lines since the state the previous call returned (by ingest id, so a late batch is not missed) |
| `/api/logs/context?uid=&before=&after=` | N lines around a pod, op or audit line |
| `/api/logs/facets?buckets=` | a per-level histogram of the range and per-pod counts |
| `/api/logs/export?format=ndjson\|txt` | the filtered result as a download |

`/api/logs` (the CLI's `fv-control.sh logs`), `/api/logs/tail` (WebSocket)
and `/api/logs/download` are unchanged, except that `/api/logs` and
`/api/pods/<id>/logs` take `source=serve|runpod|control` (shipped lines,
lines captured from boot, the controller's boot milestones) and `after_id`
to follow forward (oldest first after that id). Migration `0005_log_explorer.sql`
adds the indexes these use (`log_lines` by cluster and level, `audit` by
target, `operations` by update time).

## 6a. Boot timeline

Every controller pod has a boot timeline (`boottime.ts`, `cluster_pods.boot`):
when each phase happened, from the lines the controller already sees.

| phase | source |
|---|---|
| Runpod create accepted | the controller's record (`created_at`) |
| machine assigned | first system line (`create container …`) |
| image pull start / end | system `… Pulling from …` / `Digest:` or `Status: … up to date` |
| container start | system `start container …: begin` |
| boot script, volume visible | the boot command's `[fv-boot] start` and `[fv-boot] volume: /workspace/weights (N trees)` (stderr; fv-boot prints both, naming `$FV_WEIGHTS`) |
| fv-serve process start | fv-serve's first line (`fv_serve: fv-serve <version>`) |
| connected to the edge | `edge_link: worker: connected to the dispatcher` |
| weights per component | the engine's `[fastvideo] load/io <family> <component> {wall_s, viewed_gb, viewed_gbps}` (text encoder, DiT) and the vision tower line; `loading` / `model resident … seconds=` for the whole model |
| warm-up started (background) | `warmup started (background)` (fast boot B: after READY) |
| warm-up done (background) / warm-up done | `warmup done (background) … seconds=` / the blocking `warmup done … seconds=` |
| fv-serve READY | `FV-SERVE READY` |
| ready | the `up` wait: a ready front at the edge, or `/health` AVAILABLE |

Rows are in time order: with the background warm-up (fast boot B, the
default since 2026-10-07) fv-serve is READY when the weights are resident
and the warm-up rows follow it, labelled "(background)"; `warmup = "blocking"`
(or `FV_WARMUP=blocking`) restores ready-after-warm-up. `/health` says
`warmup: warming | warm | off`. Shipped tracing events mark the same phases. Each new milestone is written
to the pod's log (`fv-control.boot`, e.g. `boot: pull_end at +22.0 s (pull
21 s)`). It is served as `GET /api/pods/<id>/boot` (rows: phase, seconds
after create, duration, detail; and the phase the pod is in now), in
`/status`, on the pod page and the standalone page, and by
`fv-control.sh boot <pod | cluster | standalone name>`.

**Measured 2026-10-06** (one RTX PRO 6000 in EUR-IS-1, h3-turbo, from
Runpod's logs sampled every 5 s; seconds after create):

| phase | latest b51ddcd (edge front) | stable 2cd1ba0 (direct) |
|---|---|---|
| machine assigned / pull start | 0 / +1 | +1 / +2 |
| image pull end | +22 (21 s) | +22 (20 s, not cached) |
| container start / fv-serve start | +24 / +25 | +23 / +24 |
| weights: text encoder | 41.3 s, 25.95 GB at 0.63 GB/s | 32.2 s at 0.81 GB/s |
| weights: vision tower | 1.09 GiB in 21.1 s | 13.1 s |
| weights: DiT | 169.9 s, 98.76 GB at 0.58 GB/s | 120.6 s at 0.82 GB/s |
| every component resident | +208 (load 181.5 s, 108.7 GB) | +156 (load 129.7 s) |
| warm-up done = READY | +269 (60.3 s) | +216 (60.2 s) |
| ready | ~+274 (at the edge) | ~+218 (/health) |

Both images are ~1 GB compressed (stable: 12 layers, two of 439 and 422 MB;
latest: 14 layers, largest 388 MB); the variants of a channel share every
layer but one, the two channels none. The pull is ~20 s; the boot is the
weights read from the network volume at 0.6-0.8 GB/s (two thirds) and the
60 s warm-up. The earlier 10-19 min boots (docs/serve/e2e/cluster.md) were
pulls of the retired all-in-one image on slow hosts; the pull deadline
re-places such a pod (§4).

## 7. Cost model

The collector runs every minute (`collector.ts`):

- One GraphQL call gets every pod of the account: `desiredStatus`,
  `costPerHr`, GPU count and type, DC, image, uptime, per-GPU utilisation
  and memory, and container CPU and memory, plus `clientBalance` and
  `currentSpendPerHr`.
- For each running edge cluster, the edge's families view
  (`/fv/v1/edge/families`) gives per-worker readiness, held jobs and build.
- **Cost accrues for RUNNING pods**: `costPerHr × elapsed` since the last
  sample, capped at 5 min, into `cost_daily(day, pod)`, along with minutes
  and idle minutes. Volume storage of stopped pods is not counted.
- **Attribution:** a controller pod gets `cluster:<name>` (a standalone pod
  `pod:<name>`), also for a few hours after the controller deleted it: Runpod
  lists a deleted pod for a minute or more, and its cost row must not move to
  `external:<prefix>`. Anything else
  is external, matched by name prefix (`attribution` policy: `fv-build`
  → `external:build-pod`, `fv-cluster-` → `external:runpod-cluster.sh` (retired script),
  `fv-b200` → `external:b200-bench`, `loom-` → `external:loom`, …). Failing
  that, the name's first two dash parts, else `external`. External pods
  are counted everywhere and never touched.
- **Dashboard numbers:**
  - balance, and its change over the last hour;
  - burn in $/hr (Runpod's);
  - time to floor: (balance − floor) / burn;
  - spend today;
  - idle burn;
  - per-cluster $/hr and cost today;
  - spend per day by owner (7 days).
- **CloudRift (second provider, docs/ops/cloudrift.md §7).** With
  `CLOUDRIFT_API_KEY` set, the same cron lists CloudRift rentals. Their rows
  in `pods` have `provider = 'cloudrift'` and owner `cloudrift:<fv-kind>`
  (ours, tag `fv-owner:fastvideo-rs`) or `external:cloudrift`, and costs go
  to `cost_daily`. The cron terminates our rentals past their
  `fv-deadline:<unix>` tag or below `CLOUDRIFT_BALANCE_FLOOR`. The CloudRift
  balance is in the overview's `cloudrift` block, separate from Runpod's.
  CloudRift answers money in cents (the balance and `cost_per_hour`, seen
  live 2026-10-06); the client converts to dollars (`CLOUDRIFT_COST_UNIT`
  defaults to `cents`). Only RTX PRO 6000 and RTX 5090 (`rtxpro6000-*`,
  `rtx59-*`) are allowed: the price route refuses other GPUs (400), and the
  cron terminates our live rental on any other type (`cloudrift_type`).
- **GMI Cloud and NVIDIA Brev (launch providers, docs/serve/deploy-gmi-brev.md).**
  A pool or standalone pod with `provider: gmi | brev` runs there (pod ids
  `gmi:<name>` / `brev:<name>`). Secrets `GMI_API_KEY`, `BREV_API_TOKEN`;
  vars `GMI_PRODUCTS`, `GMI_DEFAULT_IDC`, `GMI_BUDGET_USD`,
  `GMI_PRICE_DIVISOR`, `BREV_ORG_ID`, `BREV_INSTANCE_TYPES`, `BREV_PRICES`,
  `BREV_BUDGET_USD`, `FV_HUB_DOWNLOADS_APPROVED`; optional secret
  `FV_PROVIDER_SECRET_ENV`. Each is off (and says why) until its secrets
  are set. The monthly budget the owner enters in the console (the launch
  form's "Monthly budget" under Provider, one-click deploy, Settings →
  Policies `brev_budget_usd` / `gmi_budget_usd`, `PUT
  /api/v1/providers/<p>/budget`, `fv-control.sh budget brev 75`) is stored
  in the policies and overrides the Worker var `BREV_BUDGET_USD` /
  `GMI_BUDGET_USD`; unset (null) falls back to the var (owner report
  2026-10-18: the entered budget was ignored, the var's $10 was used). The cron lists their fv-named instances into `pods`
  (`provider = 'gmi' | 'brev'`, owner `pod:<name>` / `cluster:<name>`),
  books the cost recorded at create, raises `<p>_orphan` for an fv-named
  instance it did not record (never touched), and warns at 80 % of the
  monthly budget and stops that provider's clusters at 100 % (`<p>_budget`;
  neither provider has a balance API). `GET /api/providers` lists all four.
  Their pods are reached through a **named Cloudflare Tunnel per pod**
  (`src/tunnels.ts`, migration 0009 `pod_tunnels`, deploy-gmi-brev.md §6.4)
  when the secret `CF_TUNNEL_API_TOKEN` and the vars
  `FV_TUNNEL_HOST_TEMPLATE` (`{pod}-fv-pods.<zone>`: one level below the
  zone, which Universal SSL covers; deeper is warned about) and
  `FV_TUNNEL_ZONE` are set (with `CLOUDFLARE_ACCOUNT_ID`); else through a quick
  tunnel. fv-control makes the tunnel, its ingress and a proxied CNAME
  (comment `fv-control <pod>`) before the provider's create, gives the pod
  the token in its env only, accepts only that pod's URL, deletes record and
  tunnel with the pod (a parked Brev instance keeps them), and the cron
  deletes leaks and raises `tunnel_orphan` for unrecorded `fv-` tunnels /
  `fv-control` records (never touched). `GET /api/tunnels`,
  `POST /api/tunnels/sweep`; `fv-control.sh tunnels [--all] | sweep`; the
  Pods page's tunnels card.

## 8. Alerts and policies

These are the settings (`/api/policies`, Settings page). Alerts open, refresh
and resolve every minute.

| alert | when | default | auto-action |
|---|---|---|---|
| `pod_idle` | a GPU pod with GPU < `idle_gpu_pct` (5 %) and no running jobs for `idle_min` (30 min) | on | `auto_stop_idle` (off): after `auto_stop_idle_min` (60) the idle worker of a **controller** cluster is drained and removed (a `scale` op); per cluster `auto_stop_idle_min` in the spec |
| `cluster_dph` | a cluster's $/hr > `cluster_dph_max` (15) | on | – |
| `daily_spend` | today's spend > `daily_spend_max` (150) | on | – |
| `balance_margin` | balance < floor + `balance_margin` (10) | on | – |
| `balance_floor` | balance < floor ($8), or < a cluster's own `balance_floor` | on | `stop_on_floor` (**on**): stop controller clusters |
| `deadline` | < 15 min to a cluster's deadline (info); passed (critical) | on | **always**: stop the cluster |
| `pod_down` | a controller pod not answering for `pod_down_min` (10) | on | – |
| `pool_failed` | a pool the last `up` could not bring up: no stock, or its pods failed (crash loop, image error, stuck) | on | – (the `up` already deleted the failed pods) |
| `build_pod` | the shared build pod (`external:build-pod`) up ≥ `build_pod_max_h` (9 h), or idle (no jobs, per its public `/healthz`) `build_pod_idle_grace_min` (15) past its own idle stop | on | `build_pod_backstop` (**on**): stop it, terminate if the stop is refused (`src/buildpod.ts`, docs/dev/build-pod.md) |

Everything is notify-only except the two rules the scripts already had:
the deadline backstop and the balance floor, plus the build pod backstop
the owner asked for on 2026-10-02. Otherwise auto-actions never touch
external pods. Pod health in the pod views comes from the edge's families
view, or a direct worker's `/health` (ready, loading or down).

The dashboard lists the open alerts with a **Resolve** button
(`POST /api/alerts/<id>/resolve`, audited); an alert whose condition still
holds opens again at the next collector pass. Its **Build pod** card is
read only: the pod's own `/healthz` timers (uptime, idle, time to its idle
and cap stops), its last self-stop attempt, the running jobs (no command
lines), and how far the controller's backstop is.

## 8a. Build pods

fv-control manages the CPU build pods (`src/buildpods.ts`; design and the
numbers: docs/dev/build-pods-fv-control.md). One or more pods, in any Runpod
datacenter, placed by CPU stock and price (`GET /api/build-pods/plan`); each
runs `scripts/dev/build-pod-server.py` and the base image pinned in
`scripts/dev/build-pod.sh` **at `main`** (fetched from GitHub at create time),
so a branch cannot put its server on a shared pod. The policy (settings key
`build_pods`, `GET/PUT /api/build-pods/policy`, the dashboard's **Build pods**
card) is off by default.

- **`up`** (`POST /api/build-pods/up`; `fv-control.sh build-pod up`;
  `build-pod.sh up`): reuse the least busy running pod, else start a stopped
  current one, else create one (deleting stopped *outdated* ones first; a
  running outdated pod is never touched). A D1 lease serialises concurrent
  calls. Refused below floor + `balance_margin`, above `daily_usd_max` of
  build-pod spend today, at `max_pods`. Admin callers get the pod token
  (sealed in D1, audited on every read).
- **stop / delete** refuse while the pod runs jobs or its GitHub runner is
  busy, unless `force`; both remove the runner from GitHub first.
- **Cron:** states from Runpod; per-pod backstop (its own idle stop / cap +
  `backstop_margin_min`; alert `build_pod`); stop on the balance floor;
  registers each ready shared pod as a runner (labels `fv-build`,
  `fv-build-<region>`; a 1-h registration token to the pod's `POST
  /v1/runner`, never the PAT) and removes the runners of stopped pods and
  offline `fv-build-<pod>` runners; wakes a pod for queued jobs that need
  `fv-build` (`wake_on_queue`) or for runs of `wake_workflows`.
- **Costs:** owner `build-pod:<name>` in `pods`, `cost_daily` and every spend
  view; alert `build_pod_spend` above `daily_usd_max`; runner or wake errors
  open `build_pod_runner`.
- **CI** (`POST /api/ci/build-runner`, a token with scope `ci`): `pod` when
  an idle `fv-build` runner is online; `wait` (+ `retry_after_s`) while a pod
  it woke comes up; `github` with the reason otherwise.
- The legacy pod named `fv-build` (owner `external:build-pod`, created by the
  old script) keeps the `build_pod_*` policies of §8 until it is gone.

| route | |
|---|---|
| `GET /api/build-pods` | every managed pod: state, placement, $/hr, spend today, `/healthz` timers, runner, outdated; the policy |
| `GET/PUT /api/build-pods/policy`, `GET /api/build-pods/plan?region=` | policy; placement candidates and the server/image at `main` |
| `POST /api/build-pods/up {region?}`, `POST /api/build-pods {region?, purpose: test, server_ref?}` | a pod (+ its token); a separate test pod |
| `GET /api/build-pods/<id>`, `GET …/token` (admin), `POST …/start`, `POST …/stop {force?}`, `DELETE …?force=1`, `POST …/runner` | one pod |
| `POST /api/ci/build-runner {label?, region?, wake?}` | the CI builder choice |

## 8b. Serverless endpoints

fv-control also manages Runpod serverless endpoints of fv-serve (queue or
load balancer): `src/serverless/`, `/api/serverless/*`, the **Serverless** page,
`fv-control.sh endpoint …`. Spec, Runpod API quirks, ownership, floor, backstop,
cost from Runpod billing (owner `serverless:<name>`), logs and the live test:
[serverless.md](serverless.md).

A GPU endpoint's `weights_source` is `volume` (the EU volume), `r2` (the R2
weights store, any data centre) or `hub` (the Hub at the pinned revisions onto
the container disk, any data centre, FlashBoot on). `hub` needs the owner's two
approvals, as for pods: the spec's `weights_download_approved: true` and this
fv-control's `FV_HUB_DOWNLOADS_APPROVED=1`. The boot checks every file against
the Hub listing and against `scripts/gpu/weights-sha256.tsv` before fv-serve
starts ([serverless.md §1c](serverless.md#1c-weights-from-the-hub-with-flashboot-weights_source-hub)).

## 8c. Jobs (clusters and standalone pods)

fv-serve jobs of a cluster or standalone pod: listed, cancelled one by one
or all queued ones at once (`src/jobs.ts`, `public/jobs.js`).

**Where they are.** Every worker writes its jobs to a D1 `jobs` table
(`crates/fastvideo-serve-kit/src/d1/schema.rs`): `id` is fv-serve's internal
uuid, `external_id` the id the client got, `protocol` the API that owns it,
`worker` the pod that holds it. Edge clusters write to the edge's D1
(`EDGE_DB`), direct clusters and standalone pods to fv-jobs (`JOBS_DB`). The
edge itself lists no jobs (its families view has counts only, and its admin
token is not an API key, so the public list routes do not serve it), so
fv-control reads D1. A cluster's jobs are its pods' (`cluster_pods`, history
included) plus, for an edge cluster, the jobs still queued at the edge (no
worker yet) from its first `up` until its last pod went (one running edge
cluster per edge). The full job record (signed URLs, the request) never
leaves fv-control; a database no worker wrote to yet has no table and lists
nothing.

**How a cancel is routed.** Straight to the pod that holds the job,
`DELETE https://<pod>-8000.proxy.runpod.net/fv/v1/internal/jobs/<internal id>`
with the internal token (the edge's for edge fronts, the cluster's for
direct workers). It is keyed by the internal id, so it serves every API
(native, fal, OpenAI videos, FastWan, MiniMax, LTX), and runs serve-kit's
`cancel_job`: a queued job is cancelled at once, a running one gets
`cancel_requested` and stops at its next denoise step; a finished one is
left alone. On an edge front it goes through the engine seam
(`FrontGate::cancel`): a job held there stops locally, any other through the
family object's cancel, so a job queued at the edge (no worker) goes to any
live front, and so does one whose holder does not know it. Fallback: the
owning API's public route (`DELETE /fv/v1/jobs/{id}`, `DELETE /v1/videos/{id}`,
`DELETE /video/{id}`, `DELETE /v2/video_generation/{id}`,
`PUT /<fal app>/requests/{id}/cancel`; `src/jobapi.ts`) through the edge or on
the pod. It needs the owner's API key where auth is on (the edge does not take
its admin token as a key), so it only helps on `auth: none` workers. A pod
that is gone took its jobs with it; fv-control says so instead of calling
anything. Jobs on pods fv-control did not create are refused (403).

| route | |
|---|---|
| `GET /api/clusters/<id>/jobs?status=&pool=&pod=&limit=` | jobs newest first (status, API, model, pool, worker, submitted / started, progress, cancel requested, the API's own cancel route) and the count per status; `<id>` is a cluster or standalone pod (name or id) |
| `GET /api/jobs/<job>[?cluster=]` | one job by any of its ids, with its cluster |
| `POST /api/jobs/<job>/cancel {cluster?}` | cancel one (`cluster` only when the id matches jobs of two); 502 with every attempt when nothing reached it |
| `POST /api/clusters/<id>/jobs/cancel-queued {pool?, max?}` | cancel every queued job (100 by default, 200 at most), one cancel each |

Admin only, CSRF on sessions, schemas `jobs-query`, `job-cancel`,
`jobs-cancel-queued`; audited as `job.cancel` and `jobs.cancel-queued`.

The **Jobs** card on each cluster page and standalone pod page (and the
**Jobs** page, `#/jobs`) lists queued and running jobs (or all recent),
refreshes every 10 s, and has Cancel per job, **Cancel all queued (N)…** (a
dialog with the count and an optional pool) and **Cancel by id…** (any id an
API gave out).

```bash
fv-control.sh jobs tiny [--status queued,running] [--pool fake] [--limit 50]   # also a standalone pod name or a pod id
fv-control.sh job-cancel fvjob_9f2c41d0a7b34e1d [--cluster tiny]
fv-control.sh jobs-cancel-queued tiny [--pool fake] [--yes]
```

Serverless endpoints have their own cancel and purge:
[serverless.md §5a](serverless.md#5a-cancel-and-purge).

## 9. Observability

This follows the owner's "lean" guidance.

- **Metrics:** fv-serve's Prometheus `/metrics` remains the only metrics
  source. There is no OpenTelemetry SDK, collector, node_exporter,
  dcgm-exporter or sidecar. GPU, CPU and memory come from the Runpod
  runtime metrics API.
- **Collection is a pull.** The cron reads Runpod's GraphQL and the
  edge's families view. (The gateway's `/metrics` pool series went with the
  gateway.)
- **Storage:**
  - High-frequency series go to **Workers Analytics Engine**, dataset
    `fv_control_metrics`:
    - pod rows: blobs `pod, pod_id, owner, cluster, name, gpu, status`;
      doubles `$/hr, gpu%, gpu mem%, cpu%, mem%, uptime, jobs running,
      jobs queued, idle`;
    - account rows.
  - AE is cheap, keeps 3 months automatically, and is read through its SQL
    API (`metrics.ts`, `avgIf` per bucket).
  - D1 holds rollups (`cost_daily`), the latest pod view (`pods`), balance
    samples (30 days), alerts and the audit log.
  - Without the AE binding (local dev, tests), samples go to D1
    `pod_samples` (24 h) and the charts read that instead.
- **Logs:** structured JSON from fv-serve, shipped to R2 (section 6). This
  is the only new fv-serve code, and it is off by default.
- **Traces:** fv-serve's own request tracing (docs/serve/tracing.md) is
  the source; fv-control runs no collector. The `otel` cargo feature of
  fastvideo-serve (built 2026-10-24, off by default and not in the default
  image) exports those traces over OTLP/HTTP when `[otel] enabled`
  (`FV_OTEL=1`), for an operator who runs a collector; it adds nothing to
  fv-control.
- **Grafana (not built):** if Grafana is wanted later, fv-control's cron
  can push the same whitelisted samples to a Grafana Cloud Prometheus
  `remote_write` endpoint. That needs snappy-compressed protobuf, a
  `GRAFANA_REMOTE_WRITE_URL` and a `GRAFANA_API_KEY` secret. Or Grafana
  can query AE's SQL API directly with the ClickHouse-compatible data
  source. The export belongs in the controller, not in the pods.

## 10. API

All responses are JSON. Auth is a session cookie plus `x-csrf-token`, or
`Authorization: Bearer fvc_…`.

| route | |
|---|---|
| `GET /api/overview` | the dashboard numbers, clusters, open alerts, idle pods |
| `GET /api/pods`, `/api/pods/<id>`, `/api/pods/<id>/runpod-logs` | account pods with owner, health, utilisation, jobs, cost |
| `GET /api/pods/<id>/status`, `/api/pods/<id>/boot`, `/api/pods/<id>/logs?after_id=&source=` | a controller pod's status (boot diagnosis, phase, timeline, cost), its boot timeline, its logs as JSON (oldest first, `next_after_id` to follow) |
| `GET/POST /api/standalone`, `GET/DELETE /api/standalone/<id>`, `POST …/{start,stop,extend}` | standalone pods ([standalone-pods.md](standalone-pods.md)) |
| `GET /api/metrics/series?hours=&pod=`, `/api/balance?hours=`, `/api/costs?days=` | time series and cost breakdowns |
| `GET/POST /api/clusters`, `GET /api/templates`, `GET/DELETE /api/clusters/<id>`, `PUT …/spec` | definitions |
| `GET /api/deploy/catalog`, `POST /api/deploy/plan`, `POST /api/deploy/apply` | one-click deploy (§4b) |
| `POST /api/clusters/<id>/{price,start,stop,extend,scale,roll,restart,cancel}` | operations (202 + operation id) |
| `GET /api/clusters/<id>/ops`, `/api/ops/<id>` | operation logs |
| `GET /api/clusters/<id>/env` | effective env per pod (masked), `needs_restart` |
| `GET /api/clusters/<id>/front` (alias `…/gateway`), `POST …/admin-token`, `POST …/mint-key`, `GET …/keys`, `DELETE …/keys/<key_id>` | the cluster's front: the edge's status and families view, or each direct worker's URL and health; reveal the admin token (the edge's, or a direct cluster's with the worker URLs; audited); mint a user API key; list keys; revoke one (at the edge, or on every direct worker; audited) |
| `GET /api/clusters/<id>/jobs`, `POST …/jobs/cancel-queued`, `GET /api/jobs/<job>`, `POST /api/jobs/<job>/cancel` | fv-serve jobs and cancel (§8c) |
| `GET /api/buildpod` | the shared build pod: its `/healthz` timers (up, idle, idle / cap stop), last self-stop attempt, running jobs, and the backstop's distance (read only) |
| `GET /api/env/account`, `GET /api/env/<scope>/<id>`, `PUT/DELETE /api/env/<scope>/<id>/<KEY>` (`PUT /api/env/account/<KEY>`; scope `pool`: id `<cluster>:<pool>`) | env layers |
| `GET /api/alerts`, `POST /api/alerts/<id>/resolve`, `GET/PUT /api/policies` | alerts and policies |
| `GET /api/logs?pod=&q=&level=&since=&source=&after_id=`, `/api/logs/download?pod=&day=`, `/api/logs/tail?pod=` (WebSocket) | logs |
| `GET /api/releases`, `/api/images/tags?filter=`, `/api/github/ci`, `POST /api/github/release` | channels, drift, registry, GHCR tags, CI on main, promote/rollback dispatch |
| `GET/POST /api/tokens`, `DELETE /api/tokens/<id>`, `GET /api/audit` | tokens and audit |
| `GET /api/schemas`, `/api/schemas/<name>`, `/api/schemas/dynamic?cluster=` (`&live=0`, `?provider=<p>`, `?images=1`) | JSON Schemas and live values (section 13; the launch forms load per provider) |
| `GET /api/providers/<runpod\|gmi\|brev>/instance-types` (`?refresh=1`) | every instance type the provider lists, normalized, with whether fv-control can launch it (the launch screen's table; "Instance types" below) |
| `GET/PUT /api/docs/<kind>/<id>`, `POST …/validate`, `POST …/plan`, `GET …/history`, `POST …/restore` | editable documents with versions (section 13) |
| `POST /api/collect` | run the collector now |
| `POST /ingest/v1/logs` | log ingest (cluster ingest token) |

The CLI `scripts/serve/fv-control.sh` wraps these; run it without
arguments for help.

### Instance types

`GET /api/providers/<p>/instance-types` (`src/instance-types.ts`; owner
2026-10-13) answers every type the provider lists, not only the allowed
ones, one normalized row each:

- **Runpod**: one row per (GPU type, data centre) that Runpod's
  `dataCenters { gpuAvailability }` lists, plus one row (no region) per GPU
  type no data centre lists. If the data-centre query fails, one row per GPU
  type with its global stock, and `error` says so.
- **Brev**: every row of `api/instances/alltypesavailable/{org}` (about 590
  on 2026-10-13, CPU-only ones included).
- **GMI**: every container product of `GET /v1/containers/products` (all
  IDCs), one row per product and IDC.

The answer is `{provider, enabled, reason, at, cached, refresh_limited,
live_ok, error, rows, counts: {total, supported, available}}`. The rows are
sorted launchable first, then available, then cheapest. The upstream list is
cached per isolate: Runpod 5 min, GMI 60 s, Brev 1 h (the same cache the
planner uses). `?refresh=1` reads the upstream again. A provider may be
refreshed at most once per 30 s per isolate. A faster refresh gets the
cached list, with `refresh_limited` set to the seconds left. If a refresh
fails, the cached list is served and `error` says so. A provider that is off
(its secrets unset) lists its configured types, none launchable. An
unreachable list gives `live_ok: false`, `error`, and the configured types,
none launchable.

| column | field(s) | meaning |
|---|---|---|
| name | `name` (`id` is unique per table: Runpod `<gpu>@<dc>`, GMI `<product>@<idc>`) | the provider's own id: Runpod GPU type id, Brev instance type, GMI product |
| spec | `spec` | short summary: `<n>× <model> <VRAM> GB · <vCPU> vCPU · <RAM> GB RAM` (Runpod: `≥`, the least a one-GPU pod gets) |
| available | `available`, `stock` | the provider says it can be had now: Runpod per data centre (`available` and a High / Medium / Low stock), Brev `is_available`, GMI `valid`; null is not reported |
| cost | `usd_per_hr`, `usd_per_gpu_hr` | on-demand $/hr of the instance and per GPU. Runpod: one GPU, Secure Cloud (fv-control creates Secure Cloud pods; a type with no Secure price is not launchable). Brev: `base_price` (or the owner's `BREV_PRICES`). GMI: `price ÷ GMI_PRICE_DIVISOR` |
| model | `gpu_model` | the GPU model as the provider names it (Runpod's display name: "H100 SXM"; Brev "L40S"; GMI `gpuModel`) |
| model family | `model_family` | the GPU's architecture (`src/gpu-family.ts`): Blackwell, Hopper, Ada Lovelace, Ampere, Turing, Volta, Pascal, Kepler (NVIDIA); CDNA 4 / CDNA 3 / CDNA 2 / RDNA (AMD); null when no rule knows the name |
| RAM | `ram_gb` | system memory, GB |
| vCPU | `vcpu` | |
| gpu | `gpu`, `gpu_count` | `<count> × <model>` (`-` without a GPU) |
| gpu family | `gpu_family`, `gpu_vendor` | the GPU's market segment (`src/gpu-family.ts`): `datacenter` (server parts: H100, A100, L40S, L4, T4, B200, RTX PRO … Server Edition, MI300X), `workstation` (RTX A6000, RTX 6000 Ada, RTX PRO … Blackwell Workstation / Max-Q), `consumer` (GeForce RTX 3090 / 4090 / 5090) |
| VRAM | `vram_gb`, `vram_total_gb` | per GPU and in all. GMI's product spec does not give it, so it comes from a small model table (`KNOWN_VRAM_GB`) |
| storage type | `storage_type`, `storage_kind` | as the provider reports it. Runpod: container disk, plus the network volume where fv's weights volume is (EUR-IS-1). Brev: its classes (gp3, gp2, io1 …, ssd, nvme, network-ssd; up to 3 shown, then `+n`). GMI: its spec's disks. `fixed`: the size comes with the type; `elastic`: chosen at create |
| storage size | `storage_gb`, `storage_min_gb`, `storage_max_gb` | the fixed size, or the default and the range (Runpod container disk: default 40, 5–500 GB) |
| region | `region`, `cloud` | data centre / location / IDC, and the cloud behind it (Brev `provider/cloud`: aws, gcp, nebius, shadeform/massedcompute …; Runpod Secure Cloud and the DC's place; GMI) |
| stoppable (Brev) | `stoppable` | Brev's `stoppable` (null for the others) |
| deploy (Brev) | `deploy_s` | `estimated_deploy_time`, seconds |
| launchable | `supported`, `reason`, `launch` | fv-control can launch it from the launch form. If not, `reason` gives every reason: the provider is off; no GPU (CPU-only); an AMD GPU (the images need CUDA); arm64 only; not in `BREV_INSTANCE_TYPES` / `GMI_PRODUCTS`; for Runpod a type not in `RUNPOD_GPU_TYPES`, no Secure Cloud price, an unlisted data centre, or (with the weights volume) no fv weights volume in the data centre. On Runpod these three fields are the volume's answer (unchanged for older clients); `launch` is the form fields a click sets (`{gpu_types, region}` or `{provider_gpu[, provider_region]}`) |
| launchable per weights (Runpod) | `volume_dc`, `reasons` | `volume_dc`: the data centre has an fv weights volume (EU-RO-1; null: no data centre). `reasons`: `{volume, r2, hub, none}`, each the reason the row cannot be launched with that weights source, or null when it can. With `r2`, `hub` or `none` (no volume) every NVIDIA Secure Cloud row of a listed data centre in fv-control's lists is launchable; AMD, an unknown type, no Secure Cloud price and an unlisted data centre stay refused. The launch form recomputes the table from this map when its Weights change, without a refetch |

The launch form (`ui/forms/itable.ts`) shows the picked provider's table.
Its columns sort (click a header to cycle ascending, descending, off; the
header carries `aria-sort`). It has free-text search, filters (available,
launchable, model family, GPU family, region, min VRAM, max $/hr, stoppable
on Brev), and pages of 10 / 25 / 50 / 100 rows. Clicking a launchable row,
or pressing Enter / Space on it, selects it.

On Runpod the table follows the form's **Weights** (`weights_source`:
volume, r2, hub or none; owner 2026-10-13, "I should be able to launch Runpod in
any region if I am using R2"). With the volume only EU-RO-1 rows are
launchable and a click sets `gpu_types` and `region`; with r2, hub or none every
NVIDIA Secure Cloud row is, and a click sets `gpu_types` and `data_centers`.
The table is also the GPU pick itself (the separate "GPU types" list is
gone from the form; `gpu_types` stays in the JSON, the CLI and the API). It
is an ordered multi-pick: a click picks the primary (it replaces the pick);
the row's **+ fallback** button, or Shift+click / Shift+Enter, appends its
GPU type, and with r2 / hub / none its data centre. A **Selected GPUs** strip
above the table lists the picked types in order (1, 2, 3 …) with move up,
move down and remove buttons; a picked row shows its type's number. The
backend tries every data centre in order, each with every GPU type in
order (`cluster/payloads.ts workerPlacements`), so `gpu_types` and
`data_centers` are two ordered lists, not pairs: picking a type already in
the list in another data centre adds the data centre, not the type again,
and every row whose type and data centre are both picked shows as picked
(each of them will be tried). The selection stays across
sort, filter, page and refresh, and is shown above the table with a Clear
button. A non-launchable row shows its reason on hover and cannot be
selected. The table loads when its provider is picked (each pick) and when
its **Refresh** button is clicked (`?refresh=1`). It shows when the list
was read and whether it came from the cache; switching provider cancels a
load in flight. Only the standalone launch form has the table: the cluster
pool editor and the serverless create form keep their GPU-type controls
(they share none of this component). Screenshots:
`docs/control/img/instance-table-{runpod,brev,gmi}.png` (simulated
upstreams; `FV_UI_SCREENSHOTS=1 node test/ui/instance-tables.mjs` writes
them, a plain run does not).

## 11. Tests

```bash
cd control
npm test                      # vitest (unit)
npm run test:integration      # wrangler dev + mocked upstreams
npm run test:ui               # headless Chromium (npx playwright-core install chromium-headless-shell)
```

**Unit tests** (`test/unit`, a node:sqlite D1 shim):

- sealing at rest;
- the passphrase KDF and pepper;
- the boot commands and generated configs;
- legacy spec migration (a stored `gateway` block);
- env and payload shapes;
- spec validation;
- env resolution and masking;
- AE SQL injection safety;
- attribution, alert lifecycle and rate limits;
- secret scrubbing;
- release dispatch validation;
- drift;
- `standalone.test.ts`: the image preflight (revision label, compare,
  refusing the stable = 2cd1ba0 edge case), Runpod log capture (cursor,
  scrubbing, sources, paging), the boot diagnosis (crash loop with the real
  2cd1ba0 line, image error, pulling, stuck, slow pull), the early verdict of
  `up`, the boot timeline from the measured lines, standalone specs and
  routes (auth, CSRF, delete with a pod), no secret in a diagnosis.
- `cancel.test.ts`: each API's cancel route and the default `cancel_path`,
  finding the fv-serve job in a queue job's output, serverless cancel
  (queued, running with `cancel_path`, fire-and-forget with one or no
  worker, a pasted id) and purge (confirmation, a grown queue) against a
  mocked Runpod queue API, the Jobs view and cancel routing (holder, any
  front for an edge-queued job, the API fallback, a gone pod, a foreign pod,
  direct clusters' token, cancel all queued) against mocked jobs D1s.

**Integration** (`test/integration/run.mjs`, 29 steps) runs the Worker
under `wrangler dev` (workerd with local D1, R2 and DO) against
`test/harness.mjs`. The harness mocks Runpod REST, GraphQL and hapi, GHCR,
GitHub and the Cloudflare API, and simulates worker pods and the edge
Worker (families view, keys, admin token). The steps cover:

- auth, CSRF and Origin, forged cookies, token scopes, and the login rate
  limit;
- the floor refusing a start;
- a full start of an edge cluster with every payload and env checked;
- the collector, attribution, costs and the idle alert;
- env layers (account, cluster, pool, pod) and rolling restarts;
- ingest, search, level filter, live tail, download, auth and scrubbing;
- scale up and down, with a drain;
- a roll, checking digests;
- extend, the edge's admin token, and keys minted, listed and revoked at
  the edge;
- a direct cluster: the controller's admin token on every worker
  (also after a scale-up), the workers view, and minting, listing and
  revoking a key on the workers;
- GitHub dispatch and CI;
- the deadline backstop and the balance-floor stop;
- a second edge cluster: register, scale, roll, one edge cluster at a time;
- a standalone pod: launch, up through the real Durable Object, the
  watchdog boot, owner `pod:<name>`, status, boot timeline, logs, stop,
  start, delete;
- jobs: the Jobs view from the edge's D1 (a local stand-in), cancel by id
  at the worker that holds it, cancel all queued, admin only; serverless
  cancel (a pasted id, a fire-and-forget submit's fv-serve job) and purge
  against the harness's Runpod queue API; the CLI's `jobs`, `job-cancel`,
  `jobs-cancel-queued`, `endpoint cancel` and `endpoint purge`;
- logs from boot: the Runpod tail captured once, scrubbed;
- the audit log, and that no secret appears in any response.

**UI:** login, the dashboard with its charts and tooltip, every page, a
secret env var set through the UI and never rendered, dark mode, and no
horizontal scroll at 390 px. `test/ui/cancel.mjs` (run by `explorer.mjs`):
the Jobs card (cancel one, all queued, by id with an invalid id refused
inline), the Jobs page at phone width, and the serverless Queue card (cancel,
purge with a wrong then the right name), every dialog passing the coverage
audit. `test/ui/lazy-providers.mjs`: the launch screen asks no provider on
open, and each pick asks only that provider's details and table.
`test/ui/instance-tables.mjs`: the instance-type tables. It checks that a
table loads only on a pick, then sort, search, every filter and the pages.
It checks that a launchable row's click or Enter selects it, that the
selection stays across sort, filter and page, and that a non-launchable row
is refused. It checks that the launch posts the selected type, that Refresh
asks `?refresh=1` and that a second refresh is rate-limited. Last, it checks
that a provider switch swaps the tables and cancels a stale load.
Screenshots go to `control/test-results/` (`SHOTS=<dir>`).

**fv-serve:** the `log_ship` unit tests (config from env, JSON lines with
span fields, dropping when full), run on the build pod.

## 12. Live test (2026-09-29, staging, real Runpod account)

> Historical: this ran with the gateway pod, which has since been retired.
> The edge lifecycle's live test is in
> [edge-control-plane.md](../serve/edge-control-plane.md) §9, "Stage 3
> results".

**Read-only first.** The staging cron snapshots the account every minute:

- 15 to 19 pods, all attributed. Examples: `fv-build` → `external:build-pod`,
  `fv-a2vg-…` → `external:fv-a2vg`, `loom-wan-test-pod` → `external:loom`.
  The daydreamlive and vidu pods, which are stopped, show as `external`.
- Balance, burn, per-minute costs, and GPU/CPU series from Analytics
  Engine.
- The Runpod log tail of the build pod.
- Channel heads and the registry from fv-jobs (`stable` = `2cd1ba0`).
- CI on main and GHCR tags.

**One lifecycle** with the `tiny-cpu` template (cluster `live-tiny`,
`cap_s` 2400):

1. The price check projected $0.12/hr and a balance of $30.33 at the
   deadline.
2. `start` created a cpu3c gateway on `gateway-stable` (sha256:00d85291…)
   and one cpu3c fake-engine worker on the same image, then PATCHed the
   gateway with `FV_POOL_FAKE_URLS`.
3. Setting a cluster env var marked both pods "needs restart". The rolling
   `restart` did the worker first (back in 36 s), then the gateway (20 s).
4. The controller minted a user key through the gateway, and a
   `fake-wan` job went through the gateway to the worker and `succeeded`
   (401 without the key).
5. `extend 10` moved the gateway's `FV_CLUSTER_DEADLINE`.
6. `gateway/stop` and `gateway/start` worked; the pools view came back.
7. `stop` deleted both pods, and Runpod answered 404 for each. The
   cluster's `cost_daily` shows $0.04 over 44 pod-minutes.

The test found two version-skew problems between main's configs and the
promoted `stable` image. Both are fixed:

- **The gateway TOML.** `gateway-pods.toml` on main has
  `inline_inputs_max_bytes`, `input_passthrough` and
  `stage_inputs_for_retry`. The `2cd1ba0` gateway rejects them as unknown
  fields and crash-loops. The `minimal` base now leaves them out, so their
  defaults apply. `runpod-cluster.sh up stable` has the same problem, since
  it ships main's file to an older image.
- **The sealed admin token.** The `2cd1ba0` image has no
  `/fv/v1/admin/token/sealed` route. When the gateway is healthy and that
  route answers 404, the controller switches the cluster to a token it
  makes itself. That token is passed as `FV_ADMIN_TOKEN`, sealed in D1 and
  masked in every view. The gateway then shows "needs restart", and one
  rolling restart applies it.

Log shipping could not be exercised live: `2cd1ba0` predates
`log_ship.rs`. The pods ignored the `FV_LOG_SHIP_*` variables, and the
Runpod log tab showed their output. Shipping is covered by the fv-serve
unit tests and the integration test's ingest path. It turns on for a
cluster started from an image built after this change.

## 13. Editors (specs and JSON)

Every JSON document the controller edits has a schema, a smart editor, a
generated form, and the same safety path: validate, review the diff (and
the plan for a cluster spec), save against the loaded version, then
history and restore.

### Schemas

`control/src/schemas.ts` defines the schemas in zod. They are the one
source for:

- **server-side validation** on every write path: the document API, the
  older `PUT /api/clusters/<id>/spec`, `PUT /api/policies`, `POST /api/tokens`
  and `POST /api/github/release`;
- **JSON Schema** (draft 2020-12, `z.toJSONSchema`) served at
  `GET /api/schemas` and `GET /api/schemas/<name>`;
- **compile-time checks** against the TypeScript types. The `_check*`
  assignments at the bottom of the file break `tsc` if `ClusterSpec`,
  `PoolSpec` or `Policies` drift from their schemas.

| schema | document |
|---|---|
| `cluster-spec` (with `pool`) | a cluster definition: pools, GPU types, regions and volumes, image channel / sha / ref, counts, backstop (`cap_s`), floors, auto-stop, log shipping |
| `env` | env vars at one level: `KEY → {value, secret, set?}` |
| `policies` (with `attribution`) | alert thresholds, auto-actions, attribution rules |
| `token-create` | API token name, scope (`read` / `admin` / `ci`: only `/api/ci/*`) and expiry |
| `release-dispatch` | `release.yml` promote / rollback inputs |

Every field carries a `description`, which the editor shows on hover and
the form shows as help. Two custom keywords drive the editor:

- `x-dynamic: <source>` marks a field that takes live values (GPU types,
  channels, shas, variants, fake models, env keys).
- `x-secret` marks the write-only `set` of an env var.

The browser validates as you type with a small validator
(`control/ui/schema.ts`). The server then validates with zod, debounced,
which adds the checks JSON Schema cannot express: "exactly one of
channel, sha, ref"; "config or config_toml"; "models or fake_models"; a
duplicate or reserved pool id; the fixed cluster name; secret rules; and
the controller's reserved env keys. A unit test runs both validators on
the same valid and invalid documents and checks that they agree.

**Live values** come from `GET /api/schemas/dynamic?cluster=`
(`control/src/dynamic.ts`):

- Runpod GPU types with secure and community $/hr, memory and stock,
  cached 5 min;
- regions with their DCs and network volumes;
- CPU flavors with $/vCPU;
- release channels with their head sha and per-variant digests (from
  fv-jobs), plus recent shas;
- image variants and fake models;
- the cluster's pools;
- env keys in use, and the reserved keys.

The launch forms (standalone, serverless create, the cluster editor) do
not ask for all of that on open (owner, 2026-10-12: the launch screen was
slow). They load the lists without the live ones, then each provider's
details only once that provider is picked:

- `?live=0`: no upstream call. You get the presets, regions, channels
  (from fv-jobs), the provider list (on or off from the config) and the
  configured GMI / Brev types without prices. There are no Runpod GPU
  types and no GHCR commits.
- `?provider=runpod|gmi|brev`: that provider's details and nothing
  else. Runpod gives its GPU types with $/hr and stock. GMI gives its
  products with price and availability in the default IDC. Brev gives
  its instance types (stoppable ones first, each with the live price and,
  for a type Brev cannot stop, a warning that a stop deletes it: owner rule 2026-10-13), its parked
  or held VMs and storage $/day. GMI and Brev also give the month's spend
  against the budget. The upstream lists are cached in the Worker
  (Runpod 5 min, Brev 1 h, GMI 60 s), with one call in flight per list.
  The forms keep each provider's answer for the page session and cancel
  a load when the pick changes first.
- `?images=1`: the commits with images (releases and GHCR sha tags),
  asked when a form's image source is a git commit.

`GET /api/providers?provider=<id>` returns one provider's view.
`POST /api/standalone/validate?live=0` checks a launch request (its
rules and the name) without calling any provider. The form uses it until
a provider is picked, and it debounces and cancels stale checks. With no
parameters, both endpoints return the full view, as before (the CLI and
the JSON editors).

### Documents API

| route | |
|---|---|
| `GET /api/docs/<kind>/<id>` | `{doc, version, schema}` |
| `POST /api/docs/<kind>/<id>/validate {doc}` | `{ok, issues: [{path, message}]}` |
| `POST /api/docs/cluster-spec/<id>/plan {doc}` | what the change means for the running cluster, and the projection |
| `PUT /api/docs/<kind>/<id> {doc, version}` | save; **409** `{current_version}` when someone saved in between |
| `GET /api/docs/<kind>/<id>/history` | the saves, from the audit log (`doc.save` / `doc.restore`, before and after) |
| `POST /api/docs/<kind>/<id>/restore {audit_id, which, version}` | save a snapshot again, as a new version |

The kinds and ids are:

- `cluster-spec/<cluster id or name>`
- `policies/default`
- `attribution/default` (a slice of the policies)
- `env/account`, `env/cluster:<id>`, `env/pool:<cluster id or name>:<pool id>` and `env/pod:<pod id>`

Versions live in D1 `doc_versions` (migration `0002`). The check is one
conditional `UPDATE … WHERE version = ?`. Every other write path bumps
the same version: per-key env routes, the older spec and policies routes,
and a `scale` operation (which changes a pool's count). So an editor
opened before any of these is refused on save instead of overwriting.

**The plan** of a cluster spec compares the proposed spec with the
cluster's state:

- workers to create or drain per pool (count changes and new or removed
  pools);
- a roll when the image source or a pool's variant or image changes;
- each running pod whose env would differ (the same env hash as the
  "needs restart" view).

It also shows $/hr now and after, and the price projection against the
floor; for a running cluster, that projection takes the account's burn
without the cluster's own pods. Saving changes only the definition.
Scale, Roll and the env restart apply it, and the plan names the one
needed.

**Secrets:**

- An env document returns a secret as `{value: null, secret: true}`,
  never its value.
- A new value goes only in the write-only `set`. In the form this is a
  password field; the JSON tab shows a placeholder and refuses a typed
  value.
- History snapshots store secrets masked. Restoring a snapshot keeps
  secrets that still exist. It cannot bring back the value of one that
  was deleted: that key is reported as `skipped`, and the owner sets it
  again.

### The editor (`control/ui/`, built to `public/editor.js`)

The editor is CodeMirror 6: `@codemirror/{state,view,commands,language,lang-json,lint,autocomplete,search}`,
with no basic-setup bundle. It adds:

- **Inline diagnostics:** local schema errors, plus the server's issues
  placed at their JSON path; JSON syntax errors at their position.
- **Hover docs:** type, description, range or pattern, and for a live
  value its price and stock or its sha. An unknown GPU type or channel is
  flagged.
- **Completion:**
  - missing keys, required ones first, inserted as `"key": `;
  - enum values, `true` / `false` / `null`;
  - live values with details (e.g. `"NVIDIA H200"  $3.59/hr · Medium stock`);
  - env keys in use.
- Folding, search (Ctrl-F), bracket matching, history, format
  (pretty-print).
- Light and dark from the page's CSS tokens. Line wrapping and a capped
  height keep it usable on a phone.

**The form** (`control/ui/form.ts`) is generated from the same schema and
kept in sync with the JSON tab. A change on either side updates the other;
the form refuses to open while the JSON does not parse. It renders:

- objects as a grid of fields with help text;
- enums as selects, booleans as toggles, numbers with their bounds;
- live strings with a datalist;
- live and enum arrays (GPU types, regions, CPU flavors) as ordered chip
  pickers, where the order is the placement order;
- arrays of objects (pools, attribution rules) as a table with the main
  columns (id, variant, count, compute), each item's full form behind
  "more", and add / remove;
- an env set as a key / value / secret table: secret inputs are
  write-only password fields, and new keys complete from the keys in use.

**The panel** (`control/ui/panel.ts`) adds:

- Form / JSON tabs, a version badge and an unsaved-changes marker;
- Format, Validate and Revert;
- Review: a line diff of current → proposed and, for a spec, the plan;
  Save is refused if anything is invalid;
- on a 409, "Compare with the saved version" and "Reload";
- History: each save with its diff, "Restore this version" and "Restore
  the version before it".

**Where it is used:**

- the cluster page: spec editor, outside the page's 10 s refresh;
- the clusters page: the define editor, with schema, completion and live
  values;
- the Env page: account, cluster and pod documents;
- Settings: policies and attribution.

**Read-only JSON trees** (`renderTree`) are collapsible, render lazily,
and have search plus copy-path (`$.pools[0].count`) and copy-value. They
show:

- pod snapshots and their 24 h metric samples (pod page);
- each audit entry's before / after (Settings);
- release heads and history (Releases).

The **Env page** shows the effective env per pod with the source level of
each key as a badge:

- a value that overrides a lower level is highlighted;
- a conflict (two of the owner's levels setting different values) is
  marked;
- "needs restart" and "Apply with a rolling restart" work as before, and
  the view refreshes after a save.

**Bundle:** the dashboard (`app.js`, `app.css`) stays dependency-free and
small. `editor.js` (425 KiB minified, 139 KiB gzip; mostly
`@codemirror/view`) loads on first use, only on pages that edit or view
JSON. Wrangler builds it (`[build] command = "node build-ui.mjs"`) before
`dev` and `deploy`; it is not committed.

**CSP:** CodeMirror injects its styles with a `<style>` element, so
`style-src` is `'self' 'unsafe-inline'`. Scripts stay `'self'` only, and
every API value reaches the DOM through `textContent`.

### Tests

- **Unit** (`test/unit/schemas.test.ts`):
  - the JSON Schemas (required keys, descriptions, `x-dynamic`,
    `x-secret`);
  - zod validation with paths;
  - the browser validator against zod;
  - `schemaAt` / `unwrap`;
  - editor path ↔ position mapping on a real CodeMirror state;
  - the line diff;
  - documents: versions and 409, invalid saves, the fixed name, history
    and restore, the plan, env secrets (write-only, never read back or put
    in history, restore skips lost values, reserved keys), and policies
    and attribution sharing one setting.
- **Integration**, the step "schemas, dynamic values and the document
  API":
  - schemas and live values;
  - validation issues with paths, including a server-only refinement;
  - 400 on save, the plan, save → v+1, a stale save → 409;
  - version required, history, restore;
  - an env secret never in any response;
  - per-key routes bumping the version;
  - token scope checked by the schema.
- **UI smoke** (headless Chromium), in order:
  1. the spec editor's JSON tab: an invalid `cap_s` shows an inline lint
     error and an issue;
  2. hover docs, and key completion (`log_level`);
  3. fix the value, change a pool count in the form;
  4. Review shows the diff and the plan (create a worker, within the
     floor); Save → v1; a stale PUT is refused;
  5. History → restore → v2, checked by reading the document back;
  6. the env form with a write-only secret: masked in the JSON tab,
     saved, never in the page, and the effective view flags the restart;
  7. JSON tree search.
