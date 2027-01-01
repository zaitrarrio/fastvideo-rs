// The closed sets and naming rules every fv-control configuration uses
// (docs/control/config-validation.md): the zod schemas (src/schemas.ts),
// the serverless spec, the dynamic enums (/api/v1/schemas/dynamic) and the
// dashboard's controls all read them from here, so a value the UI offers is
// a value the server accepts. No imports: every module may import this one.

/** The serve images CI builds (deploy/deploy.toml [[images]], docs/serve/images.md): one CUDA image for every GPU
 * pool and endpoint, the CPU image (fake engine) for CPU ones. No image bakes a worker config: every launch sends one
 * (docs/adr/0011-deploy-section.md, owner decision 2026-10-25). */
// BEGIN GENERATED from deploy/deploy.toml by control/gen-configs.mjs; do not edit: SERVE_IMAGES
export const SERVE_IMAGES = { GPU: "cuda", CPU: "cpu" } as const;
// END GENERATED
export type ServeImage = (typeof SERVE_IMAGES)[keyof typeof SERVE_IMAGES];
/** The image a pool, launch or endpoint runs: the compute decides (GPU: the CUDA image; CPU: the CPU image). */
export function imageOf(x: { compute?: string }): ServeImage {
  return x.compute === "CPU" ? SERVE_IMAGES.CPU : SERVE_IMAGES.GPU;
}
/** The image variants before the one-image decision (2026-10-25) and the config each baked (its FV_CONFIG). Stored
 * specs and API inputs may still name one in `variant`: it is read once and dropped (legacyVariant). */
export const LEGACY_VARIANT_CONFIGS: Readonly<Record<string, string>> = {
  "h3-turbo": "runpod.toml",
  "h3-max": "runpod-h3-max.toml",
  ltx: "runpod-ltx.toml",
  wan: "runpod-wan.toml",
  wan5b: "runpod-wan5b.toml",
  sfwan: "runpod-sfwan.toml",
  cpu: "runpod-fake.toml",
  gateway: "runpod-fake.toml",
};
/**
 * Read-compat for a stored spec, launch or endpoint that names an image variant (`variant`, removed 2026-10-25):
 * drops the field; when `compute` is unset takes it from the variant (`cpu` and the CPU image's old name `gateway`:
 * CPU; any other: GPU; on GMI / Brev, GPU machines only, none is set); and when the document names no config and no preset, names the config the variant's image
 * baked (an endpoint that relied on it serves the same; `fillConfig: false` when a preset fills it instead).
 * Returns the object (mutated) for chaining.
 */
export function legacyVariant<T extends Record<string, any>>(x: T, opts: { fillConfig?: boolean } = {}): T {
  if (!x || typeof x !== "object" || !("variant" in x)) return x;
  const o = x as Record<string, any>;
  const v = o.variant;
  // GMI / Brev have GPU machines only: the old cpu variant there was a fake-engine smoke test on a GPU (now the CUDA image).
  const gpuOnly = typeof o.provider === "string" && o.provider !== "runpod";
  if (o.compute === undefined && typeof v === "string" && !gpuOnly) o.compute = v === "cpu" || v === "gateway" ? "CPU" : "GPU";
  const baked = typeof v === "string" ? LEGACY_VARIANT_CONFIGS[v] : undefined;
  if (baked && opts.fillConfig !== false && o.config === undefined && o.config_toml === undefined && o.preset === undefined) o.config = baked;
  delete o.variant;
  return x;
}
/** Fake-engine model ids the `cpu` image serves (crates/fastvideo-serve fake engine). */
export const FAKE_MODELS = ["fake-h3-max", "fake-h3-turbo", "fake-sol-h3", "fake-ltx-pro", "fake-ltx-turbo", "fake-wan", "fake-sfwan"] as const;
/** Runpod CPU flavors (REST v2 CreateCpuConfig.id, `GET /catalog/cpus`). */
export const CPU_FLAVORS = ["cpu3c", "cpu3g", "cpu3m", "cpu5c", "cpu5g", "cpu5m"] as const;
export type CpuFlavor = (typeof CPU_FLAVORS)[number];
/** Runpod serverless CPU flavors (REST v2 CreateEndpointRequest.cpu[].id). */
export const SLS_CPU_FLAVORS = ["cpu3c", "cpu3g", "cpu5c", "cpu5g"] as const;
/** vCPU sizes of a Runpod CPU instance (instance ids cpuXy-<vcpu>-<ram>): powers of two. */
export const CPU_VCPUS = [2, 4, 8, 16, 32] as const;
export type CpuVcpu = (typeof CPU_VCPUS)[number];
/** Build pod sizes (the build pod policy also allows 64-vCPU instances). */
export const BUILD_VCPUS = [2, 4, 8, 16, 32, 64] as const;
export const LOG_LEVELS = ["trace", "debug", "info", "warn", "error"] as const;
export type LogLevel = (typeof LOG_LEVELS)[number];
export const LOG_SOURCES = ["pod", "op", "audit", "runpod", "archive"] as const;
/** The edge family Durable Objects (docs/serve/edge-control-plane.md §5.2; cluster/spec.ts modelFamily). */
export const EDGE_FAMILIES = ["h3", "ltx", "wan", "sfwan", "fake"] as const;
export const TOKEN_SCOPES = ["read", "admin", "ci"] as const;
/** The CUDA versions Runpod's REST v1 accepts in allowedCudaVersions / minCudaVersion (pods and endpoints; the
 * openapi enum, and the live API refused "13.1" and "13.2" with a 400 on 2026-10-14). Newer hosts carry labels
 * this enum cannot name yet (IMAGE_CUDA). */
export const CUDA_VERSIONS = ["13.0", "12.9", "12.8", "12.7", "12.6", "12.5", "12.4", "12.3", "12.2", "12.1", "12.0", "11.8"] as const;
/** The least CUDA version a host's driver must offer: the images ship CUDA 13 runtime libraries, which run on any
 * CUDA 13.0+ driver (>= 580; driver-check.ts checks it at boot). A filter means "at least this", never "exactly". */
export const MIN_CUDA = "13.0";
/** The CUDA labels Runpod hosts report at or above MIN_CUDA, i.e. every host the images run on. GraphQL lowestPrice
 * by allowedCudaVersions, 2026-10-14: Secure RTX PRO 6000 hosts are "13.2" only, H100 "13.0", H200 "13.0" and
 * "13.2". When Runpod shows a new label, add it here and in scripts/gpu/runpod-cuda.sh (a unit test keeps them equal). */
export const IMAGE_CUDA = ["13.0", "13.1", "13.2"] as const;
/** a >= b for "major.minor" CUDA versions. */
export function cudaAtLeast(a: string, b: string = MIN_CUDA): boolean {
  const [am = 0, an = 0] = a.split(".").map(Number);
  const [bm = 0, bn = 0] = b.split(".").map(Number);
  return am > bm || (am === bm && an >= bn);
}
/**
 * The default allowedCudaVersions for a Runpod GPU pod or endpoint: every IMAGE_CUDA label when REST v1 can name
 * them all, else none. A partial list is worse than none: "13.0" alone hides every host labelled 13.1 or 13.2 (all
 * Secure RTX PRO 6000 hosts on 2026-10-14; "no capacity", or workers that never start). Without a filter the boot's
 * driver check (driver-check.ts) refuses a pre-13 host and fv-control places a new pod; serverless endpoints also get
 * minCudaVersion MIN_CUDA, which Runpod applies as a minimum. Once Runpod's REST enum names every IMAGE_CUDA label
 * (add them to CUDA_VERSIONS), this becomes the full list on its own.
 */
export const DEFAULT_ALLOWED_CUDA: readonly string[] = IMAGE_CUDA.every((v) => (CUDA_VERSIONS as readonly string[]).includes(v)) ? [...IMAGE_CUDA] : [];

/** Runpod data centre ids (REST v1 openapi, PodCreateInput.dataCenterIds, 2026-10). */
export const RUNPOD_DATA_CENTERS = [
  "EU-RO-1", "CA-MTL-1", "EU-SE-1", "US-IL-1", "EUR-IS-1", "EU-CZ-1", "US-TX-3", "EUR-IS-2", "US-KS-2", "US-GA-2", "US-WA-1", "US-TX-1", "CA-MTL-3", "EU-NL-1", "US-TX-4",
  "US-CA-2", "US-NC-1", "OC-AU-1", "US-DE-1", "EUR-IS-3", "CA-MTL-2", "AP-JP-1", "EUR-NO-1", "EU-FR-1", "US-KS-3", "US-GA-1", "AP-IN-1", "US-MD-1", "US-MO-1", "US-MO-2",
] as const;
/** A pod's data centre list may end with "any": no dataCenterIds, Runpod places it (only without a weights volume). */
export const DC_ANY = "any";
/** The data centres a pod without a weights volume may be placed in (pool / launch data_centers): every Runpod one, or "any". */
export const RUNPOD_DC_CHOICES = [...RUNPOD_DATA_CENTERS, DC_ANY] as const;
/** A Runpod pod that mounts no weights volume, so it may run in any data centre: a GPU pod with weights_source r2, hub
 * or none (the volume off), a CPU pod with the volume off. */
export function noVolumePod(x: { compute?: string; weights_source?: string; volume?: boolean }): boolean {
  const cpu = x.compute === "CPU";
  return cpu ? x.volume !== true : (x.weights_source === "r2" || x.weights_source === "hub" || x.weights_source === "none") && x.volume !== true;
}
/** Runpod GPU type ids (REST v1 openapi's PodCreateInput.gpuTypeIds enum, 2026-10; REST v2 takes them as `gpu.id` on a pod and names them in `GET /catalog/gpus`). The live catalog (prices, stock) is /api/v1/schemas/dynamic. */
export const RUNPOD_GPU_TYPES = [
  "AMD Instinct MI300X OAM", "NVIDIA A100 80GB PCIe", "NVIDIA A100-SXM4-40GB", "NVIDIA A100-SXM4-80GB", "NVIDIA A40", "NVIDIA B200", "NVIDIA B300 SXM6 AC", "NVIDIA B300 SXM6 AC MIG 1g.34gb",
  "NVIDIA GeForce RTX 3070", "NVIDIA GeForce RTX 3080", "NVIDIA GeForce RTX 3080 Ti", "NVIDIA GeForce RTX 3090", "NVIDIA GeForce RTX 3090 Ti", "NVIDIA GeForce RTX 4070 Ti", "NVIDIA GeForce RTX 4080",
  "NVIDIA GeForce RTX 4080 SUPER", "NVIDIA GeForce RTX 4090", "NVIDIA GeForce RTX 5080", "NVIDIA GeForce RTX 5090", "NVIDIA H100 80GB HBM3", "NVIDIA H100 NVL", "NVIDIA H100 PCIe", "NVIDIA H200",
  "NVIDIA H200 NVL", "NVIDIA L4", "NVIDIA L40", "NVIDIA L40S", "NVIDIA RTX 2000 Ada Generation", "NVIDIA RTX 4000 Ada Generation", "NVIDIA RTX 4000 SFF Ada Generation", "NVIDIA RTX 5000 Ada Generation",
  "NVIDIA RTX 6000 Ada Generation", "NVIDIA RTX A2000", "NVIDIA RTX A4000", "NVIDIA RTX A4500", "NVIDIA RTX A5000", "NVIDIA RTX A6000", "NVIDIA RTX PRO 4000 Blackwell", "NVIDIA RTX PRO 4500 Blackwell",
  "NVIDIA RTX PRO 5000 Blackwell", "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition", "NVIDIA RTX PRO 6000 Blackwell Server Edition", "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
  "Tesla V100-PCIE-16GB", "Tesla V100-SXM2-16GB",
] as const;
/** Where a pod runs (docs/serve/deploy-gmi-brev.md): Runpod (the default and
 * primary), GMI Cloud containers, NVIDIA Brev VMs. CloudRift is observed by the
 * collector but never launched from fv-control (on hold, docs/ops/cloudrift.md). */
export const PROVIDERS = ["runpod", "gmi", "brev"] as const;
export type ProviderId = (typeof PROVIDERS)[number];
/** The providers fv-control launches pods on besides Runpod. */
export const OTHER_PROVIDERS = ["gmi", "brev"] as const;
export type OtherProviderId = (typeof OTHER_PROVIDERS)[number];
/** Where a worker's weights come from: the region's Runpod network volume, the Hub at pinned revisions at boot (owner approval), or none (fake engine). */
export const WEIGHTS_SOURCES = ["volume", "r2", "hub", "none"] as const;
export type WeightsSource = (typeof WEIGHTS_SOURCES)[number];
/** A provider's own GPU product / instance type id (GMI product, Brev instanceType). */
export const PROVIDER_GPU_RE = /^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$/;
/** A GMI IDC id (GET /v1/idcs: ^[a-zA-Z0-9._-]+$, max 50). */
export const PROVIDER_REGION_RE = /^[A-Za-z0-9._-]{1,50}$/;

/** Runpod's name limit (REST v1: PodCreateInput / EndpointCreateInput / TemplateCreateInput name maxLength 191). */
export const RUNPOD_NAME_MAX = 191;

/** Keys the controller owns: user env layers may not set them. */
export const RESERVED_KEYS = new Set([
  "FV_INTERNAL_TOKEN",
  "FV_URL_SIGNING_KEY",
  "FV_BACKSTOP_API_KEY",
  "FV_CLUSTER_DEADLINE",
  "FV_MIN_BALANCE",
  "FV_ADMIN_TOKEN",
  "FV_ADMIN_TOKEN_RECIPIENT",
  "FV_WORKER_TOML_B64",
  "FV_WORKER_CONFIG",
  "FV_WORKER_DIRECT",
  "FV_SERVE_ROLE",
  "FV_PUBLIC_BASE_URL",
  "FV_LOG_SHIP_URL",
  "FV_LOG_SHIP_TOKEN",
  "FV_IMAGE_REF",
  "FV_IMAGE_DIGEST",
  "FV_DISPATCH_FRONT",
  "FV_DISPATCH_DO_URL",
  "FV_DISPATCH_FAMILIES",
  "FV_DISPATCH_MODEL_FAMILIES",
  "FV_DISPATCH_ENDPOINT",
  "FV_DISPATCH_DIRECT_UPLOAD",
  // GMI / Brev pods (providers.ts): their id, the weights plan, the tunnel report.
  "FV_POD_ID",
  "FV_POD_NAME",
  "FV_PROVIDER",
  "FV_WEIGHTS_SOURCE",
  "FV_WEIGHTS_TREES_B64",
  "FV_SCRIPTS_URL",
  "FV_HUB_DISK_GB",
  "FV_ENDPOINT_REPORT_URL",
  "FV_ENDPOINT_REPORT_TOKEN",
  "FV_BACKSTOP_API",
  // upsampler_local (upsampler.ts): set by fv-control from the spec's switch.
  "FV_UPSAMPLER_LOCAL",
  "FV_UPSAMPLER_REV",
]);
export const isReserved = (k: string) => RESERVED_KEYS.has(k);

/** The pool presets' ids (cluster/spec.ts POOL_PRESETS; test/unit/config-validation.test.ts checks they agree). */
// BEGIN GENERATED from deploy/deploy.toml by control/gen-configs.mjs; do not edit: POOL_PRESET_IDS
export const POOL_PRESET_IDS = ["h3-turbo", "h3-max", "ltx", "wan", "ltx-pro", "ltx-a2v", "ltx-ref2v", "h3-ref2v", "fasth3-trim", "fasth3-trim-nvfp4", "fasth3-v2-nvfp4", "fasth3-4step-nvfp4", "fasth3-v2-nvfp4-preview", "fasth3-4step-nvfp4-preview", "h3-turbo-preview", "fasth3-trim-nvfp4-fast", "h3-larry-turbo", "h3-lightx2v-turbo", "vdn-h3", "vdn-h3-8step", "h3-lightx2v-turbo-v01", "fastwan21", "sfwan", "longlive", "wan14b", "wan22-i2v", "h3-family", "fasth3-family", "ltx-family", "streaming-family"] as const;
// END GENERATED
/** A serverless endpoint's presets: the pool presets plus `cpu` (the fake engine on CPU workers, for tests); serverless/presets.ts. */
export const SLS_PRESET_IDS = [...POOL_PRESET_IDS, "cpu"] as const;

// ---------------------------------------------------------------- names
/**
 * An fv-control name (cluster, standalone pod, pool, serverless endpoint):
 * a DNS label (RFC 1123: lower-case letters, digits and '-', starting with a
 * letter, not ending with '-'), at most 31 characters. It goes into Runpod
 * pod names (fv-ctl-<cluster>-<pool>-<MMDDHHMMSS>: at most 81 of Runpod's
 * 191), endpoint and template names (fvc-<name>-<stamp>), Durable Object
 * names and URLs (/api/v1/clusters/<name>).
 */
export const NAME_RE = /^[a-z](?:[a-z0-9-]{0,29}[a-z0-9])?$/;
export const NAME_MAX = 31;
export const NAME_RULE = "1-31 lower-case letters, digits and '-'; starts with a letter, does not end with '-'";
/** Names a route already uses (/api/v1/clusters/validate, /api/v1/clusters/new/price, #/clusters/new; /api/v1/serverless/{defaults,policy,validate,tick}). */
export const RESERVED_NAMES = {
  cluster: ["new", "validate"],
  pool: ["gateway"],
  endpoint: ["defaults", "policy", "validate", "tick"],
} as const;
export type NameKind = keyof typeof RESERVED_NAMES;
/** API token names (D1 api_tokens.name). */
export const TOKEN_NAME_RE = /^[A-Za-z0-9._-]{1,40}$/;
export const TOKEN_NAME_RULE = "1-40 of A-Z a-z 0-9 . _ -; unique among the active tokens";
/** User API key names (fv-serve /fv/v1/admin/keys). */
export const KEY_NAME_RE = /^[A-Za-z0-9 ._-]{1,60}$/;
export const KEY_NAME_RULE = "1-60 of letters, digits, space . _ -";
/** Env variable names (POSIX-ish; Runpod passes them to the container as is). */
export const ENV_KEY_RE = /^[A-Za-z_][A-Za-z0-9_]{0,127}$/;
export const ENV_KEY_RULE = "a letter or '_', then letters, digits or '_' (max 128)";
export const ENV_KEY_MESSAGE = `invalid variable name: ${ENV_KEY_RULE}`;

export const SHA_RE = /^[0-9a-f]{7,40}$/;
export const CHANNEL_RE = /^[a-z][a-z0-9-]{0,30}$/;
/** An OCI image reference: registry/repo[:tag][@sha256:digest] (lower-case registry and path). */
export const IMAGE_REF_RE = /^[a-z0-9.\-]+(:[0-9]+)?\/[a-z0-9._\-/]+(:[A-Za-z0-9._-]+)?(@sha256:[0-9a-f]{64})?$/;
/** A named worker config: a configs/serve file name fv-control carries and sends inline (worker-config.ts), written
 * `<file>.toml` or, as specs stored before the one-image decision (2026-10-25) do, `/etc/fv/<file>.toml`. */
export const CONFIG_NAME_RE = /^(?:\/etc\/fv\/)?[A-Za-z0-9._-]+\.toml$/;

/**
 * Values of the engine env keys fv-serve and the engine read
 * (cluster/catalog.json engine_env; the parsers in crates/): what the env
 * editors offer as a select or a toggle, and what the server accepts.
 */
export const ENV_VALUE_TYPES: Record<string, { kind: "enum" | "bool" | "path" | "secret"; values?: readonly string[] }> = {
  FASTVIDEO_ATTN_SAGE: { kind: "enum", values: ["0", "2", "off", "on"] }, // crates/fastvideo-cudarc/src/rt/attn_sage.rs forced()
  FASTVIDEO_FLASH_KERNEL: { kind: "enum", values: ["auto", "v1", "v2", "v3", "v3s", "dc"] }, // rt/sdpa_rule.rs flash_kernel_for; `cudnn` only with the cudnn-ref feature, which no serve image carries (device.rs cudnn_refusal)
  FASTVIDEO_NVFP4: { kind: "enum", values: ["1", "static_6", "static_4", "mse"] },
  FASTVIDEO_FP8: { kind: "bool" }, // envflag::bool_flag
  FASTVIDEO_H3_QUANT: { kind: "enum", values: ["w8a8", "mxfp8", "off"] },
  FASTVIDEO_LTX2_TEXT_FP8: { kind: "bool" },
  FASTVIDEO_TAE_DIR: { kind: "path" },
  FASTVIDEO_LTX_OFFLOAD: { kind: "enum", values: ["none", "cpu"] }, // ltx2/memory.rs LtxOffload::parse
  FASTVIDEO_DIT_OFFLOAD: { kind: "enum", values: ["auto", "resident", "streamed"] }, // wan/offload.rs DitOffload::parse
  FASTVIDEO_WAN_AUDIO: { kind: "enum", values: ["mmaudio"] },
  FV_LONGLIVE_WEIGHTS: { kind: "path" },
  FV_LONGLIVE_PRESET: { kind: "enum", values: ["longlive", "history-forcing"] }, // wan/causal.rs LongLivePreset::parse
  FV_LONGLIVE_RECACHE: { kind: "bool" },
  FV_LONGLIVE_INFINITY: { kind: "bool" },
  // Stream outputs (docs/serve/stream-outputs.md, crates/fastvideo-serve/src/config.rs).
  FV_CF_STREAM_API_TOKEN: { kind: "secret" },
  FV_OUTPUTS_ALLOW_PRIVATE: { kind: "bool" },
  FV_DIRECTOR_ALLOW_OUTPUT: { kind: "bool" },
};
/** A Runpod secret reference (`{{ RUNPOD_SECRET_name }}`): the value lives in Runpod (or FV_PROVIDER_SECRET_ENV). */
export const RUNPOD_SECRET_REF_RE = /^\{\{\s*RUNPOD_SECRET_[A-Za-z0-9_]+\s*\}\}$/;
export const BOOL_VALUES = ["0", "1", "true", "false", "on", "off"] as const;

/** Why a value of a known env key is wrong, or null (unknown keys take any string). A `secret` key's plain
 * value is wrong everywhere: a variable is set with `secret: true` (sealed; envvars.ts skips this check), a
 * serverless spec's env takes only a `{{ RUNPOD_SECRET_… }}` reference. */
export function envValueProblem(key: string, value: string): string | null {
  const t = ENV_VALUE_TYPES[key];
  if (!t) return null;
  const v = value.trim();
  if (t.kind === "secret")
    return RUNPOD_SECRET_REF_RE.test(v) ? null : `${key} is a secret: set it as a secret variable (sealed in D1), or as a {{ RUNPOD_SECRET_… }} reference`;
  if (t.kind === "bool") return (BOOL_VALUES as readonly string[]).includes(v.toLowerCase()) ? null : `${key} is a switch: 0 or 1`;
  if (t.kind === "enum") return t.values!.includes(v.toLowerCase()) ? null : `${key}: one of ${t.values!.join(", ")}`;
  return /^\/\S*$/.test(v) ? null : `${key}: an absolute path`;
}

/** Why a name of this kind is not allowed (pattern, reserved), or null. Uniqueness is the caller's (it needs D1). */
export function nameProblem(kind: NameKind, name: unknown): string | null {
  if (typeof name !== "string" || !name) return "required";
  if (name.length > NAME_MAX) return `at most ${NAME_MAX} characters`;
  if (!NAME_RE.test(name)) return NAME_RULE;
  if ((RESERVED_NAMES[kind] as readonly string[]).includes(name)) return `"${name}" is reserved (a route uses it)`;
  return null;
}

// ---------------------------------------------------------------- close matches
const tokens = (s: string) => s.toLowerCase().replace(/^nvidia\s+|geforce\s+/g, "").split(/[^a-z0-9.]+/).filter(Boolean);
/** The allowed values closest to a wrong one (shared tokens, then the shortest): "RTX 6000 PRO" → the RTX PRO 6000 Server Edition first. */
export function closeMatches(input: string, allowed: readonly string[], n = 3): string[] {
  const want = new Set(tokens(String(input)));
  if (!want.size) return [];
  const scored = allowed
    .map((a) => {
      const t = tokens(a);
      const hit = t.filter((x) => want.has(x)).length;
      const partial = [...want].filter((w) => t.some((x) => x !== w && (x.includes(w) || w.includes(x)))).length;
      return { a, score: hit * 2 + partial, len: a.length };
    })
    .filter((x) => x.score > 0)
    .sort((x, y) => y.score - x.score || x.len - y.len);
  if (scored.length) return scored.slice(0, n).map((x) => x.a);
  // No shared word: the longest common prefix (cpu3x → cpu3c, cpu3g, cpu3m).
  const lc = String(input).toLowerCase();
  const pre = (a: string) => {
    let i = 0;
    while (i < a.length && i < lc.length && a[i]!.toLowerCase() === lc[i]) i++;
    return i;
  };
  const best = Math.max(0, ...allowed.map(pre));
  return best >= 3 ? allowed.filter((a) => pre(a) === best).slice(0, n) : [];
}
/** "not a Runpod GPU type id: did you mean …" for an enum refusal. */
export function enumMessage(what: string, input: unknown, allowed: readonly string[]): string {
  const near = typeof input === "string" ? closeMatches(input, allowed) : [];
  return `${JSON.stringify(input)} is not ${what}${near.length ? `; did you mean ${near.map((x) => JSON.stringify(x)).join(" or ")}?` : ` (${allowed.length} allowed: ${allowed.slice(0, 6).join(", ")}…)`}`;
}

/** Runpod's largest container disk (GB). */
export const RUNPOD_DISK_MAX_GB = 500;
/** NVIDIA Brev's largest VM disk (GB; its elastic storage classes list 16 TiB): the schema's ceiling for
 * container_disk_gb, which on Brev sizes the VM's disk (providers.ts brevDisk). */
export const BREV_DISK_MAX_GB = 16384;
