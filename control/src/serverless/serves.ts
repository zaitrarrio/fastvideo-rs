// What a serverless endpoint serves, derived from its worker config before
// any worker boots (docs/control/serverless.md §1a): the models, their
// tasks and tiers, the API names that reach them (config aliases and the
// MiniMax tier names), the mounted APIs and fal apps, and the weight trees
// they load. The config is the preset's, the inline config_toml or a named
// configs/serve file (src/worker-config.ts): the spec's own, since the images
// bake none (docs/adr/0011-deploy-section.md). A config's [[models]] name
// variants of families/*.toml (families-gen.ts: family, tier, trees, public
// names); RECIPES keeps the task view per name (fake.rs for the fake engine);
// a worker's /fv/v1/capabilities is the truth, and compareCapabilities flags a
// difference once one is up.
import { configFile, namedConfig } from "../worker-config";
import { variantOf } from "../families";

// ---------------------------------------------------------------- a small TOML reader
/** Reads the subset of TOML the serve configs use: tables, [[arrays of tables]], quoted keys, strings,
 * booleans, numbers and one-line arrays. Enough to list models, aliases and protocols; not a validator. */
export function readToml(text: string): Record<string, any> {
  const root: Record<string, any> = {};
  let cur: Record<string, any> = root;
  const table = (path: string[], array: boolean) => {
    let t: any = root;
    path.forEach((k, i) => {
      const last = i === path.length - 1;
      if (last && array) {
        if (!Array.isArray(t[k])) t[k] = [];
        const o = {};
        t[k].push(o);
        t = o;
      } else {
        if (Array.isArray(t[k])) t = t[k][t[k].length - 1];
        else t = t[k] ??= {};
      }
    });
    return t;
  };
  const splitKey = (k: string) => (k.match(/"(?:[^"\\]|\\.)*"|[^.\s]+/g) || []).map((x) => (x.startsWith('"') ? JSON.parse(x) : x));
  for (const raw of text.split(/\r?\n/)) {
    const line = stripComment(raw).trim();
    if (!line) continue;
    let m = /^\[\[\s*(.+?)\s*\]\]$/.exec(line);
    if (m) {
      cur = table(splitKey(m[1]!), true);
      continue;
    }
    m = /^\[\s*(.+?)\s*\]$/.exec(line);
    if (m) {
      cur = table(splitKey(m[1]!), false);
      continue;
    }
    m = /^("(?:[^"\\]|\\.)*"|[A-Za-z0-9_.-]+)\s*=\s*(.+)$/.exec(line);
    if (!m) continue;
    const key = m[1]!.startsWith('"') ? JSON.parse(m[1]!) : m[1]!;
    cur[key] = value(m[2]!.trim());
  }
  return root;
}
function stripComment(s: string): string {
  let q: string | null = null;
  for (let i = 0; i < s.length; i++) {
    const c = s[i]!;
    if (q) {
      if (c === "\\" && q === '"') i++;
      else if (c === q) q = null;
    } else if (c === '"' || c === "'") q = c;
    else if (c === "#") return s.slice(0, i);
  }
  return s;
}
function value(v: string): unknown {
  if (v === "true") return true;
  if (v === "false") return false;
  if (/^[+-]?\d[\d_]*(\.\d+)?$/.test(v)) return Number(v.replace(/_/g, ""));
  if (v.startsWith('"')) {
    try {
      return JSON.parse(v);
    } catch {
      return v.slice(1, -1);
    }
  }
  if (v.startsWith("'")) return v.slice(1, v.lastIndexOf("'"));
  if (v.startsWith("[") && v.endsWith("]")) {
    const items = v.slice(1, -1).match(/"(?:[^"\\]|\\.)*"|'[^']*'|[^,\s][^,]*/g) || [];
    return items.map((x) => value(x.trim()));
  }
  return v;
}

// ---------------------------------------------------------------- recipes
export type Tier = "max" | "turbo" | "draft";
const H3 = ["t2v", "i2v", "keyframes"];
const LTX_TURBO = ["t2v", "i2v", "keyframes", "a2v", "retake", "extend"];
const LTX_PRO = ["t2v", "i2v", "keyframes", "retake", "extend"];
/** recipe → tasks and tier (crates/fastvideo-engine-service/src/cuda/caps.rs: h3_caps, ltx2_caps, wan_caps, sfwan_caps). */
export const RECIPES: Record<string, { tasks: string[]; tier: Tier | null }> = {
  "h3-max": { tasks: H3, tier: "max" },
  "sol-h3": { tasks: H3, tier: "max" },
  "h3-turbo": { tasks: H3, tier: "turbo" },
  "fasth3-4step-vsa": { tasks: H3, tier: "turbo" },
  "fasth3-8step-dense": { tasks: H3, tier: null },
  "h3-trim": { tasks: ["t2v"], tier: null },
  "h3-larry-turbo": { tasks: H3, tier: null },
  "h3-lightx2v-turbo": { tasks: H3, tier: null },
  "h3-lightx2v-turbo-v01": { tasks: H3, tier: null },
  "fasth3-trim-8step": { tasks: ["t2v"], tier: null },
  "h3-trim-nvfp4": { tasks: ["t2v"], tier: null },
  "fasth3-trim-nvfp4": { tasks: ["t2v"], tier: null },
  "h3-trim-nvfp4-fast": { tasks: ["t2v"], tier: null },
  "fasth3-trim-nvfp4-fast": { tasks: ["t2v"], tier: null },
  "h3-v2-nvfp4": { tasks: ["t2v"], tier: null },
  "fasth3-v2-nvfp4": { tasks: ["t2v"], tier: null },
  "h3-turbo-nvfp4": { tasks: ["t2v"], tier: null },
  "fasth3-4step-vsa-nvfp4": { tasks: ["t2v"], tier: null },
  "h3-v2-nvfp4-preview": { tasks: ["t2v"], tier: null },
  "fasth3-v2-nvfp4-taeh3": { tasks: ["t2v"], tier: null },
  "h3-turbo-nvfp4-preview": { tasks: ["t2v"], tier: null },
  "fasth3-4step-vsa-nvfp4-taeh3": { tasks: ["t2v"], tier: null },
  "h3-turbo-preview": { tasks: H3, tier: null },
  "fasth3-4step-vsa-taeh3": { tasks: H3, tier: null },
  "vdn-h3": { tasks: ["t2v"], tier: null },
  "vdn-h3-50step": { tasks: ["t2v"], tier: null },
  "vdn-h3-8step": { tasks: ["t2v"], tier: null },
  "h3-draft": { tasks: H3, tier: "draft" },
  "fasth3-4step-vsa-480p-taeh3": { tasks: H3, tier: "draft" },
  "h3-ref2v-max": { tasks: ["ref2v"], tier: "max" },
  "h3-ref2v-turbo": { tasks: ["ref2v"], tier: "turbo" },
  "ltx-turbo": { tasks: LTX_TURBO, tier: "turbo" },
  "ltx25-distill-sol": { tasks: LTX_TURBO, tier: "turbo" },
  "ltx-draft": { tasks: LTX_TURBO, tier: "draft" },
  "ltx25-distill-sol-nvfp4-taehv": { tasks: LTX_TURBO, tier: "draft" },
  "ltx-pro": { tasks: LTX_PRO, tier: "max" },
  "ltx25-distill-dense": { tasks: LTX_PRO, tier: "max" },
  "ltx25-ref2v": { tasks: ["ref2v"], tier: "max" },
  "ltx25-a2v-guided": { tasks: ["a2v"], tier: "max" },
  "wan-max": { tasks: ["t2v", "i2v"], tier: "max" },
  "wan22-ti2v-5b": { tasks: ["t2v", "i2v"], tier: "max" },
  "wan-turbo": { tasks: ["t2v", "i2v"], tier: "turbo" },
  "fastwan22-ti2v-5b": { tasks: ["t2v", "i2v"], tier: "turbo" },
  "wan-draft": { tasks: ["t2v", "i2v"], tier: "draft" },
  "fastwan22-ti2v-5b-taehv": { tasks: ["t2v", "i2v"], tier: "draft" },
  "fastwan21-1.3b": { tasks: ["t2v"], tier: null },
  "fastwan21-1.3b-taehv": { tasks: ["t2v"], tier: null },
  "wan14b-turbo": { tasks: ["t2v"], tier: null },
  "wan22-i2v-a14b-4step": { tasks: ["i2v"], tier: null },
  "wan22-i2v-a14b-4step-taehv": { tasks: ["i2v"], tier: null },
  "sfwan21-1.3b": { tasks: ["stream"], tier: null },
  "longlive-1.3b": { tasks: ["stream"], tier: null },
};
/** The fake engine's built-in models and their public API names (crates/fastvideo-engine-service/src/fake.rs
 * FakeModel::default_set; a fake config with [[models]] serves those variants instead). */
const FAKE: Record<string, { family: string; recipe: string; public_names?: string[] }> = {
  "fake-h3-max": { family: "h3", recipe: "h3-max", public_names: ["MiniMax-H3-Max"] },
  "fake-sol-h3": { family: "h3", recipe: "h3-max" },
  "fake-h3-turbo": { family: "h3", recipe: "h3-turbo", public_names: ["MiniMax-H3", "MiniMax-H3-Turbo"] },
  "fake-ltx-pro": { family: "ltx2", recipe: "ltx-pro" },
  "fake-ltx-turbo": { family: "ltx2", recipe: "ltx-turbo" },
  "fake-wan": { family: "wan", recipe: "fastwan21-1.3b", public_names: ["fastwan-1.3b"] },
  "fake-sfwan": { family: "wan", recipe: "sfwan21-1.3b" },
};

/** fv-serve's [protocols] defaults (crates/fastvideo-serve/src/config.rs ProtocolsCfg::default). */
const PROTOCOL_DEFAULTS: Record<string, boolean> = { openai_videos: true, fastwan: false, minimax: true, fal: true, fal_director: true, ltx: true, reactor: true, native: true };
const DEFAULT_FAL_APPS = [
  "minimax/h3-max", "minimax/h3-turbo", "minimax/h3-draft", "minimax/h3-max-turbo", "minimax/h3",
  // The H3 variant apps (fastvideo_fal::H3_VARIANT_APPS): one model page per served variant.
  "minimax/h3-trim", "minimax/h3-trim-nvfp4", "minimax/h3-trim-nvfp4-fast", "minimax/h3-turbo-nvfp4", "minimax/h3-turbo-nvfp4-preview",
  "minimax/h3-turbo-preview", "minimax/h3-v2-nvfp4", "minimax/h3-v2-nvfp4-preview", "minimax/h3-turbo-lora", "minimax/h3-turbo-lightx2v",
  "minimax/h3-turbo-lightx2v-v0.1", "minimax/h3-plug", "minimax/h3-plug-cfg", "minimax/h3-8step", "minimax/vdn-h3", "minimax/vdn-h3-8step",
];
/** What each API is, for the endpoint page. */
export const PROTOCOL_INFO: Record<string, string> = {
  native: "native (/fv/v1/jobs)",
  minimax: "MiniMax V2 (/v2/video_generation)",
  fal: "fal queue (/<app>/<endpoint>)",
  openai_videos: "OpenAI videos (/v1/videos)",
  ltx: "LTX API (/v1, /v2 text-to-video …)",
  fastwan: "FastWan API",
  fal_director: "fal director",
  reactor: "Reactor (streams)",
};

export interface ServedModel {
  id: string;
  family: string;
  recipe: string;
  tier: Tier | null;
  tasks: string[];
  served_names: string[];
  resident: boolean;
  weights: string[];
}
export interface Serves {
  /** Where the config came from. */
  source: { kind: "inline" | "named" | "unknown"; config: string | null; note?: string };
  engine: string;
  swap: boolean;
  models: ServedModel[];
  /** API names that reach a model: the served variants' public names (families/*.toml public_names; the fake
   * engine's own) and the MiniMax names (tier resolution, as fv-serve's MiniMax adapter does). */
  aliases: { name: string; model: string; via: "manifest" | "tier" }[];
  protocols: string[];
  fal_apps: string[];
  tasks: string[];
  weights: string[];
}

const treeOf = (p: unknown): string | null => {
  if (typeof p !== "string") return null;
  const m = /^(?:\$\{FV_WEIGHTS\}|\/workspace\/weights|\/runpod-volume\/weights)\/([^/"]+)/.exec(p);
  return m ? m[1]! : null;
};

/** The serving view of one worker config (TOML text). */
export function servesOfToml(text: string, source: Serves["source"]): Serves {
  const t = readToml(text);
  const engine = String(t.engine?.backend ?? "cuda");
  const models: ServedModel[] = [];
  // Public API names per served model, in model order (CapabilityTable::public_aliases).
  const publicNames: { model: string; names: string[]; t2v: boolean }[] = [];
  const cfgModels = Array.isArray(t.models) ? t.models : [];
  if (engine === "fake" && !cfgModels.length) {
    for (const [id, f] of Object.entries(FAKE)) {
      const r = RECIPES[f.recipe];
      models.push({ id, family: f.family, recipe: f.recipe, tier: r?.tier ?? null, tasks: r?.tasks ?? [], served_names: [id], resident: true, weights: [] });
      publicNames.push({ model: id, names: f.public_names ?? [], t2v: (r?.tasks ?? []).includes("t2v") });
    }
  }
  for (const m of cfgModels) {
    // [[models]] names a variant of families/*.toml (plan A3): its id, a served name or a tier alias; `id` defaults
    // to the variant's id, `weights` to its trees (a path names another tree for the variant's own).
    const name = String(m.variant ?? "");
    const v = variantOf(name);
    const id = typeof m.id === "string" && m.id ? m.id : v?.id ?? name;
    const r = RECIPES[name] ?? (v ? RECIPES[v.id] : undefined);
    // A `weights` path replaces the variant's own tree (its recipe's `weights`); the other trees stay.
    const own = treeOf(m.weights);
    const weights = v ? v.weight_trees.map((t) => (own && t === v.main_tree ? own : t)) : own ? [own] : [];
    const served = [id, ...(v ? [v.id] : []), ...(Array.isArray(m.served_names) ? m.served_names.map(String) : []), ...(v?.served_names ?? [])];
    models.push({
      id,
      family: v?.family ?? "",
      recipe: name,
      tier: v ? v.tier : r?.tier ?? null,
      tasks: r?.tasks ?? v?.tasks ?? [],
      served_names: [...new Set(served)],
      resident: m.resident === true,
      weights: [...new Set(weights)],
    });
    publicNames.push({ model: id, names: v?.public_names ?? [], t2v: (v?.tasks ?? []).includes("t2v") });
  }
  const p = t.protocols && typeof t.protocols === "object" ? t.protocols : {};
  const protocols = Object.keys(PROTOCOL_DEFAULTS).filter((k) => (typeof p[k] === "boolean" ? p[k] : PROTOCOL_DEFAULTS[k]));
  const fal_apps = protocols.includes("fal") ? (Array.isArray(p.fal_apps) ? p.fal_apps.map(String) : DEFAULT_FAL_APPS) : [];
  const aliases: Serves["aliases"] = [];
  const claimed = new Map<string, { model: string; t2v: boolean }>();
  for (const p of [...publicNames].sort((a, b) => (a.model < b.model ? -1 : a.model > b.model ? 1 : 0)))
    for (const n of p.names) {
      const have = claimed.get(n);
      if (!have || (!have.t2v && p.t2v)) claimed.set(n, { model: p.model, t2v: p.t2v });
    }
  for (const [name, c] of [...claimed].sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))) aliases.push({ name, model: c.model, via: "manifest" });
  const cfgAliases: Record<string, string> = Object.fromEntries(aliases.map((a) => [a.name, a.model]));
  if (protocols.includes("minimax")) {
    // crates/fastvideo-minimax resolve_caps: a public name, else the canonical tier alias, else the H3 model of that tier.
    const h3 = models.filter((m) => m.family === "h3");
    const ofTier = (tier: Tier) => {
      const at = h3.filter((m) => m.tier === tier);
      return at.find((m) => m.tasks.includes("t2v")) ?? at[0];
    };
    for (const [name, tier] of [["MiniMax-H3-Max", "max"], ["MiniMax-H3-Turbo", "turbo"], ["MiniMax-H3-Draft", "draft"], ["MiniMax-H3", "max"]] as const) {
      if (cfgAliases[name]) continue;
      const canon = cfgAliases[`h3-${tier}`];
      const m = canon ? h3.find((x) => x.id === canon) : ofTier(tier) ?? (name === "MiniMax-H3" ? h3[0] : undefined);
      if (m) aliases.push({ name, model: m.id, via: "tier" });
    }
  }
  return {
    source,
    engine,
    swap: t.engine?.swap === true,
    models,
    aliases,
    protocols,
    fal_apps,
    tasks: [...new Set(models.flatMap((m) => m.tasks))],
    weights: [...new Set(models.flatMap((m) => m.weights))],
  };
}

/** The config TOML a spec runs and where it comes from: its inline config_toml, or the named configs/serve file
 * (fv-control sends either at boot). The spec's own config, never the image's: the images bake none. */
export function configOf(spec: { config?: string; config_toml?: string }): { text: string | null; source: Serves["source"] } {
  if (spec.config_toml) return { text: spec.config_toml, source: { kind: "inline", config: null } };
  if (!spec.config) return { text: null, source: { kind: "unknown", config: null, note: "no worker config: the workers would refuse to boot (the images bake none)" } };
  const text = namedConfig(spec.config) ?? null;
  return { text, source: { kind: text ? "named" : "unknown", config: configFile(spec.config) } };
}

/** What a spec serves (null fields when its config is unknown, e.g. a name fv-control does not carry). */
export function servesOf(spec: Parameters<typeof configOf>[0]): Serves {
  const c = configOf(spec);
  if (!c.text) return { source: { ...c.source, note: c.source.note ?? "the config is not one fv-control knows: nothing derived" }, engine: "?", swap: false, models: [], aliases: [], protocols: [], fal_apps: [], tasks: [], weights: [] };
  return servesOfToml(c.text, c.source);
}

/** A worker's /fv/v1/capabilities (the body, or a queue http job's output wrapping it) against the derived view. */
export function compareCapabilities(serves: Serves, caps: unknown): { ok: boolean; served: string[]; missing: string[]; extra: string[]; note?: string } {
  const body = findCaps(caps);
  if (!body) return { ok: false, served: [], missing: [], extra: [], note: "no capabilities body (models[]) in the reply" };
  const ids: string[] = body.models.map((m: any) => String(m?.caps?.id ?? m?.id ?? "")).filter(Boolean);
  const want = serves.models.map((m) => m.id);
  const missing = want.filter((x) => !ids.includes(x));
  const extra = ids.filter((x) => !want.includes(x));
  return { ok: !missing.length && !extra.length, served: ids, missing, extra };
}
function findCaps(v: unknown, depth = 0): { models: unknown[] } | null {
  if (depth > 4 || v === null || v === undefined) return null;
  if (typeof v === "string") {
    try {
      return findCaps(JSON.parse(v), depth + 1);
    } catch {
      return null;
    }
  }
  if (typeof v !== "object") return null;
  const o = v as any;
  if (Array.isArray(o.models)) return o;
  for (const k of ["body", "output", "result"]) {
    const r = findCaps(o[k], depth + 1);
    if (r) return r;
  }
  return null;
}
