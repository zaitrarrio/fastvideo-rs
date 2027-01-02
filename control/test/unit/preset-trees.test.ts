// Every preset's weight trees against what its fv-serve config reads (docs/ops/r2-bench-2026-10-12.md finding 1: the
// h3 presets listed h3-base only, so an r2 worker never got the FastH3 LoRA and the load failed). The config names
// `weights = "${FV_WEIGHTS}/<tree>"` per model; the engine finds more beside it per recipe (recipe-trees.ts), and that
// table is tied to the Rust sources here, so a new adapter or tree layout fails this test instead of a worker.
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { WORKER_CONFIGS } from "../../src/cluster/worker-configs";
import { POOL_PRESETS } from "../../src/presets";
import { poolTrees, weightsPlan, weightsSource } from "../../src/providers";
import { R2_AUX_TREES } from "../../src/r2weights";
import { R2_TREES } from "../../src/r2-trees";
import { MANIFEST_VARIANTS, MODEL_NAMES } from "../../src/families-gen";
import { FASTH3_LORA, MXFP8_TREE_GLOB, RECIPE_TREES, recipeTreesOf } from "../../src/recipe-trees";
import { readToml } from "../../src/serverless/serves";
import { SLS_PRESETS } from "../../src/serverless/presets";
import { slsFetchTrees, slsTrees } from "../../src/serverless/weights";
import { missingTrees } from "../../src/volumes";
import { AUX_FILES, HUB_TREES } from "../../src/weights-sources";
import type { Env } from "../../src/env";

const ROOT = new URL("../../../", import.meta.url).pathname;
/** h3/ltx presets whose trees are not all on the EU volume (R2 only). Empty since 2026-11-24: the owner had the
 * NVFP4, Trim, LoRA and VDN trees filled onto the (now 1000 GB) volume (docs/ops/runpod-volumes.md §0b). */
const R2_ONLY_PRESETS = new Set<string>([]);
const rust = (p: string) => readFileSync(`${ROOT}${p}`, "utf8");
/** A preset's worker config: its inline TOML (every preset sends its config at boot), else the named file's. */
const configOf = (p: (typeof POOL_PRESETS)[number]) => {
  if (p.pool.config_toml) return p.pool.config_toml;
  const f = p.pool.config!.split("/").pop()!;
  return WORKER_CONFIGS[f] || readFileSync(`${ROOT}configs/serve/${f}`, "utf8");
};
/** A config path's tree: the first segment under the weights root, or a published nested tree by its full name. */
const treeOf = (path: string) => {
  const m = /(?:\$\{FV_WEIGHTS\}|\/workspace\/weights|\/runpod-volume\/weights)\/([A-Za-z0-9._-]+)(?:\/([A-Za-z0-9._-]+))?/.exec(path);
  if (!m) return null;
  const nested = m[2] ? `${m[1]}/${m[2]}` : "";
  return nested && (HUB_TREES[nested] || R2_TREES[nested]) ? nested : m[1]!;
};
/** What the preset's config reads: its models' weights paths (and LongLive paths) when they name another tree, plus
 * each variant's own trees ([[models]] variant, plan A3). */
function expected(p: (typeof POOL_PRESETS)[number]) {
  const cfg = readToml(configOf(p));
  const required = new Set<string>();
  const prequant = new Set<string>();
  for (const m of cfg.models as Record<string, unknown>[]) {
    for (const k of ["weights", "longlive"]) if (typeof m[k] === "string") required.add(treeOf(m[k] as string)!);
    const r = recipeTreesOf(String(m.variant));
    expect(r, `${p.id}: variant ${String(m.variant)} is not in recipe-trees.ts: add what the engine reads for it`).toBeTruthy();
    r!.required.forEach((t) => required.add(t));
    r!.prequant.forEach((t) => prequant.add(t));
  }
  return { required: [...required].sort(), prequant: [...prequant].sort() };
}

describe("preset trees: each preset lists every tree its config reads", () => {
  for (const p of POOL_PRESETS) {
    it(p.id, () => {
      const e = expected(p);
      expect([...p.weights].sort(), `${p.id}: weights`).toEqual(e.required);
      if (p.members) {
        // A family preset may leave pre-quantized trees out (disk), only saying so.
        for (const t of p.prequant ?? []) expect(e.prequant, `${p.id}: prequant ${t}`).toContain(t);
        if ((p.prequant ?? []).length < e.prequant.length) expect(JSON.stringify(p.left_out), `${p.id}: says why it leaves pre-quantized trees out`).toMatch(/pre-quantized/);
      } else expect([...(p.prequant ?? [])].sort(), `${p.id}: prequant`).toEqual(e.prequant);
      for (const t of [...p.weights, ...(p.prequant ?? [])]) {
        expect(R2_TREES[t], `${p.id}: ${t} is published in the R2 weights store`).toBeTruthy();
      }
      // The EU volume holds H3 + LTX only (owner decision 2026-10-13; every H3 tree the presets read since the
      // 2026-11-24 fill): a preset's trees are all on it (it mounts the volume) or the Runpod pool defaults to
      // weights_source r2.
      const off = missingTrees("bz0ofkfx45", [...p.weights, ...(p.prequant ?? [])])!;
      if (/^(h3|fasth3|vdn-h3|ltx)/.test(p.id) && !R2_ONLY_PRESETS.has(p.id)) expect(off, `${p.id}: on the EU volume`).toEqual([]);
      else expect(off.length, `${p.id}: not on the EU volume`).toBeGreaterThan(0);
      expect(weightsSource({ ...p.pool }), `${p.id}: Runpod default`).toBe(off.length ? "r2" : "volume");
      // a nested tree sits inside a tree of the same preset (the fetcher places it there, as on the volume)
      for (const t of p.prequant ?? []) expect(p.weights).toContain(t.split("/")[0]);
    });
  }
  it("the h3 turbo and max presets carry the FastH3 LoRA (vsa-datafree / dense-datafree)", () => {
    for (const id of ["h3-turbo", "h3-max"]) expect(POOL_PRESETS.find((p) => p.id === id)!.weights).toContain(FASTH3_LORA);
  });
});

describe("the H3 NVFP4 tier, its fast previews and the fastest Trim (owner decisions 2026-10-14)", () => {
  const cases: [string, string, string, string[]][] = [
    // preset, the pool model's recipe, the variant its config names, the trees beyond h3-base's
    ["fasth3-v2-nvfp4", "h3-v2-nvfp4", "fasth3-v2-nvfp4", ["fasth3-v2-nvfp4"]],
    ["fasth3-4step-nvfp4", "h3-turbo-nvfp4", "fasth3-4step-vsa-nvfp4", ["fasth3-4step-vsa-nvfp4"]],
    ["fasth3-v2-nvfp4-preview", "h3-v2-nvfp4-preview", "fasth3-v2-nvfp4-taeh3", ["fasth3-v2-nvfp4"]],
    ["fasth3-4step-nvfp4-preview", "h3-turbo-nvfp4-preview", "fasth3-4step-vsa-nvfp4-taeh3", ["fasth3-4step-vsa-nvfp4"]],
    ["h3-turbo-preview", "h3-turbo-preview", "fasth3-4step-vsa-taeh3", [FASTH3_LORA]],
    ["fasth3-trim-nvfp4-fast", "h3-trim-nvfp4-fast", "fasth3-trim-nvfp4-fast", ["fasth3-trim-8step", "fasth3-trim-8step-nvfp4"]],
  ];
  for (const [id, recipe, catalog, trees] of cases) {
    it(id, () => {
      const p = POOL_PRESETS.find((x) => x.id === id)!;
      expect(p, id).toBeTruthy();
      const cfg = readToml(configOf(p));
      const models = cfg.models as Record<string, unknown>[];
      expect(models.map((m) => m.variant)).toEqual([catalog]);
      expect(p.pool.models.map((m) => m.recipe)).toEqual([recipe]);
      expect(RECIPE_TREES[recipe]!.catalog).toBe(catalog);
      expect(MANIFEST_VARIANTS[catalog], `${catalog} is a variant of the family manifests (the fv-serve catalog)`).toBeTruthy();
      expect([...p.weights].sort()).toEqual(["h3-base", ...trees].sort());
      // The NVFP4 / Trim release trees were R2 only until the 2026-11-24 fill put them on the EU volume: every one
      // of these presets defaults to the volume now.
      expect(weightsSource({ ...p.pool }), id).toBe("volume");
    });
  }
  it("the preview and fastest choices are never a default: the standard H3 pools are unchanged", () => {
    const turbo = POOL_PRESETS.find((x) => x.id === "h3-turbo")!;
    expect(turbo.pool.models.map((m) => m.recipe)).toEqual(["h3-turbo"]);
    for (const id of ["fasth3-v2-nvfp4-preview", "fasth3-4step-nvfp4-preview", "h3-turbo-preview", "fasth3-trim-nvfp4-fast"])
      expect(POOL_PRESETS.find((x) => x.id === id)!.description).toMatch(/never a default|opt-in/i);
    expect(POOL_PRESETS.find((x) => x.id === "fasth3-trim-nvfp4-fast")!.description).toMatch(/DIFFERENT MODEL.*NOT gate-equivalent/);
  });
  it("the fastest Trim turns its FP4 attention on by recipe, not by a process-wide variable", () => {
    const p = POOL_PRESETS.find((x) => x.id === "fasth3-trim-nvfp4-fast")!;
    expect(configOf(p)).not.toMatch(/^[^#\n]*FASTVIDEO_H3_VSA_FP4\s*=/m);
    expect(rust("crates/fastvideo-models/src/h3/config.rs")).toContain('"trim-8step-nvfp4-fp4attn" | "fasth3-trim-nvfp4-fast" | "h3-trim-nvfp4-fast"');
  });
});

describe("recipe-trees.ts against the Rust sources", () => {
  const lora = rust("crates/fastvideo-models/src/h3/lora.rs");
  const caps = rust("crates/fastvideo-engine-service/src/cuda/caps.rs");
  it("the FastH3 adapters are looked for beside the base, both variants", () => {
    expect(lora).toContain(`"${FASTH3_LORA}/vsa-datafree/adapter_model.safetensors"`);
    expect(lora).toContain(`"${FASTH3_LORA}/dense-datafree/adapter_model.safetensors"`);
    expect(lora).toMatch(/"4step-vsa" \| "preview-vsa" \| "fasth3-4step-vsa" => Some\(Self::Vsa\)/);
  });
  it("the tier aliases resolve to the manifest variants the table names, on h3-base", () => {
    // The manifests (families/*.toml) are the source (plan A3): the engine catalog is their projection.
    expect(MODEL_NAMES["h3-turbo"]).toEqual({ variant: "fasth3-4step-vsa", kind: "tier" });
    expect(MODEL_NAMES["h3-max"]).toEqual({ variant: "sol-h3", kind: "tier" });
    expect(MANIFEST_VARIANTS["fasth3-4step-vsa"]!.trees).toEqual([FASTH3_LORA, "h3-base"]);
    expect(MANIFEST_VARIANTS["sol-h3"]!.trees).toEqual([FASTH3_LORA, "h3-base"]);
    expect(rust("families/h3.toml")).toContain('ref_weights = "${weights}/h3-ref2va"');
    for (const [recipe, r] of Object.entries(RECIPE_TREES)) {
      const v = MANIFEST_VARIANTS[r.catalog];
      expect(v, `${recipe} -> ${r.catalog} is a manifest variant`).toBeTruthy();
      // The recipe's trees are the variant's, every one published.
      expect(r.required, recipe).toEqual(v!.weight_trees);
      for (const t of r.required) expect(R2_TREES[t], `${recipe}: ${t} is published`).toBeTruthy();
    }
    expect(caps).toContain('pub const LTX25_DEV_DIT: &str = "ltx25-dev/transformer_full"');
    expect(rust("crates/fastvideo-models/src/ltx2/lora.rs")).toContain('pub const LTX25_INGREDIENTS_DIR: &str = "ltx25-ic-lora-ingredients"');
  });
  it("the pre-quantized trees are named as the loaders look for them", () => {
    expect(rust("crates/fastvideo-cudarc/src/llm/prequant.rs")).toContain('pub const DIR_NAME: &str = "text_encoder_fp8"');
    expect(rust("crates/fastvideo-cudarc/src/h3/dit_tree.rs")).toContain('format!("transformer_prequant_{recipe}_{}", quant.as_str())');
    for (const r of Object.values(RECIPE_TREES))
      for (const t of r.prequant) expect(t, "a prequant tree is text_encoder_fp8 or transformer_prequant_<recipe>_<quant>").toMatch(/^[a-z0-9-]+\/(text_encoder_fp8|transformer_prequant_[a-z0-9-]+_(mxfp8|w8a8))$/);
    // the MXFP8 DiT trees only help on sm_100+: QuantMode::for_sm runs W8A8 below that (the boot skips them)
    expect(rust("crates/fastvideo-cudarc/src/rt/quant.rs")).toMatch(/self == Self::Mxfp8 && live_sm\.is_some_and\(\|sm\| sm < 10\)/);
    expect(MXFP8_TREE_GLOB).toBe("*_mxfp8");
  });
});

describe("the trees a config without a preset loads (plan A3: [[models]] name variants)", () => {
  const larry = `[engine]\nbackend = "cuda"\n[[models]]\nvariant = "h3-larry-turbo"\nresident = true\n`;
  it("pools: a custom inline config and a named config resolve their variants' trees", () => {
    expect(poolTrees({ id: "c", count: 1, compute: "GPU", config_toml: larry } as any)).toEqual(["h3-base", "h3-turbo-loras/larry"]);
    expect(poolTrees({ id: "c", count: 1, compute: "GPU", config: "/etc/fv/runpod-wan14b.toml" } as any)).toEqual([
      "longlive-plug/wan21-t2v-14b-cfg",
      "longlive-plug/wan21-t2v-14b-few-step",
      "wan21-t2v-14b",
    ]);
    expect(poolTrees({ id: "c", count: 1, compute: "GPU", config: "/etc/fv/runpod-wan22-i2v.toml" } as any)).toEqual(["fastwan21-1.3b", "wan22-i2v-a14b-lightx2v-4step"]);
    // A `weights` path replaces the variant's own tree.
    const moved = `[[models]]\nvariant = "wan-max"\nweights = "\${FV_WEIGHTS}/my-wan"\nresident = true\n`;
    expect(poolTrees({ id: "c", count: 1, compute: "GPU", config_toml: moved } as any)).toEqual(["my-wan"]);
  });
  it("serverless: the same for an endpoint's custom inline and baked configs", () => {
    expect(slsTrees({ compute: "GPU", config_toml: larry, image: { channel: "stable" } })).toEqual(["h3-base", "h3-turbo-loras/larry"]);
    expect(slsTrees({ compute: "GPU", config: "/etc/fv/runpod-wan14b.toml", image: { channel: "stable" } })).toEqual([
      "longlive-plug/wan21-t2v-14b-cfg",
      "longlive-plug/wan21-t2v-14b-few-step",
      "wan21-t2v-14b",
    ]);
  });
});

describe("the trees a boot fetches", () => {
  const env = {} as Env;
  it("serverless r2: the preset's weights, its pre-quantized trees and the aux trees", () => {
    const p = SLS_PRESETS.find((x) => x.id === "h3-turbo")!;
    const spec = { compute: "GPU" as const, preset: p.id, config_toml: p.config_toml, image: { channel: "stable" } };
    expect(slsTrees(spec)).toEqual(["FastH3-4-step-Preview-v1-LoRA", "h3-base", "h3-base/text_encoder_fp8", "h3-base/transformer_prequant_4step-vsa_mxfp8"]);
    expect(slsFetchTrees(env, spec)).toEqual(["FastH3-4-step-Preview-v1-LoRA", "auxiliary/lpips", "auxiliary/tae", "h3-base", "h3-base/text_encoder_fp8", "h3-base/transformer_prequant_4step-vsa_mxfp8"]);
    expect(slsFetchTrees({ WEIGHTS_R2_AUX: "0" } as Env, spec)).toEqual(slsTrees(spec));
    expect(slsFetchTrees(env, { compute: "CPU", preset: "cpu", config: "runpod-fake.toml", image: { channel: "stable" } })).toEqual([]);
  });
  it("pods: r2 adds the pre-quantized and aux trees; the Hub gets only what it has (no prequant)", () => {
    const pool = { ...POOL_PRESETS.find((x) => x.id === "h3-max")!.pool, provider: "brev" as const, provider_gpu: "g7e.2xlarge" };
    const r2 = weightsPlan({ ...pool, weights_source: "r2" }, env);
    expect(r2.unsupported).toEqual([]);
    expect([...r2.trees].sort()).toEqual(["FastH3-4-step-Preview-v1-LoRA", "auxiliary/lpips", "auxiliary/tae", "h3-base", "h3-base/text_encoder_fp8", "h3-base/transformer_prequant_sol-h3_mxfp8"]);
    const hub = weightsPlan({ ...pool, weights_source: "hub" }, env);
    expect(hub.unsupported).toEqual([]);
    expect([...hub.trees].sort()).toEqual(["FastH3-4-step-Preview-v1-LoRA", "h3-base"]);
  });
  it("the aux trees in R2 hold exactly the aux files (same paths, same bytes)", () => {
    for (const t of R2_AUX_TREES) {
      const files = AUX_FILES.filter((a) => a.path.startsWith(`${t}/`));
      expect(R2_TREES[t]!.files, t).toBe(files.length);
      expect(R2_TREES[t]!.bytes, t).toBe(files.reduce((s, a) => s + a.size, 0));
    }
    expect(AUX_FILES.every((a) => R2_AUX_TREES.some((t) => a.path.startsWith(`${t}/`)))).toBe(true);
  });
});
