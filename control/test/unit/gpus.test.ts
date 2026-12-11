// gpus.ts: what each Runpod GPU type offers (memory, compute capability) against what the models' variants need
// (families/*.toml gpu, raised as the engine's startup check does), and the cluster pools' launch check.
import { describe, expect, it } from "vitest";
import { RUNPOD_GPU_TYPES } from "../../src/enums";
import { GPU_MEMORY_GB, GPU_SM, gpuShortfall, gpusFor, smFor } from "../../src/gpus";
import { poolLaunchIssues } from "../../src/cluster/payloads";
import { defaultSpec, normalizeSpec, presetPool } from "../../src/cluster/spec";
import { MODEL_PRESETS, POOL_PRESETS, poolGpuNeed } from "../../src/presets";

describe("gpus.ts", () => {
  it("knows every Runpod GPU type's compute capability", () => {
    for (const g of RUNPOD_GPU_TYPES) expect(GPU_SM[g], g).toBeTypeOf("number");
    expect(Object.keys(GPU_SM).sort()).toEqual(Object.keys(GPU_MEMORY_GB).sort());
  });
  it("smFor raises min_sm by needs like device.rs Requirements::min_sm", () => {
    expect(smFor({ min_sm: 80, needs: [] })).toBe(80);
    expect(smFor({ min_sm: 80, needs: ["fp8"] })).toBe(89);
    expect(smFor({ min_sm: 89, needs: ["fp8", "nvfp4"] })).toBe(100);
    expect(smFor({ min_sm: 120, needs: ["fp8"] })).toBe(120);
  });
  it("gpuShortfall: memory, compute capability, AMD; an unknown type passes", () => {
    const nvfp4 = { vram_gb: 80, sm: 100 };
    expect(gpuShortfall("NVIDIA RTX PRO 6000 Blackwell Server Edition", nvfp4)).toBeNull();
    expect(gpuShortfall("NVIDIA B200", nvfp4)).toBeNull();
    expect(gpuShortfall("NVIDIA H200", nvfp4)).toMatch(/sm_90; it needs sm_100/);
    expect(gpuShortfall("NVIDIA GeForce RTX 5090", nvfp4)).toMatch(/32 GB/);
    expect(gpuShortfall("AMD Instinct MI300X OAM", { vram_gb: 0, sm: 0 })).toMatch(/not an NVIDIA GPU/);
    expect(gpuShortfall("NVIDIA Future 9000", nvfp4)).toBeNull();
    expect(gpusFor(nvfp4)).not.toContain("NVIDIA H200");
    expect(gpusFor(nvfp4)).toContain("NVIDIA B200");
  });
  it("presets carry their variants' compute capability: the NVFP4 ones and the H3 family need sm_100", () => {
    for (const p of MODEL_PRESETS) expect(p.min_sm, p.id).toBeGreaterThanOrEqual(80);
    expect(POOL_PRESETS.find((p) => p.id === "fasth3-v2-nvfp4")!.min_sm).toBe(100);
    expect(POOL_PRESETS.find((p) => p.id === "h3-turbo")!.min_sm).toBe(89);
    expect(POOL_PRESETS.find((p) => p.id === "h3-family")!.min_sm).toBe(100);
    expect(poolGpuNeed({ models: [], config: undefined })).toBeNull();
  });
  it("a cluster pool whose GPU types cannot run its models does not launch", () => {
    const ok = normalizeSpec({ ...defaultSpec("g"), control_plane: "direct", pools: [presetPool("fasth3-v2-nvfp4")] });
    expect(poolLaunchIssues(ok)).toEqual([]);
    const bad = normalizeSpec({ ...defaultSpec("g"), control_plane: "direct", pools: [{ ...presetPool("fasth3-v2-nvfp4")!, gpu_types: ["NVIDIA RTX PRO 6000 Blackwell Server Edition", "NVIDIA H200"] }] });
    const issues = poolLaunchIssues(bad);
    expect(issues.map((i) => i.path)).toEqual([["pools", 0, "gpu_types", 1]]);
    expect(issues[0]!.message).toMatch(/NVIDIA H200 is sm_90; it needs sm_100/);
  });
});
