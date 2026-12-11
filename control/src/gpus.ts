// GPU memory per Runpod GPU type id (GB, as Runpod's gpuTypes.memoryInGb
// reports it), for checks that must not wait on Runpod: a serverless preset's
// least GPU memory (presets.ts min_vram_gb) against the GPU types an endpoint
// may run on. test/unit/serverless-presets.test.ts checks every id in
// RUNPOD_GPU_TYPES has a value here.
import type { RUNPOD_GPU_TYPES } from "./enums";

export const GPU_MEMORY_GB: Record<(typeof RUNPOD_GPU_TYPES)[number], number> = {
  "AMD Instinct MI300X OAM": 192,
  "NVIDIA A100 80GB PCIe": 80,
  "NVIDIA A100-SXM4-40GB": 40,
  "NVIDIA A100-SXM4-80GB": 80,
  "NVIDIA A40": 48,
  "NVIDIA B200": 180,
  "NVIDIA B300 SXM6 AC": 288,
  "NVIDIA B300 SXM6 AC MIG 1g.34gb": 34,
  "NVIDIA GeForce RTX 3070": 8,
  "NVIDIA GeForce RTX 3080": 10,
  "NVIDIA GeForce RTX 3080 Ti": 12,
  "NVIDIA GeForce RTX 3090": 24,
  "NVIDIA GeForce RTX 3090 Ti": 24,
  "NVIDIA GeForce RTX 4070 Ti": 12,
  "NVIDIA GeForce RTX 4080": 16,
  "NVIDIA GeForce RTX 4080 SUPER": 16,
  "NVIDIA GeForce RTX 4090": 24,
  "NVIDIA GeForce RTX 5080": 16,
  "NVIDIA GeForce RTX 5090": 32,
  "NVIDIA H100 80GB HBM3": 80,
  "NVIDIA H100 NVL": 94,
  "NVIDIA H100 PCIe": 80,
  "NVIDIA H200": 141,
  "NVIDIA H200 NVL": 143,
  "NVIDIA L4": 24,
  "NVIDIA L40": 48,
  "NVIDIA L40S": 48,
  "NVIDIA RTX 2000 Ada Generation": 16,
  "NVIDIA RTX 4000 Ada Generation": 20,
  "NVIDIA RTX 4000 SFF Ada Generation": 20,
  "NVIDIA RTX 5000 Ada Generation": 32,
  "NVIDIA RTX 6000 Ada Generation": 48,
  "NVIDIA RTX A2000": 6,
  "NVIDIA RTX A4000": 16,
  "NVIDIA RTX A4500": 20,
  "NVIDIA RTX A5000": 24,
  "NVIDIA RTX A6000": 48,
  "NVIDIA RTX PRO 4000 Blackwell": 24,
  "NVIDIA RTX PRO 4500 Blackwell": 32,
  "NVIDIA RTX PRO 5000 Blackwell": 48,
  "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition": 96,
  "NVIDIA RTX PRO 6000 Blackwell Server Edition": 96,
  "NVIDIA RTX PRO 6000 Blackwell Workstation Edition": 96,
  "Tesla V100-PCIE-16GB": 16,
  "Tesla V100-SXM2-16GB": 16,
};

/** A GPU type's memory (GB), or null when fv-control does not know the type. */
export const gpuMemoryGb = (id: string): number | null => (GPU_MEMORY_GB as Record<string, number>)[id] ?? null;

/** Compute capability per Runpod GPU type id (major * 10 + minor, as families/*.toml gpu.min_sm writes it); 0 for a
 * GPU the CUDA engine cannot run (AMD). test/unit/gpus.test.ts checks every id in RUNPOD_GPU_TYPES has a value. */
export const GPU_SM: Record<(typeof RUNPOD_GPU_TYPES)[number], number> = {
  "AMD Instinct MI300X OAM": 0,
  "NVIDIA A100 80GB PCIe": 80,
  "NVIDIA A100-SXM4-40GB": 80,
  "NVIDIA A100-SXM4-80GB": 80,
  "NVIDIA A40": 86,
  "NVIDIA B200": 100,
  "NVIDIA B300 SXM6 AC": 103,
  "NVIDIA B300 SXM6 AC MIG 1g.34gb": 103,
  "NVIDIA GeForce RTX 3070": 86,
  "NVIDIA GeForce RTX 3080": 86,
  "NVIDIA GeForce RTX 3080 Ti": 86,
  "NVIDIA GeForce RTX 3090": 86,
  "NVIDIA GeForce RTX 3090 Ti": 86,
  "NVIDIA GeForce RTX 4070 Ti": 89,
  "NVIDIA GeForce RTX 4080": 89,
  "NVIDIA GeForce RTX 4080 SUPER": 89,
  "NVIDIA GeForce RTX 4090": 89,
  "NVIDIA GeForce RTX 5080": 120,
  "NVIDIA GeForce RTX 5090": 120,
  "NVIDIA H100 80GB HBM3": 90,
  "NVIDIA H100 NVL": 90,
  "NVIDIA H100 PCIe": 90,
  "NVIDIA H200": 90,
  "NVIDIA H200 NVL": 90,
  "NVIDIA L4": 89,
  "NVIDIA L40": 89,
  "NVIDIA L40S": 89,
  "NVIDIA RTX 2000 Ada Generation": 89,
  "NVIDIA RTX 4000 Ada Generation": 89,
  "NVIDIA RTX 4000 SFF Ada Generation": 89,
  "NVIDIA RTX 5000 Ada Generation": 89,
  "NVIDIA RTX 6000 Ada Generation": 89,
  "NVIDIA RTX A2000": 86,
  "NVIDIA RTX A4000": 86,
  "NVIDIA RTX A4500": 86,
  "NVIDIA RTX A5000": 86,
  "NVIDIA RTX A6000": 86,
  "NVIDIA RTX PRO 4000 Blackwell": 120,
  "NVIDIA RTX PRO 4500 Blackwell": 120,
  "NVIDIA RTX PRO 5000 Blackwell": 120,
  "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition": 120,
  "NVIDIA RTX PRO 6000 Blackwell Server Edition": 120,
  "NVIDIA RTX PRO 6000 Blackwell Workstation Edition": 120,
  "Tesla V100-PCIE-16GB": 70,
  "Tesla V100-SXM2-16GB": 70,
};
/** A GPU type's compute capability (major * 10 + minor), or null when fv-control does not know the type. */
export const gpuSm = (id: string): number | null => (GPU_SM as Record<string, number>)[id] ?? null;

/** What a set of models needs from a GPU: memory (GB) and compute capability (major * 10 + minor). */
export interface GpuNeed {
  vram_gb: number;
  sm: number;
}
/** The compute capability a variant's `gpu` table needs: its `min_sm`, raised by its `needs` the way the engine's
 * startup check does (crates/fastvideo-engine-service/src/device.rs Requirements::min_sm: nvfp4 sm100, fp8 sm89,
 * else sm80, the bf16 tensor cores and attention kernels). */
export function smFor(gpu: { min_sm: number; needs: readonly string[] }): number {
  const implied = gpu.needs.includes("nvfp4") ? 100 : gpu.needs.includes("fp8") ? 89 : 80;
  return Math.max(gpu.min_sm, implied);
}
const smLabel = (sm: number) => `sm_${sm}`;
/** Why GPU type `id` cannot run what `need` describes, or null when it can (or fv-control does not know the type:
 * Runpod's catalog grows faster than these tables, and an unknown type is not refused). */
export function gpuShortfall(id: string, need: GpuNeed): string | null {
  const gb = gpuMemoryGb(id);
  const sm = gpuSm(id);
  if (sm === 0) return `${id} is not an NVIDIA GPU (the engine is CUDA)`;
  if (gb !== null && gb < need.vram_gb) return `${id} has ${gb} GB; it needs at least ${need.vram_gb} GB`;
  if (sm !== null && sm < need.sm) return `${id} is ${smLabel(sm)}; it needs ${smLabel(need.sm)} or newer${need.sm >= 100 ? " (NVFP4 tensor cores)" : need.sm >= 89 ? " (FP8 tensor cores)" : ""}`;
  return null;
}
/** The GPU types fv-control knows that meet `need` (memory and compute capability), in GPU_MEMORY_GB's order. */
export const gpusFor = (need: GpuNeed): string[] => (Object.keys(GPU_MEMORY_GB) as string[]).filter((id) => gpuShortfall(id, need) === null);
