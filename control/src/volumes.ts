// The weight trees on each weights network volume fv-control may mount
// (under <volume>/weights; a serverless worker sees them at
// /runpod-volume/weights). A static list, not a live listing: fv-control
// cannot read a volume without a pod. The source is scripts/gpu/volumes.sh
// FV_EU_VOLUME_TREES (what r2-fill-volume.sh wrote and compared on
// 2026-10-13) and docs/ops/runpod-volumes.md §1; the EU_TREES region below
// is generated from it by control/gen-configs.mjs (`--check` in CI;
// test/unit/serverless-presets.test.ts compares them too). A new tree on the
// volume (CLAUDE.md: add-only) goes into volumes.sh, then `node gen-configs.mjs`.
import { REGIONS } from "./cluster/regions";

/** fv-weights-h3-ltx-500 (owner decision 2026-10-13: 500 GB, H3 + LTX only; everything else from R2). Full tree
 * names: a nested tree (h3-base/text_encoder_fp8) is on the volume only when it is listed itself. */
// BEGIN GENERATED from scripts/gpu/volumes.sh FV_EU_VOLUME_TREES by control/gen-configs.mjs; do not edit
export const EU_TREES = [
  "h3-base",
  "h3-base/text_encoder_fp8",
  "h3-base/transformer_prequant_4step-vsa_mxfp8",
  "h3-base/transformer_prequant_sol-h3_mxfp8",
  "FastH3-4-step-Preview-v1-LoRA",
  "h3-ref2va",
  "ltx25",
  "ltx25-dev",
  "ltx25-ic-lora-ingredients",
  "upscaler",
  "h3-to-ltx",
  "auxiliary/tae",
  "auxiliary/lpips",
  "fasth3-4step-vsa-nvfp4",
  "fasth3-v2-nvfp4",
  "fasth3-trim-8step",
  "vdn-h3-stage-b-2000",
  "vdn-h3-dmd-250-turbo",
  "h3-turbo-loras/larry",
  "h3-turbo-loras/lightx2v",
  "h3-turbo-loras/lightx2v-v0.1",
  "fasth3-trim-8step-nvfp4",
  "h3-8step",
  "ltx25-int8",
  "ltx25-int4",
  "fasth3-omni-8step-v1",
  "fasth3-trim-8step-fp8",
  "fasth3-qad-v2",
  "fasth3-omni-fp8",
  "fasth3-omni-nvfp4-qad",
] as const;
// END GENERATED

/** Volume id → the weight trees on it (paths under weights/). */
export const VOLUME_TREES: Record<string, readonly string[]> = {
  [REGIONS.eu.volume]: EU_TREES,
};
/** Where VOLUME_TREES comes from (shown with a missing-tree error). */
export const VOLUME_TREES_SOURCE = "docs/ops/runpod-volumes.md §1 and scripts/gpu/volumes.sh FV_EU_VOLUME_TREES";

/** Whether a tree path is on a volume holding `have`: listed itself, or a parent directory of listed trees
 * (`auxiliary` for auxiliary/tae and auxiliary/lpips). A nested tree is never implied by its parent. */
export function treeOnVolume(have: readonly string[], tree: string): boolean {
  return have.includes(tree) || have.some((h) => h.startsWith(tree + "/"));
}

/** The trees of `trees` a volume does not have (full-path match, treeOnVolume); null when fv-control has no list for the volume. */
export function missingTrees(volume: string, trees: string[]): string[] | null {
  const have = VOLUME_TREES[volume];
  if (!have) return null;
  return trees.filter((t) => !treeOnVolume(have, t));
}
