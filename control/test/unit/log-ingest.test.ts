// POST /ingest/v1/logs (logs.ts ingest): the pod a shipper names (fv-serve log_ship.rs sends FV_LOG_SHIP_POD as `pod`).
import { describe, expect, it } from "vitest";
import { sha256Hex } from "../../src/crypto";
import type { Env } from "../../src/env";
import { ingest } from "../../src/logs";
import { d1 } from "./d1shim";

const mkEnv = () =>
  ({ DB: d1(), LOGS: { put: async () => undefined }, CLUSTER_OPS: { idFromName: (n: string) => n, get: () => ({ fetch: async () => new Response("{}") }) }, CONTROL_KEK: "k".repeat(32), SESSION_SECRET: "s".repeat(40) }) as unknown as Env;

async function setup(pods: string[]) {
  const env = mkEnv();
  const run = (sql: string, ...a: unknown[]) => env.DB.prepare(sql).bind(...a).run();
  await run("INSERT INTO clusters (id, name, spec, ingest_hash, created_at, updated_at, created_by) VALUES ('c_a', 'a', '{}', ?, 0, 0, 't')", await sha256Hex("fvi_tok"));
  for (const p of pods) await run("INSERT INTO cluster_pods (pod_id, cluster_id, role, created_at) VALUES (?, 'c_a', 'worker', 0)", p);
  return env;
}
const post = (pod: string) =>
  new Request("https://ctl.test/ingest/v1/logs", {
    method: "POST",
    headers: { authorization: "Bearer fvi_tok", "content-type": "application/json" },
    body: JSON.stringify({ pod, lines: [{ ts: "2026-12-11T00:00:00Z", level: "info", target: "fv", fields: { message: "hi" } }] }),
  });

describe("log ingest pod ids", () => {
  it("takes a Runpod pod id and a GMI / Brev pod key (providers.ts podKey), as FV_LOG_SHIP_POD sets them", async () => {
    for (const pod of ["abc123xyz", "gmi:fv-h3-turbo-1", "brev:fv-ltx.2"]) {
      const env = await setup([pod]);
      expect((await ingest(env, post(pod))).accepted, pod).toBe(1);
    }
  });
  it("refuses a malformed pod, and a pod outside the cluster", async () => {
    const env = await setup(["gmi:fv-a"]);
    await expect(ingest(env, post("gmi:../x y"))).rejects.toMatchObject({ status: 400 });
    await expect(ingest(env, post("gmi:fv-b"))).rejects.toMatchObject({ status: 403 });
  });
});
