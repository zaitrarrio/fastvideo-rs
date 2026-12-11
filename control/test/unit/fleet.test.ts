// GET /api/v1/fleet: pods joined with their engines' /fv/v1/status (best-effort).
import { afterEach, describe, expect, it } from "vitest";
import { mintApiToken } from "../../src/auth";
import type { Env } from "../../src/env";
import { _app } from "../../src/index";
import { d1 } from "./d1shim";
import { b64, randomBytes } from "../../src/crypto";
import { defaultSpec, normalizeSpec, presetPool } from "../../src/cluster/spec";
import { insertCluster, newSecrets } from "../../src/cluster/store";

const realFetch = globalThis.fetch;
afterEach(() => {
  globalThis.fetch = realFetch;
});
const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });

const mkEnv = () =>
  ({
    DB: d1(),
    CONTROL_KEK: "k".repeat(32),
    SESSION_SECRET: "s".repeat(40),
  }) as unknown as Env;

const ENGINE_STATUS = {
  pools: [
    {
      id: "h3-turbo",
      kind: "pod",
      state: "ready", // fv-serve status.rs State, snake_case
      models: ["fasth3"],
      queued: 2,
      running: 1,
      versions: [{ sha: "abc123", channel: "stable", workers: 1 }],
      mixed_versions: false,
    },
  ],
};

describe("GET /api/v1/fleet", () => {
  it("joins pods with engine status; engine:null when unreachable", async () => {
    const env = mkEnv();
    const run = (sql: string, ...a: unknown[]) => env.DB.prepare(sql).bind(...a).run();
    await run(
      "INSERT INTO pods (pod_id, name, owner, cluster_id, desired_status, cost_per_hr, gpu, gpu_count, gpu_util, gpu_mem, jobs_running, jobs_queued, health, build_sha, uptime_s, first_seen, last_seen) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
      "pod-up-1",
      "fv-h3-turbo-1",
      "cluster:alpha",
      "c_a",
      "RUNNING",
      1.5,
      "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
      1,
      80,
      50,
      1,
      2,
      "ready",
      "abc123",
      3600,
      0,
      0
    );
    await run(
      "INSERT INTO pods (pod_id, name, owner, cluster_id, desired_status, cost_per_hr, gpu, gpu_count, first_seen, last_seen) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
      "pod-down-1",
      "fv-h3-turbo-2",
      "cluster:alpha",
      "c_a",
      "RUNNING",
      1.5,
      "NVIDIA RTX A6000",
      1,
      0,
      0
    );
    // Engine reachable for pod-up-1 only.
    globalThis.fetch = (async (url: any) => {
      if (String(url).includes("pod-up-1") && String(url).endsWith("/fv/v1/status")) return json(ENGINE_STATUS);
      throw new Error("unreachable");
    }) as any;

    const read = { authorization: `Bearer ${(await mintApiToken(env, "r", "read", "test")).token}` };
    const r = await _app.fetch(
      new Request("https://ctl.test/api/v1/fleet", { headers: read }),
      env,
      { waitUntil() {}, passThroughOnException() {} } as any
    );
    expect(r.status).toBe(200);
    const j: any = await r.json();

    expect(j.summary.workers).toBe(2);
    expect(j.summary.workers_with_engine).toBe(1);
    expect(j.summary.gpus).toBe(2);
    expect(j.summary.cost_per_hr).toBe(3);
    expect(j.summary.queued).toBe(2);
    expect(j.summary.running).toBe(1);

    const up = j.workers.find((w: any) => w.pod_id === "pod-up-1");
    expect(up.vram_total_gb).toBe(96);
    expect(up.engine.pools[0].id).toBe("h3-turbo");
    expect(up.engine.queued).toBe(2);

    const down = j.workers.find((w: any) => w.pod_id === "pod-down-1");
    expect(down.engine).toBeNull();
    expect(down.vram_total_gb).toBe(48);

    expect(j.pools).toHaveLength(1);
    expect(j.pools[0].id).toBe("h3-turbo");
    expect(j.pools[0].workers).toEqual(["pod-up-1"]);
  });

  it("a pool's state is a non-ready worker's, whatever order the engines answer in", async () => {
    const env = mkEnv();
    const run = (sql: string, ...a: unknown[]) => env.DB.prepare(sql).bind(...a).run();
    for (const id of ["pod-a-1", "pod-b-1"])
      await run("INSERT INTO pods (pod_id, name, owner, cluster_id, desired_status, gpu, gpu_count, first_seen, last_seen) VALUES (?, ?, 'o', 'c_a', 'RUNNING', 'NVIDIA H100', 1, 0, 0)", id, `fv-${id}`);
    const status = (state: string) => ({ pools: [{ ...ENGINE_STATUS.pools[0], state }] });
    globalThis.fetch = (async (url: any) => {
      if (String(url).includes("pod-a-1")) return json(status("loading"));
      if (String(url).includes("pod-b-1")) return json(status("ready"));
      throw new Error("unreachable");
    }) as any;
    const read = { authorization: `Bearer ${(await mintApiToken(env, "r", "read", "test")).token}` };
    const r = await _app.fetch(new Request("https://ctl.test/api/v1/fleet", { headers: read }), env, { waitUntil() {}, passThroughOnException() {} } as any);
    const j: any = await r.json();
    expect(j.pools).toHaveLength(1);
    expect(j.pools[0].workers.sort()).toEqual(["pod-a-1", "pod-b-1"]);
    expect(j.pools[0].state).toBe("loading");
  });

  it("probes carry the pod's cluster internal token (edge fronts and keys-mode workers refuse them without it)", async () => {
    const env = { ...mkEnv(), CONTROL_KEK: b64(randomBytes(32)) } as unknown as Env;
    const spec = normalizeSpec({ ...defaultSpec("tok"), control_plane: "direct", pools: [presetPool("h3-turbo")] });
    const { s: secrets, ingestHash } = await newSecrets();
    const cl = await insertCluster(env, spec, { images: {}, workers: {} }, secrets, ingestHash, "owner", "controller", "running", null);
    const run = (sql: string, ...a: unknown[]) => env.DB.prepare(sql).bind(...a).run();
    await run("INSERT INTO pods (pod_id, name, owner, cluster_id, desired_status, gpu, gpu_count, first_seen, last_seen) VALUES ('pod-t-1', 'fv-t', 'o', ?, 'RUNNING', 'NVIDIA H100', 1, 0, 0)", cl.id);
    await run("INSERT INTO pods (pod_id, name, owner, cluster_id, desired_status, gpu, gpu_count, first_seen, last_seen) VALUES ('pod-x-1', 'fv-x', 'o', NULL, 'RUNNING', 'NVIDIA H100', 1, 0, 0)");
    const seen = new Map<string, string | null>();
    globalThis.fetch = (async (url: any, init?: RequestInit) => {
      const h = new Headers(init?.headers);
      seen.set(String(url).replace(/^https?:\/\/([^-/]+-[^-/]+-[^-/.]+).*?(\/fv\/.*)$/, "$1 $2"), h.get("x-fv-internal-token"));
      const p = String(url);
      if (p.endsWith("/fv/v1/status")) return json(ENGINE_STATUS);
      if (p.includes("/fv/v1/jobs")) return json({ object: "list", data: [] });
      if (p.endsWith("/fv/v1/capabilities")) return json({ models: [] });
      return json({});
    }) as any;
    const read = { authorization: `Bearer ${(await mintApiToken(env, "r", "read", "test")).token}` };
    const ctx = { waitUntil() {}, passThroughOnException() {} } as any;
    for (const path of ["/api/v1/fleet", "/api/v1/jobs?limit=500", "/api/v1/models"]) expect((await _app.fetch(new Request(`https://ctl.test${path}`, { headers: read }), env, ctx)).status, path).toBe(200);
    const tokens = (pod: string) => [...seen].filter(([k]) => k.includes(pod)).map(([k, v]) => [k.split(" ").pop(), v]);
    expect(tokens("pod-t-1").length).toBeGreaterThanOrEqual(3);
    for (const [path, t] of tokens("pod-t-1")) expect(t, path).toBe(secrets.internal_token);
    for (const [path, t] of tokens("pod-x-1")) expect(t, path).toBeNull();
    // fv-serve clamps the native list to 100.
    expect([...seen.keys()].some((k) => k.includes("pod-t-1") && k.includes("limit=100"))).toBe(true);
  });

  it("requires auth", async () => {
    const env = mkEnv();
    const r = await _app.fetch(new Request("https://ctl.test/api/v1/fleet"), env, {
      waitUntil() {},
      passThroughOnException() {},
    } as any);
    expect(r.status).toBe(401);
  });
});
