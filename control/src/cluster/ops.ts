// Cluster primitives (each one short enough for one Durable Object alarm):
// create / patch / delete workers, the admin token, the price and balance
// guards, the edge's views and the worker probes. (The gateway pod is
// retired: docs/serve/edge-control-plane.md §9 stage 4.)
import { randomToken, sha256Hex } from "../crypto";
import { defaults, type Env } from "../env";
import { resolvePlain } from "../envvars";
import { LaunchSchemaError } from "../launch";
import { cpuPrice, runpod } from "../runpod";
import { fetchWithTimeout, HttpError, now } from "../util";
import {
  canonical,
  isDirect,
  workerCreatePayload,
  clusterGuards,
  poolDataCenters,
  workerPlacements,
  workerSystemEnv,
  type ClusterSecrets,
  type EdgeCfg,
  type EnvCtx,
  type PodRec,
} from "./payloads";
import { isEdge, REGIONS, type ClusterSpec, type PoolSpec } from "./spec";
import { isStandalone, podUpdate, recordPod, saveSecrets, saveState, secretsOf, type Cluster } from "./store";
import type { OtherProviderId } from "../enums";
import { gmiDefaultIdc } from "../gmi";
import { claimWarm, holdFailed, restartWarm, unclaimWarm } from "../brev-park";
import { ensureTunnel, podTunnel, releaseTunnels, tunnelSettings, type PodTunnelGrant } from "../tunnels";
import { brevNoStopNote, brevRun, budgetCheck, budgetLine, createFailure, isOtherPod, isOtherPool, launchTrees, podBaseUrl, podKey, poolDph, poolProvider, providerEnv, providerImpl, providerIssues, releaseOtherPod, weightsPlan, type BudgetCheck } from "../providers";

export type Logf = (msg: string) => void;

const stamp = () => new Date().toISOString().replace(/[-:T]/g, "").slice(4, 14); // MMDDHHMMSS

export function ingestUrl(env: Env): string | undefined {
  return env.PUBLIC_URL ? `${env.PUBLIC_URL.replace(/\/$/, "")}/ingest/v1/logs` : undefined;
}
/** The edge Worker of control_plane = edge clusters (fv-control's EDGE_* settings); undefined when they are not set. */
export function edgeCfg(env: Env): EdgeCfg | undefined {
  if (!env.EDGE_URL || !env.EDGE_INTERNAL_TOKEN || !env.EDGE_ADMIN_TOKEN) return undefined;
  return { url: env.EDGE_URL.replace(/\/$/, ""), internal_token: env.EDGE_INTERNAL_TOKEN, admin_token: env.EDGE_ADMIN_TOKEN, d1_database_id: env.EDGE_D1_DATABASE_ID || undefined, outputs_bucket: env.EDGE_OUTPUTS_BUCKET || undefined };
}
export function requireEdge(env: Env): EdgeCfg {
  const e = edgeCfg(env);
  if (!e) throw new HttpError(409, "control_plane = edge: fv-control has no edge (EDGE_URL, EDGE_INTERNAL_TOKEN and EDGE_ADMIN_TOKEN)");
  return e;
}
export async function envCtx(env: Env, c: Cluster, secrets?: ClusterSecrets): Promise<EnvCtx> {
  return {
    edge: isEdge(c.spec) ? edgeCfg(env) : undefined,
    spec: c.spec,
    state: c.state,
    secrets: secrets ?? (await secretsOf(env, c)),
    deadlineMs: c.deadline ?? now(),
    runpodApiKey: env.RUNPOD_API_KEY,
    ingestUrl: ingestUrl(env),
    backstop: isStandalone(c) && !isEdge(c.spec),
    env,
  };
}
/** The Runpod pod name: fv-ctl-<cluster>-<pool>-<stamp>, or fv-pod-<name>-<stamp> for a standalone pod. */
export const runpodName = (c: Cluster, poolId: string) => (isStandalone(c) ? `fv-pod-${c.name}-${stamp()}` : `fv-ctl-${c.name}-${poolId}-${stamp()}`);
const poolOf = (c: Cluster, id: string): PoolSpec => {
  const p = c.spec.pools.find((x) => x.id === id);
  if (!p) throw new HttpError(404, `no pool ${id} in ${c.name}`);
  return p;
};

/** The full env a worker gets (system < account < cluster < pool < pod) and its hash. */
export async function desiredEnv(env: Env, c: Cluster, ctx: EnvCtx, _role: "worker", rec: { pod?: string; pool?: string; image: string }) {
  const system = workerSystemEnv(ctx, poolOf(c, rec.pool!), rec.image);
  const full = await resolvePlain(env, c.id, rec.pod ?? null, system, rec.pool ?? null);
  return { system, full, hash: (await sha256Hex(canonical(full))).slice(0, 16) };
}

// ---------------- price and balance guards
export interface Projection {
  ok: boolean;
  reasons: string[];
  balance: number;
  account_spend_per_hr: number;
  cluster_dph: number;
  hours: number;
  projected_balance: number;
  floor: number;
  pods: { role: string; pool?: string; what: string; dph: number | null }[];
  /** Runpod's balance and floor apply (a pool runs on Runpod, or the spec has no GMI / Brev pool). False: balance,
   * account_spend_per_hr, projected_balance and floor are not Runpod's (zeros): the budgets are the check. */
  runpod: boolean;
  /** GMI / Brev: each provider's monthly budget check (providers.ts budgetCheck), with its line. */
  budgets: (BudgetCheck & { line: string })[];
}
/** The projection's money lines for the operation log: Runpod's balance and floor when they apply, then each GMI /
 * Brev budget (a Brev-only launch printed "balance $0.00 … (floor $8)" before). */
export function projectionLines(p: Projection): string[] {
  return [
    ...(p.runpod ? [`balance $${p.balance.toFixed(2)}, account $${p.account_spend_per_hr.toFixed(2)}/hr, cluster ~$${p.cluster_dph.toFixed(2)}/hr; projected $${p.projected_balance.toFixed(2)} at the deadline (floor $${p.floor})`] : []),
    ...p.budgets.map((b) => b.line),
  ];
}
/** Price check before a start (or an extend / scale-up): the cluster's $/hr, and the balance at the deadline with the whole account's burn. */
export async function projectSpend(env: Env, spec: ClusterSpec, opts: { hours: number; extraOnly?: { pool: string; count: number }; runningDph?: number }): Promise<Projection> {
  // Runpod's balance only matters when a pool runs there (GMI / Brev pools: their budgets below).
  const onRunpod = spec.pools.some((p) => !isOtherPool(p) && (!opts.extraOnly || opts.extraOnly.pool === p.id));
  const useRunpod = onRunpod || !spec.pools.some(isOtherPool);
  const acct = useRunpod ? await runpod.account(env) : { balance: 0, spendPerHr: 0 };
  const pods: Projection["pods"] = [];
  const reasons: string[] = [];
  const otherDph: Partial<Record<OtherProviderId, number>> = {};
  const priceCache = new Map<string, number | null>();
  const gpuPrice = async (g: string) => {
    if (!priceCache.has(g)) priceCache.set(g, (await runpod.gpuPrice(env, g).catch(() => ({ price: null }))).price);
    return priceCache.get(g)!;
  };
  for (const p of spec.pools) {
    const n = opts.extraOnly ? (opts.extraOnly.pool === p.id ? opts.extraOnly.count : 0) : p.count;
    for (let i = 0; i < n; i++) {
      if (isOtherPool(p)) {
        const prov = poolProvider(p) as OtherProviderId;
        const { dph, known } = await poolDph(env, p, spec.max_gpu_dph);
        if (known && dph > spec.max_gpu_dph) reasons.push(`${p.id}: ${p.provider_gpu} on ${prov} costs $${dph}/hr, above max_gpu_dph $${spec.max_gpu_dph}`);
        pods.push({ role: "worker", pool: p.id, what: `${prov}:${p.provider_gpu}`, dph: known ? dph : null });
        otherDph[prov] = (otherDph[prov] ?? 0) + dph;
        continue;
      }
      if (p.compute === "CPU") {
        const f = p.cpu_flavors?.[0] || "cpu3c";
        pods.push({ role: "worker", pool: p.id, what: `cpu:${f}`, dph: cpuPrice(f, p.vcpu ?? 2) });
      } else {
        // The most expensive GPU the pool may land on (the create order tries cheaper regions first, but plan for the worst).
        const regions = p.regions?.length ? p.regions : spec.regions;
        const gpus = p.gpu_types?.length ? p.gpu_types : regions.flatMap((r) => REGIONS[r]!.gpus);
        let worst: number | null = null;
        for (const g of gpus) {
          const pr = await gpuPrice(g);
          if (pr !== null && pr <= spec.max_gpu_dph) worst = Math.max(worst ?? 0, pr);
        }
        pods.push({ role: "worker", pool: p.id, what: gpus[0] || "gpu", dph: worst ?? spec.max_gpu_dph });
      }
    }
  }
  const cluster_dph = pods.reduce((s, p) => s + (p.dph ?? 0), 0);
  // GMI / Brev: no balance API, so the provider's monthly budget (providers.ts budgetCheck).
  const budgets: Projection["budgets"] = [];
  for (const [prov, add] of Object.entries(otherDph) as [OtherProviderId, number][]) {
    const b = await budgetCheck(env, prov, add, opts.hours);
    reasons.push(...b.reasons);
    budgets.push({ ...b, line: budgetLine(b) });
  }
  const rpDph = cluster_dph - Object.values(otherDph).reduce((s, x) => s + (x ?? 0), 0);
  // The account's burn includes this cluster's running pods (runningDph) when it replans a running cluster.
  const burn = Math.max(0, acct.spendPerHr - (opts.runningDph ?? 0)) + rpDph;
  const projected = acct.balance - burn * opts.hours;
  const floor = Math.max(spec.balance_floor, defaults.balanceFloor(env));
  if (useRunpod) {
    if (!opts.extraOnly && acct.balance < spec.min_start) reasons.push(`balance $${acct.balance.toFixed(2)} is below the start minimum $${spec.min_start}`);
    if (projected < floor)
      reasons.push(`at $${burn.toFixed(2)}/hr (account $${acct.spendPerHr.toFixed(2)} + cluster $${rpDph.toFixed(2)}) the balance would be $${projected.toFixed(2)} after ${opts.hours.toFixed(2)} h, below the floor $${floor}`);
  }
  return { ok: reasons.length === 0, reasons, balance: acct.balance, account_spend_per_hr: acct.spendPerHr, cluster_dph, hours: opts.hours, projected_balance: projected, floor, pods, runpod: useRunpod, budgets };
}

// ---------------- create / patch / delete
/** One worker for a pool into `slot` (workers | rolling); null when no stock anywhere. */
export async function createWorker(env: Env, c: Cluster, poolId: string, image: string, slot: "workers" | "rolling", log: Logf): Promise<PodRec | null> {
  const pool = poolOf(c, poolId);
  if (isOtherPool(pool)) return createOtherWorker(env, c, pool, image, slot, log);
  const ctx = await envCtx(env, c);
  const { full, hash } = await desiredEnv(env, c, ctx, "worker", { pool: poolId, image });
  for (const pl of workerPlacements(c.spec, pool, env)) {
    // The pod's Launch is checked against fv-deploy's schema (src/launch.ts): one that fails it (a stored spec the
    // op's preflight, assertPoolLaunches, did not see) creates nothing and ends this pool's create like no stock,
    // with the schema's reason in the log, instead of an exception inside the operation.
    let payload: ReturnType<typeof workerCreatePayload>;
    try {
      payload = workerCreatePayload(runpodName(c, poolId), image, pool, pl, full, clusterGuards(c.spec));
    } catch (e) {
      if (!(e instanceof LaunchSchemaError)) throw e;
      log(`${poolId}: no pod: ${e.message}`);
      return null;
    }
    let r: any;
    try {
      r = await runpod.create(env, payload);
    } catch (e) {
      log(`${poolId}: no ${pl.gpu || pl.cpu} in ${pl.dc || "any DC"}: ${(e as Error).message.slice(0, 160)}`);
      continue;
    }
    if (!r?.id) {
      log(`${poolId}: create returned no id`);
      continue;
    }
    const dph = Number(r.cost ?? 0);
    const rec: PodRec = { pod: r.id, pool: poolId, gpu: pl.gpu, cpu: pl.cpu, dc: pl.dc || r.dataCenterId || undefined, dph, created: Math.floor(now() / 1000), image, url: defaults.podUrl(env, r.id) };
    const cap = pool.compute === "CPU" ? 1.0 : c.spec.max_gpu_dph;
    if (dph > cap) {
      log(`${poolId}: ${r.id} costs $${dph}/hr > $${cap}: deleting`);
      await runpod.remove(env, r.id).catch(() => {});
      continue;
    }
    const target = slot === "rolling" ? (c.state.rolling ||= {}) : c.state.workers;
    (target[poolId] ||= []).push(rec);
    await saveState(env, c);
    await recordPod(env, c, rec, "worker", slot, hash);
    log(`${poolId}: pod ${rec.pod} on ${pl.gpu || `cpu:${pl.cpu}`} in ${rec.dc || "?"} at $${dph}/hr`);
    return rec;
  }
  log(`${poolId}: no stock in [${(poolDataCenters(c.spec, pool, env) ?? (pool.regions?.length ? pool.regions : c.spec.regions)).join(" ")}]`);
  return null;
}

/** The log prefix of a GMI / Brev create the provider failed with an error of its own (not stock). */
export const PROVIDER_ERROR = "PROVIDER ERROR:";
/** A GMI / Brev worker (providers.ts): its provider's GPU product, the provider env and start command, the price cap; null when it could not be made. */
async function createOtherWorker(env: Env, c: Cluster, pool: PoolSpec, image: string, slot: "workers" | "rolling", log: Logf): Promise<PodRec | null> {
  const prov = poolProvider(pool) as OtherProviderId;
  const impl = providerImpl(prov);
  const where = `${prov}${pool.provider_region ? `/${pool.provider_region}` : ""}`;
  const problems = providerIssues(env, { pools: [pool] });
  if (problems.length) {
    log(`${pool.id}: no ${pool.provider_gpu} in ${where}: ${problems.map((x) => x.message).join("; ")}`);
    return null;
  }
  // Owner decision 2026-10-13: a Brev type that cannot be stopped is launched like any other (its stop fails, so a
  // stop deletes it: owner rule 2026-10-13): said in the log.
  const nostop = prov === "brev" ? await brevNoStopNote(env, pool.provider_gpu!) : null;
  if (nostop) log(`${pool.id}: WARNING: ${nostop}`);
  const ctx = await envCtx(env, c);
  const plan = weightsPlan(pool, env);
  // NVIDIA Brev keep-on-stop (brev-park.ts): a parked or held instance of this type is restarted (it keeps its first
  // name, so its pod key) before a new VM is created: the one holding most of the trees first (fetched from r2 or the
  // Hub alike: same revisions); the missing ones download.
  // A pool that sets its disk (container_disk_gb) reuses only an instance with at least that disk.
  const warm = prov === "brev" ? await claimWarm(env, pool.provider_gpu!, launchTrees(plan, env), { minDiskGb: pool.container_disk_gb }) : null;
  const name = warm ? warm.row.name : runpodName(c, pool.id);
  const key = podKey(prov, name);
  const { full, hash } = await desiredEnv(env, c, ctx, "worker", { pod: key, pool: pool.id, image });
  const unclaim = async () => {
    if (warm) await unclaimWarm(env, warm.row);
  };
  const reportToken = ctx.secrets.ingest_token;
  if (!reportToken) {
    await unclaim();
    log(`${pool.id}: no ${pool.provider_gpu} in ${where}: the cluster has no ingest token (its pods report their URL with it)`);
    return null;
  }
  const { dph, known } = await poolDph(env, pool, c.spec.max_gpu_dph);
  if (known && dph > c.spec.max_gpu_dph) {
    await unclaim();
    log(`${pool.id}: no ${pool.provider_gpu} in ${where}: $${dph}/hr > max_gpu_dph $${c.spec.max_gpu_dph}`);
    return null;
  }
  const pe = providerEnv(env, full, { provider: prov, key, name, deadlineMs: c.deadline ?? now() + c.spec.cap_s * 1000, reportToken, weights: plan, scriptsRef: c.spec.image.sha || "main" });
  if (pe.dropped.length) log(`${pool.id}: WARNING: ${pe.dropped.join(", ")} are Runpod secret references a ${impl.title} pod cannot resolve (FV_PROVIDER_SECRET_ENV): left out`);
  for (const n of pe.notes) log(`${pool.id}: NOTE: ${n}`);
  // Named tunnels (tunnels.ts): the pod's tunnel, ingress and DNS record before the provider's create (a parked Brev
  // instance's are reused); the token rides in the pod's env only. Unconfigured: the pod opens a quick tunnel.
  const tun = tunnelSettings(env);
  let tunnel: PodTunnelGrant | null = null;
  if (tun.mode === "named") {
    if (tun.warning) log(`${pool.id}: WARNING: ${tun.warning}`);
    try {
      tunnel = await ensureTunnel(env, { podId: key, podName: name, clusterId: c.id });
    } catch (e) {
      await unclaim();
      log(`${pool.id}: no ${pool.provider_gpu} in ${where}: ${(e as Error).message.slice(0, 300)}`);
      return null;
    }
    pe.env.FV_TUNNEL_TOKEN = tunnel.token;
    pe.env.FV_TUNNEL_URL = tunnel.url;
    log(`${pool.id}: named tunnel ${tunnel.name}: ${key} will answer at ${tunnel.url}${tunnel.reused ? " (kept with the parked instance)" : ""}`);
  } else {
    if (tun.warning) log(`${pool.id}: NOTE: ${tun.warning}`);
    // A parked Brev instance restarted after named tunnels were turned off: its old tunnel goes (it reports a quick one).
    if (await podTunnel(env, key)) for (const m of await releaseTunnels(env, key, "named tunnels are off")) log(`${pool.id}: ${m}`);
  }
  if (warm) {
    try {
      const said = await restartWarm(env, warm.row, { run: brevRun(image, pe.env), launch_trees: launchTrees(plan, env), cluster_id: c.id });
      log(`${pool.id}: Brev ${warm.row.name}: ${said}`);
    } catch (e) {
      const msg = (e as Error).message.slice(0, 200);
      const r = await holdFailed(env, warm.row, msg, log);
      log(`${pool.id}: restart of ${warm.row.state} ${warm.row.name} failed (${msg}): ${r === "held" || r === "parked" ? "stopped and held, not deleted (reused by a later launch after BREV_HELD_REUSE_AFTER_S, or fv-control.sh brev parked)" : r === "deleted" ? "its stop failed too: deleted (owner rule 2026-10-13)" : "still DEPLOYING: stopped once it leaves DEPLOYING, or deleted (stop_pending)"}; trying another instance or a fresh one`);
      return createOtherWorker(env, c, pool, image, slot, log);
    }
    // The pod key is the parked instance's: its record starts over for this cluster (no old URL, report or ready mark).
    await env.DB.prepare("UPDATE cluster_pods SET cluster_id = ?, role = 'worker', pool = ?, gpu = ?, cost_per_hr = ?, url = NULL, created_at = ?, ready_at = NULL, deleted_at = NULL, status = 'creating', boot = NULL WHERE pod_id = ?")
      .bind(c.id, pool.id, pool.provider_gpu, dph, now(), key)
      .run();
    await env.DB.prepare("DELETE FROM settings WHERE key = ?").bind(`endpoint:${key}`).run();
  } else {
    try {
      await impl.create(env, { name, image, gpu: pool.provider_gpu!, region: pool.provider_region, env: pe.env, weights: plan, clusterId: c.id, ...(prov === "brev" && pool.container_disk_gb !== undefined ? { diskGb: pool.container_disk_gb } : {}) });
    } catch (e) {
      // A provider-side error (HTTP 5xx that is not about capacity) is not a shortage of stock: said as the provider
      // said it, and the pool fails instead of waiting for stock (do.ts createFor reads the PROVIDER ERROR prefix).
      const f = createFailure(e);
      if (f.kind === "provider")
        log(`${pool.id}: ${PROVIDER_ERROR} ${impl.title} refused the create of ${pool.provider_gpu} with HTTP ${f.status}: ${f.said.slice(0, 500)}${f.hint ? ` (${f.hint})` : ""}; not a shortage of stock: not retried`);
      else log(`${pool.id}: no ${pool.provider_gpu} in ${where}: ${f.said.slice(0, 400)}`);
      if (tunnel) for (const m of await releaseTunnels(env, key, "the provider's create failed")) log(`${pool.id}: ${m}`);
      return null;
    }
  }
  const rec: PodRec = { pod: key, pool: pool.id, gpu: pool.provider_gpu, dc: pool.provider_region || (prov === "gmi" ? gmiDefaultIdc(env) : prov), dph /* unknown price: the cap, so the ledger and the budget err high */, created: Math.floor(now() / 1000), image };
  const target = slot === "rolling" ? (c.state.rolling ||= {}) : c.state.workers;
  (target[pool.id] ||= []).push(rec);
  await saveState(env, c);
  await recordPod(env, c, rec, "worker", slot, hash);
  if (warm)
    log(
      `${pool.id}: ${warm.matched.length ? "warm restart" : "reuse"} of ${warm.row.state} ${impl.title} ${key} on ${pool.provider_gpu}${warm.row.state === "held" && warm.row.note ? ` (it was held: ${warm.row.note})` : ""} (${warm.matched.length ? `${warm.matched.join(", ")} on its disk` : "none of the trees on its disk"}${warm.missing.length ? `; downloads ${warm.missing.join(", ")}` : ""})${known ? ` at $${dph}/hr` : " (price unknown: capped at max_gpu_dph)"}; its URL comes from its tunnel report`,
    );
  else log(`${pool.id}: ${impl.title} pod ${key} on ${pool.provider_gpu}${known ? ` at $${dph}/hr` : " (price unknown: capped at max_gpu_dph)"}; its URL comes from its tunnel report`);
  return rec;
}

/** PATCH a worker's env (a restart); keeps its image unless one is given. */
export async function patchWorker(env: Env, c: Cluster, rec: PodRec, log: Logf, image?: string): Promise<void> {
  if (isOtherPod(rec.pod)) throw new HttpError(409, `${rec.pod}: a GMI / Brev pod's env cannot be changed in place (GMI wipes the container on update; Brev runs a startup script once): roll or stop and start it`);
  const ctx = await envCtx(env, c);
  const { full, hash } = await desiredEnv(env, c, ctx, "worker", { pod: rec.pod, pool: rec.pool, image: image || rec.image });
  await runpod.patch(env, rec.pod, { env: full, ...(image ? { image } : {}) });
  if (image) rec.image = image;
  await saveState(env, c);
  await podUpdate(env, rec.pod, { env_hash: hash, image });
  log(`${rec.pool}: ${rec.pod} env applied; container restarts`);
}

/** Releases a pod: a Runpod / GMI pod is deleted; a Brev VM is stopped and parked or held, never deleted once its stop
 * succeeded (owner rule 2026-10-11, brev-park.ts); a Brev VM whose stop does not succeed is deleted (owner rule
 * 2026-10-13); one still DEPLOYING is released as stop_pending (the cron stops or deletes it). `manual` (the owner's
 * `pod delete` of a standalone pod) deletes it. False when it is still there (a failed delete). */
export async function deletePod(env: Env, podId: string, log: Logf, why: string, opts: { manual?: boolean } = {}): Promise<boolean> {
  try {
    let what = "deleted";
    if (isOtherPod(podId)) what = await releaseOtherPod(env, podId, { manual: !!opts.manual, why }, log);
    else await runpod.remove(env, podId);
    // Owner rule 2026-10-13: a stop that came while the VM was still DEPLOYING: released from the cluster; the cron
    // sends the stop once it leaves DEPLOYING, or deletes it.
    if (what === "stop_pending") {
      await podUpdate(env, podId, { deleted: true, status: what });
      log(`WARNING: ${podId} released (${why}) while still DEPLOYING: stopped once it leaves DEPLOYING, deleted if it does not or its stop fails (alert brev_stop_pending)`);
      return true;
    }
    await podUpdate(env, podId, { deleted: true, ...(what === "deleted" ? {} : { status: what }) });
    log(`${what} ${podId} (${why})`);
    return true;
  } catch (e) {
    log(`WARNING: delete of ${podId} failed: ${(e as Error).message.slice(0, 160)}`);
    return false;
  }
}

// ---------------- the edge and the admin token
/** A request to the edge: through the EDGE service binding when there is one (a
 * Worker cannot fetch another workers.dev Worker of the same account, error
 * 1042), else over the Internet (tests, a custom domain). */
export async function edgeFetch(env: Env, url: string, init: RequestInit & { timeoutMs?: number } = {}): Promise<Response> {
  if (!env.EDGE) return fetchWithTimeout(url, init);
  const { timeoutMs, ...rest } = init;
  return env.EDGE.fetch(url, { ...rest, signal: AbortSignal.timeout(timeoutMs ?? 20000) } as RequestInit);
}
/** Where clients and admin calls go: the edge (edge clusters; direct workers have no single front). */
export function frontUrl(env: Env, c: Cluster): string | undefined {
  return isEdge(c.spec) ? edgeCfg(env)?.url : undefined;
}
async function edgeGet(env: Env, c: Cluster, path: string, init: RequestInit & { timeoutMs?: number } = {}) {
  if (!isEdge(c.spec)) throw new HttpError(409, `${c.name} is a direct cluster: it has no edge`);
  return edgeFetch(env, `${requireEdge(env).url}${path}`, { timeoutMs: 20000, ...init });
}
/** The start of adminToken's error when a direct cluster had no token yet (made before the controller made one). */
export const DIRECT_ADMIN_NEW = "this gateway-less cluster had no admin token";
export const newAdminToken = () => `fvadm_${randomToken("", 24)}`;
/** The admin token: the edge's (edge clusters), or the one the controller makes and passes to every direct worker as FV_ADMIN_TOKEN (docs/control/gateway-less-auth.md). */
export async function adminToken(env: Env, c: Cluster): Promise<string> {
  if (isEdge(c.spec)) return requireEdge(env).admin_token;
  const s = await secretsOf(env, c);
  if (s.admin_token) return s.admin_token;
  s.admin_token = newAdminToken();
  await saveSecrets(env, c, s);
  throw new HttpError(409, `${DIRECT_ADMIN_NEW}; the controller made one: restart the workers (Env: apply) to use it`);
}
export async function adminGet(env: Env, c: Cluster, path: string): Promise<any> {
  const tok = await adminToken(env, c);
  const r = await edgeGet(env, c, path, { headers: { authorization: `Bearer ${tok}` } });
  if (!r.ok) throw new HttpError(502, `edge ${path}: ${r.status}`);
  const ct = r.headers.get("content-type") || "";
  return ct.includes("json") ? r.json() : r.text();
}
// ---------------- admin calls: the edge, or every direct worker
export interface AdminTarget {
  url: string;
  pod: string;
  pool?: string;
}
/** Where the admin routes (/fv/v1/admin/*) are: the edge, or every worker of a direct cluster. */
export function adminTargets(c: Cluster, env?: Env): AdminTarget[] {
  if (isEdge(c.spec)) {
    const e = env ? edgeCfg(env) : undefined;
    if (!e) throw new HttpError(409, "control_plane = edge: fv-control has no edge (EDGE_URL, EDGE_INTERNAL_TOKEN and EDGE_ADMIN_TOKEN)");
    return [{ url: e.url, pod: "edge" }];
  }
  const out: AdminTarget[] = [];
  for (const [pool, recs] of Object.entries(c.state.workers || {})) for (const r of recs) if (r.url) out.push({ url: r.url.replace(/\/$/, ""), pod: r.pod, pool });
  if (!out.length) throw new HttpError(409, `${c.name} has no workers`);
  return out;
}
export interface AdminReply {
  pod: string;
  status: number;
  body: any;
}
async function adminCall(env: Env, tok: string, t: AdminTarget, method: string, path: string, body?: unknown): Promise<AdminReply> {
  try {
    const r = await (t.pod === "edge" ? edgeFetch : (_e: Env, u: string, i: RequestInit & { timeoutMs?: number }) => fetchWithTimeout(u, i))(env, `${t.url}${path}`, {
      method,
      headers: { authorization: `Bearer ${tok}`, ...(body === undefined ? {} : { "content-type": "application/json" }) },
      body: body === undefined ? undefined : JSON.stringify(body),
      timeoutMs: 20000,
    });
    const text = await r.text();
    let j: any = text;
    try {
      j = JSON.parse(text);
    } catch {
      /* not JSON */
    }
    return { pod: t.pod, status: r.status, body: j };
  } catch (e) {
    return { pod: t.pod, status: 0, body: { error: (e as Error).message.slice(0, 160) } };
  }
}
/** One admin call: the edge, or the first direct worker that answers (the keys are in D1, shared by all of them). */
export async function adminOne(env: Env, c: Cluster, method: string, path: string, body?: unknown): Promise<AdminReply> {
  const tok = await adminToken(env, c);
  let last: AdminReply | null = null;
  for (const t of adminTargets(c, env)) {
    last = await adminCall(env, tok, t, method, path, body);
    if (last.status !== 0 && last.status < 500 && last.status !== 401) return last;
  }
  return last!;
}
/** The same admin call on every target (a revocation applies on each worker at once instead of at its next D1 refresh, ≤ 30 s). */
export async function adminAll(env: Env, c: Cluster, method: string, path: string): Promise<AdminReply[]> {
  const tok = await adminToken(env, c);
  return Promise.all(adminTargets(c, env).map((t) => adminCall(env, tok, t, method, path)));
}

/** A public route of the edge (its status). */
export async function edgePublic(env: Env, c: Cluster, path: string): Promise<{ status: number; body: any }> {
  const r = await edgeGet(env, c, path);
  const t = await r.text();
  try {
    return { status: r.status, body: JSON.parse(t) };
  } catch {
    return { status: r.status, body: t };
  }
}

/** A worker's /health (public): state AVAILABLE when ready; build.image.digest. */
export async function workerHealth(env: Env, podId: string): Promise<{ ok: boolean; state?: string; digest?: string; sha?: string; code: number }> {
  try {
    const base = await podBaseUrl(env, podId, (p) => defaults.podUrl(env, p));
    if (!base) return { ok: false, state: "no URL yet (tunnel not reported)", code: 0 };
    const r = await fetchWithTimeout(`${base}/health`, { timeoutMs: 15000 });
    const j: any = await r.json().catch(() => ({}));
    return { ok: r.ok && j.state === "AVAILABLE", state: j.state, digest: j.build?.image?.digest, sha: j.build?.git_sha, code: r.status };
  } catch {
    return { ok: false, code: 0 };
  }
}
/** The internal token cluster `c`'s workers take (x-fv-internal-token): edge fronts the edge's, others the cluster's. */
export async function internalTokenOf(env: Env, c: Cluster): Promise<string> {
  return isEdge(c.spec) ? requireEdge(env).internal_token : (await secretsOf(env, c)).internal_token;
}
/** Worker internal routes (drain / status) with the internal token (never logged). */
export async function workerInternal(env: Env, c: Cluster, podId: string, method: "GET" | "POST", path: string): Promise<any> {
  const token = await internalTokenOf(env, c);
  const base = await podBaseUrl(env, podId, (p) => defaults.podUrl(env, p));
  if (!base) throw new HttpError(409, `${podId} has not reported its URL yet`);
  const r = await fetchWithTimeout(`${base}${path}`, { method, headers: { "x-fv-internal-token": token }, timeoutMs: 20000 });
  if (!r.ok) throw new HttpError(502, `${podId} ${path}: ${r.status}`);
  return r.json().catch(() => ({}));
}
export async function workerBusy(env: Env, c: Cluster, podId: string): Promise<number> {
  try {
    const j = await workerInternal(env, c, podId, "GET", "/fv/v1/internal/status");
    const st = j.stats || {};
    return (st.running || 0) + (st.queued_batch || 0) + (st.queued_stream || 0) + (st.sessions || 0);
  } catch {
    return 0;
  }
}

/** The edge's families view (admin token): each family's workers (worker_id = the pod id) and their readiness. */
export async function edgeFamilies(env: Env): Promise<any> {
  const e = requireEdge(env);
  const r = await edgeFetch(env, `${e.url}/fv/v1/edge/families`, { headers: { authorization: `Bearer ${e.admin_token}` }, timeoutMs: 20000 });
  if (!r.ok) throw new HttpError(502, `edge /fv/v1/edge/families: ${r.status}`);
  return r.json();
}
/** Pod id → its edge view (ready, jobs held) from the families view. */
export function edgeWorkers(view: any): Map<string, { ready: boolean; held: number; families: string[]; sha?: string }> {
  const out = new Map<string, { ready: boolean; held: number; families: string[]; sha?: string }>();
  for (const [fam, st] of Object.entries<any>(view?.families || {})) {
    for (const w of st?.workers || []) {
      const id = String(w.worker_id || "");
      if (!id) continue;
      const cur = out.get(id) || { ready: false, held: 0, families: [] as string[], sha: w.sha || undefined };
      cur.ready = cur.ready || (!!w.connected && w.ready !== false && !w.draining && !!w.front && w.front.ready !== false);
      cur.held += Number(w.held || 0);
      cur.families.push(fam);
      out.set(id, cur);
    }
  }
  return out;
}
