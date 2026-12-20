// fv-edge dispatches only explicitly enabled fv-control-owned queue endpoints.
// Keep the worker alive with the same native waiting envelope as the console,
// enforce tenant ownership in D1, and never expose a Runpod credential.
import type { Env } from "../env";
import { safeEqual, sha256Hex } from "../crypto";
import { audit, HttpError, now, scrub } from "../util";
import { cancelSlsJob } from "./cancel";
import { loadEdgeJob, phaseOf, submitReply, viewOf, wrapSubmit } from "./console";
import { assertFloor, readyWorkers, specOf, type SlsRow } from "./ops";
import { sls } from "./runpod-sls";
import { servesOf } from "./serves";

const PREFIX = "/internal/v1/serverless";
const ID = /^[A-Za-z0-9_.-]{1,100}$/;
const BODY_MAX = 8 << 20; // provider run body max is 10MB
const respond = (status: number, body: unknown) => new Response(JSON.stringify(body), {
  status, headers: { "content-type": "application/json", "cache-control": "no-store" },
});
const err = (status: number, kind: string, message: string) => respond(status, { error: { kind, message } });
type Target = { id: string; models: string[]; mode: "queue"; tasks: Record<string, string[]> };

export function targetOf(env: Env, row: SlsRow): Target | null {
  const allow = new Set((env.FV_EDGE_SERVERLESS_ENDPOINTS || "").split(",").map((v) => v.trim()).filter(Boolean));
  if ((!allow.has(row.id) && !allow.has(row.name)) || !ID.test(row.id) || !row.endpoint_id || row.mode !== "queue" ||
      row.status !== "active" || row.deleted_at || (row.deadline !== null && row.deadline <= now())) return null;
  const spec = specOf(row);
  if (!(spec.workers_max > 0)) return null;
  const serves = servesOf(spec);
  if (!["cuda", "tpu"].includes(serves.engine) || !serves.protocols.includes("native")) return null;
  const tasks: Record<string, string[]> = Object.create(null);
  const add = (name: string, declared: string[]) => {
    if (name) tasks[name] = [...new Set([...(tasks[name] || []), ...declared])].sort();
  };
  for (const m of serves.models) for (const name of [m.id, ...m.served_names]) add(name, m.tasks);
  for (const alias of serves.aliases.filter((a) => a.via === "manifest")) {
    add(alias.name, serves.models.find((m) => m.id === alias.model)?.tasks || []);
  }
  const models = Object.keys(tasks).sort();
  return models.length ? { id: row.id, models, mode: "queue", tasks } : null;
}
async function rowOf(env: Env, id: string): Promise<SlsRow | null> {
  // Exact controller row identity, never a caller-supplied Runpod ID or URL.
  return env.DB.prepare("SELECT * FROM serverless_endpoints WHERE id = ?").bind(id).first<SlsRow>();
}
async function refreshOwner(env: Env, actor: string) {
  const pending = await env.DB.prepare("SELECT endpoint, job_id FROM serverless_jobs WHERE route = 'edge:native' AND actor = ? AND finished_at IS NULL AND job_id IS NOT NULL LIMIT 8").bind(actor).all<{ endpoint: string; job_id: string }>();
  await Promise.all((pending.results || []).map(async (p) => {
    const row = await rowOf(env, p.endpoint);
    if (row) await loadEdgeJob(env, row, p.job_id, actor).catch(() => null);
  }));
}
function ownerLimit(req: Request): number {
  const v = req.headers.get("x-fv-max-in-flight");
  return v === null ? 1 : /^\d{1,4}$/.test(v) ? Math.min(Number(v), 8) : 0;
}
/** Mirrors native.rs normalizer for valid requests; worker remains authoritative. */
export function nativeTask(body: Record<string, unknown>): string {
  if (typeof body.video_url === "string") return body.extend_s != null ? "extend" : "retake";
  if (typeof body.draft_video_url === "string") return "regen";
  if (typeof body.audio_url === "string") return "a2v";
  if (Array.isArray(body.reference_urls) && body.reference_urls.length) return "ref2v";
  if (typeof body.last_image_url === "string") return "keyframes";
  if (typeof body.image_url === "string") return "i2v";
  return "t2v";
}
async function submit(env: Env, req: Request, row: SlsRow, owner: string, actor: string): Promise<Response> {
  const target = targetOf(env, row);
  if (!target) return err(404, "not_found", "serverless target is not enabled");
  const limit = ownerLimit(req);
  if (!limit) return err(429, "quota_exceeded", "no serverless slots available");
  if (Number(req.headers.get("content-length") || 0) > BODY_MAX) return err(413, "payload_too_large", "use uploaded asset URLs");
  const raw = await req.arrayBuffer();
  if (raw.byteLength > BODY_MAX) return err(413, "payload_too_large", "use uploaded asset URLs");
  let body: any;
  try { body = JSON.parse(new TextDecoder().decode(raw)); }
  catch { return err(400, "bad_request", "invalid JSON"); }
  if (body?.owner !== owner || !body.request || typeof body.request !== "object" || Array.isArray(body.request)) {
    return err(400, "bad_request", "owner and native request required");
  }
  const request = body.request;
  if (typeof request.model !== "string" || !target.models.includes(request.model)) return err(422, "unsupported_model", "model is not served by this target");
  const task = nativeTask(request);
  const declared = target.tasks[request.model] || [];
  if ((declared.length && !declared.includes(task)) || (!declared.length && task !== "t2v")) {
    return err(422, "unsupported_task", "task is not declared for this model on this target");
  }
  const spec = specOf(row);
  // Preserve the request including image/ref/seed fields, not a provider-specific subset.
  const job = wrapSubmit("/fv/v1/jobs", "application/json", new TextEncoder().encode(JSON.stringify(request)), spec.execution_timeout_s);
  // Record just the native model/task and cancel envelope; do not copy prompts or signed input URLs into controller logs.
  const recorded = JSON.stringify({ ...job, body: { model: request.model, task } });
  await assertFloor(env, "edge serverless submit");
  await refreshOwner(env, actor);
  const health = await sls.health(env, row.endpoint_id!).catch(() => null);
  const cold = health ? readyWorkers(health) === 0 : false;
  const t = now();
  // Atomic reservation across all opted-in endpoints. Ambiguous upstream submits
  // stay reserved: fail closed instead of silently spending on a duplicate job.
  const ins = await env.DB.prepare("INSERT INTO serverless_jobs (endpoint, route, status, cold, submitted_at, input, actor) SELECT ?, 'edge:native', 'SUBMITTING', ?, ?, ?, ? WHERE (SELECT COUNT(*) FROM serverless_jobs WHERE route = 'edge:native' AND actor = ? AND finished_at IS NULL) < ? RETURNING id")
    .bind(row.id, cold ? 1 : 0, t, recorded, actor, actor, limit).first<{ id: number }>();
  if (!ins) return err(429, "quota_exceeded", "serverless in-flight limit reached");
  let r: any;
  try {
    r = await sls.run(env, row.endpoint_id!, { input: job, policy: { executionTimeout: spec.execution_timeout_s * 1000 } });
    if (typeof r?.id !== "string" || !ID.test(r.id)) throw new Error("provider returned no valid job ID");
  } catch (e) {
    // 4xx provider rejections (except timeout/429) are definitive; other failures may have queued work.
    const definitive = e instanceof HttpError && Number(e.extra?.upstream ?? e.status) >= 400 && Number(e.extra?.upstream ?? e.status) < 500 && Number(e.extra?.upstream ?? e.status) !== 408 && Number(e.extra?.upstream ?? e.status) !== 429;
    await env.DB.prepare("UPDATE serverless_jobs SET status = ?, error = ?, finished_at = ? WHERE id = ?")
      .bind(definitive ? "FAILED" : "SUBMIT_UNCERTAIN", "provider submit failed", definitive ? now() : null, ins.id).run();
    await audit(env, { actor, action: "serverless.edge.submit", target: row.name, ok: false, detail: definitive ? "provider rejected submit" : "submit uncertain: operator reconciliation required" });
    return err(502, definitive ? "upstream_rejected" : "submit_uncertain", definitive ? "provider rejected the job" : "provider acceptance unknown; do not retry automatically");
  }
  await env.DB.prepare("UPDATE serverless_jobs SET job_id = ?, status = ? WHERE id = ?").bind(r.id, String(r.status || "IN_QUEUE"), ins.id).run();
  // Non-critical audit logging must not lose an already accepted job response.
  await audit(env, { actor, action: "serverless.edge.submit", target: row.name, after: { job: r.id, model: request.model, cold } }).catch(() => undefined);
  const reply = submitReply("native", r.id, "", undefined, { model: request.model, task }, t);
  return respond(reply.code, reply.body);
}
export async function edgeServerlessRequest(env: Env, req: Request): Promise<Response> {
  try {
    return await dispatch(env, req);
  } catch (e) {
    if (e instanceof HttpError) return err(e.status, "request_failed", scrub(env, e.message));
    return err(503, "service_unavailable", "controller request failed; do not retry a submit automatically");
  }
}
async function dispatch(env: Env, req: Request): Promise<Response> {
  const token = env.FV_CONTROL_TOKEN;
  if (!token || !safeEqual(req.headers.get("authorization") || "", `Bearer ${token}`)) return err(401, "unauthorized", "service authentication required");
  const path = new URL(req.url).pathname;
  if (req.method === "GET" && path === `${PREFIX}/catalog`) {
    const rows = await env.DB.prepare("SELECT * FROM serverless_endpoints WHERE deleted_at IS NULL AND status = 'active'").all<SlsRow>();
    return respond(200, { targets: (rows.results || []).map((r) => targetOf(env, r)).filter((r) => r !== null) });
  }
  const m = /^\/internal\/v1\/serverless\/([A-Za-z0-9_.-]{1,100})\/jobs(?:\/([A-Za-z0-9_.-]{1,100}))?$/.exec(path);
  if (!m) return err(404, "not_found", "unknown route");
  const owner = req.headers.get("x-fv-owner") || "";
  if (!owner || owner.length > 256) return err(400, "bad_request", "owner required");
  const actor = `edge:${await sha256Hex(owner)}`;
  const row = await rowOf(env, m[1]!);
  if (!row) return err(404, "not_found", "unknown target");
  if (req.method === "POST" && !m[2]) return submit(env, req, row, owner, actor);
  if (!m[2] || !["GET", "DELETE"].includes(req.method)) return err(405, "method_not_allowed", "unknown method");
  const id = m[2];
  let j = await loadEdgeJob(env, row, id, actor);
  if (!j) return err(404, "not_found", "unknown job");
  if (req.method === "DELETE" && !j.rec.finished_at) {
    // Use exactly the already owner-verified row number, not user input.
    const rowNumber = String(j.rec.id);
    if (!/^\d{1,9}$/.test(rowNumber)) return err(409, "unavailable", "controller row cannot safely be cancelled");
    await cancelSlsJob(env, { actor }, row, { job: rowNumber });
    j = await loadEdgeJob(env, row, id, actor) || j;
  }
  const reply = viewOf("native", "job", id, "", undefined, phaseOf(j), { ...j.rec, input: j.input });
  return respond(reply.code, reply.body);
}
