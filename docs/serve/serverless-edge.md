# Native serverless routing through fv-edge (opt-in)

The current fv-serve CUDA image, fv-control lifecycle/ownership, RunPod
queue, pod family Durable Objects, and the native jobs protocol are unchanged.
This additive route connects fv-edge to **controller-owned** queue endpoints.
It does not pass a RunPod credential to the edge, build another scheduler,
or attempt to proxy browser WebGPU inference.

## Deployment prerequisites (not a deployment command)

- Controller supports its internal serverless catalog and job routes.
- Controller explicitly allowlists the endpoint(s) via
  `FV_EDGE_SERVERLESS_ENDPOINTS`. Empty by default.
- On the same account, prefer the private `CONTROL` service binding to the controller Worker; workers.dev cross-Worker public fetch is not reliable. On external deployments, use `FV_CONTROL_URL` as the exact HTTPS origin (no subpath). The binding takes precedence and never falls back to public fetch after failure.
- Staging deployment helper accepts the explicit `FV_EDGE_CONTROL_SERVICE=fv-control-staging` setting. Set the same independently provisioned token in both Workers; supply a private `FV_EDGE_CONTROL_TOKEN_FILE` to the edge helper. Leave endpoint allowlist unset until authorized testing.
- Edge and controller share a dedicated `FV_CONTROL_TOKEN` secret.
- API callers use an existing valid FV Bearer API key. An anonymous/demo
  cluster cannot start serverless paid jobs through this route.

The controller is solely responsible for balance floor, endpoint ownership,
the owner quota reservation, RunPod credentials and lifecycle policies.
The edge retains the per-key rate limit and subtracts current pod jobs
from the configured in-flight limit before submitting to the controller.
The controller separately bounds concurrently tracked serverless jobs;
cross-provider admission is not a globally atomic reservation.

## Routing behavior

`POST /fv/v1/jobs` accepts the usual native body (including image URLs and
reference fields). Do not add a `task` field; native inference derives it from
the conditioning fields.

- Default `x-fv-execution: auto` uses a ready pod announcing that exact
  model name. If no such pod exists, the controller's opt-in catalog can
  route the exact model to an eligible serverless queue.
- `x-fv-execution: pod` refuses an unavailable explicit model rather than
  selecting a serverless endpoint.
- `x-fv-execution: serverless` requires a valid key, available controller,
  explicit matching model and eligible endpoint. There is no automatic
  fallback to a pod or other endpoint following an upstream attempt.
- If multiple queue endpoints advertise the same exact model, the lowest
  controller target id is selected deterministically. This is not a
  latency/price optimizer; use distinct configured model names to pin recipes.

A successful submit returns `202` with native `fv.job` fields and the
opaque id `fvsls_<hex(target)>_<hex(controller-job-id)>`.
Status `GET /fv/v1/jobs/{id}`, cancellation/deletion
`DELETE /fv/v1/jobs/{id}`, and content `GET /fv/v1/jobs/{id}/content`
are sticky to that controller endpoint, and verify ownership every time.
Content only returns the controller's successful HTTPS output URL as a
redirect. IDs encode a route, **not** authorization. An uncertain submit
returns a failure, never another paid attempt. Use the controller's
audit/journal for reconciliation before resubmitting.

`GET /fv/v1/capabilities` adds `serverless_targets` for an authenticated
caller. These include static manifest-derived model task declarations; no model recipe,
GPU readiness, frame grid or quality measurement is fabricated. Existing
`models` and `pools` remain live pod capability information. Confirm
chosen model capabilities independently for a conditioned render.

## Deliberate limits

Only native, asynchronous queue jobs are included here. Existing fv-control
load-balancer endpoint lifecycle, pod dispatch, external API compatibility
routes and streaming routes are untouched. A separate LB job affinity/
completion design is needed before serving stateful asynchronous inference
on load-balanced workers. Dedicated custom-renderer endpoints require
their own validated controller adapters; do not silently assume that a
legacy prompt-only endpoint supports native image conditioning. A unified
native list for queue and pod jobs, persistent cross-provider sessions,
and dynamic full capability snapshots are follow-ups.

Tests in `crates/fastvideo-edge/src/serverless.rs` cover placement,
exact-model matching, rejection of LB targets, safe/canonical job addresses
and configured origin validation. Run `cargo test -p fastvideo-edge` and
the normal edge wasm check/build on the repository's build pod. Before
production, also run authenticated controller+edge integration and a
budget-approved live queue render with cancellation and receipt validation.
