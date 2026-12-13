# 2026-12-13: fv-serve on a Cloud TPU v6e-1 through `fv-deploy up --kind tpu`

The first serving deploy of FastWan 1.3B on a TPU used the `gcp-tpu` kind from zaitrarrio/fastvideo-rs#287.

- **Node**: `fv-deploy-fastwan-tpu-1213164820`, an on-demand Cloud TPU v6e-1 in europe-west4-a (runtime `v2-alpha-tpuv6e`), project `fast-video-517513`.
- **Binary**: the portable `fv-serve` at 5d9916d (`--features tpu`, glibc ≤ 2.30, libopus static), served from `gs://…/fv-tpu/serve-5d9916d/fv-serve`.
- **Software**: libtpu 0.0.53.3.
- **Weights**: FastWan2.1-T2V-1.3B-Diffusers from the Hub and `taew2_1` from GitHub, sha256-checked.
- **Launch**: `fv-deploy up --kind tpu --family wan --preset fastwan-tpu --cap-s 5400 --ready-timeout-s 2400 --job-wait-s 900`, with a run budget of $15 and a quoted price of $3.50/hr, which is the table's high estimate.

## What happened

All times are UTC, read from the node's guest attributes (`fv/stage`, `fv/log`).

| Time | Event |
| --- | --- |
| 16:48 | Firewall rule `fv-serve-…` created (tcp 8000 from this machine's two addresses), then the node; backstop armed |
| 16:52:58 | Startup script `start` |
| 16:55:33 | fv-serve listening, starting the models (ffmpeg, libtpu, binary and weights took about 2.5 min) |
| 16:56:28 | `TPU pipeline loaded model=fastwan21-1.3b-taehv device=tpu TPU v6 lite load_s=50.5 compile_s=39.6`, then `FV-SERVE READY` |

From create to READY took about 8 minutes. The H.264 probe fell back as expected on a box without NVENC, and the MP4 is written by ffmpeg on the host.

## No smoke result

fv-deploy's readiness probe never got an answer, so there is no smoke result from this run. The probe ran from the agent sandbox, which:

- has no direct TCP path to a public IP: `connect … failed: Connection refused` at the sandbox's own NAT, whatever the firewall allows;
- refuses plain `http://` through its egress proxy (405);
- leaves from several addresses (`160.79.106.150`–`153`), so a `/32` source rule would not hold even with a direct path.

The run was interrupted at 17:23. fv-deploy deleted the node and its firewall rule, and the detached backstop exited. Nothing was left behind (`gcloud compute tpus tpu-vm list`, `firewall-rules list`). The node had been up for about 35 minutes, so the run cost about $2 at the estimated price.

## The fix

`--tpu-tunnel` (`TpuOptions::tunnel`, metadata `fv-tunnel=1`) makes the startup script run cloudflared and publish the HTTPS name. The pinned binary is longlive-studio's cloudflared 2026.12.0, sha256 `55a73f40…`, verified again here. Two parts:

- **The node**: the script runs `cloudflared tunnel --url http://127.0.0.1:8000` and announces the `https://<label>.trycloudflare.com` name as the guest attribute `fv/url`.
- **fv-deploy**: `GcpTpu::reach` waits for that name, reading it through the TPU API, which the proxy does carry. The readiness probe and the smoke then run over HTTPS. Only quick-tunnel names are followed (`is_tunnel_url`).

The API keys still guard every route except `/ping`. The firewall rule stays as it was.

## Second attempt (17:31 UTC)

`fv-deploy up … --tpu-tunnel --cap-s 3600` created the firewall rule and
the node `fv-deploy-fastwan-tpu-1213173130`, then lost one poll of the
create operation (`error sending request` on the GET). fv-deploy treated
that as a lost create, swept the node by name and stopped; nothing was left
(`tpu-vm list`, `firewall-rules list`). `GcpTpu::wait_op` now polls again
after a transport error and gives up only after `OP_LOST_POLLS` (5) in a row
(`tpu_create_outlives_lost_operation_polls_but_not_a_run_of_them`).

## Third attempt (17:47 UTC): the smoke passes

`fv-deploy up --kind tpu … --tpu-tunnel --cap-s 3600` at 019fb9f, node
`fv-deploy-fastwan-tpu-1213174707` (v6e-1, europe-west4-a, on demand), the
same binary and settings. fv-deploy's own report (`up-1213174707.json`):

| Step | Result |
| --- | --- |
| `/ping` first answers (loading), through the tunnel | 123 s after create |
| ready (`/ping` 200) | 164.7 s after create |
| `/healthz` | 200, `state: ready`, `loaded: [fastwan21-1.3b-taehv]` |
| smoke job (832×480×81, fox prompt, seed 1) | `succeeded`, 6.87 s from submit to succeeded as seen through the tunnel (includes the 2 s status polls) |
| teardown | node and firewall rule deleted (`done`); `tpu-vm list` and `firewall-rules list` empty afterwards |

The 6.87 s is fv-deploy's wall time for the job over the tunnel, not a
measured denoise time; the node's own stage timings were not read on this
run. Ready came much sooner than the first run's ~8 min (from create); this
run's node logs were not kept, so the split is unknown. The three runs
cost about $2.50 together at the table's $3.50/hr estimate.
