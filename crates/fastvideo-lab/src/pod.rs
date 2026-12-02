//! `fv-lab pod {up,status,fetch,down,reap}` (docs/adr/0019-fv-lab.md §6) on
//! fv-deploy's `Provider` trait and lifecycle: the price cap, the balance
//! floor, the EU-volume region guard, the detached backstop and the
//! 600 s / 3-cycle readiness rule are `fastvideo_deploy`'s, reused, not
//! copied. What is fv-lab's:
//!
//! - [`launch`]: the `Launch` of a tier for a commit: the runtime image
//!   `ghcr.io/zaitrarrio/fastvideo-rs-runtime:sha-<7>`, the tier's GPU, disk
//!   and caps, the EU volume, and [`start_command`], which is
//!   `scripts/gpu/runpod-http.sh`'s start command with `runpod-matrix.sh`
//!   replaced by `fv-lab run` (the payload golden,
//!   `tests/payload_golden.rs`, holds the rest equal);
//! - [`LabPod`]: the pod provider whose readiness is the run directory's
//!   HTTP server answering (`GET /<family>/`, what `runpod-http.sh wait_up`
//!   polls), since a lab pod serves files, not fv-serve's `/ping`;
//! - [`fetch_run`] / [`wait_done`]: `runpod-http.sh fetch_results` and
//!   `wait_done`, into `artifacts/runpod/<family>/<tag>/`;
//! - [`reap_recorded`] / [`reap_account`]: which fv-lab pods are past their
//!   cap (this machine's records by default; the full name pattern with
//!   `--account`); [`judge_run`]: whether a fetched run succeeded.

use std::path::{Path, PathBuf};
use std::time::Duration;

use fastvideo_deploy::boot::sys::{Clock, Http, LogSink, Method, Request};
use fastvideo_deploy::guard;
use fastvideo_deploy::launch::{utc_parts, POD_VOLUME_MOUNT};
use fastvideo_deploy::provider::runpod::{Pod, PodListing};
use fastvideo_deploy::provider::{
    Account, ApiCall, Cursor, Disk, GpuSpec, Guards, Instance, InstanceId, InstanceState, Launch,
    LogPage, Offer, OfferQuery, Placement, Probe, Provider, ProviderError, ProviderKind, Reach,
    ReachOptions, VolumeMount, LAUNCH_SCHEMA,
};
use fastvideo_manifest::deploy::{EU_DATA_CENTER, EU_VOLUME_ID};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::plan::{Tier, TierWeights};

/// Every fv-lab pod's name starts with this (`reap` deletes only these).
pub const POD_PREFIX: &str = "fv-lab-";
/// `fv-lab` in the runtime image.
pub const FV_LAB_BIN: &str = "/opt/fastvideo-rs/target/release/fv-lab";
/// The template of the pod's start command: `runpod-http.sh start_cmd` for
/// `run`, expanded with its defaults, `@…@` marking what varies.
const START_TEMPLATE: &str = include_str!("pod-start.sh.in");
/// What `reap` adds to a pod's cap before it deletes it (the backstop
/// deletes at the cap; reap catches a pod whose backstop died with its host).
pub const REAP_GRACE_S: u64 = 600;

/// Why a pod command failed.
#[derive(thiserror::Error, Debug)]
pub enum PodError {
    #[error("{0}")]
    Invalid(String),
    #[error(transparent)]
    Provider(#[from] ProviderError),
    #[error("{url}: {why}")]
    Fetch { url: String, why: String },
    #[error("{path}: {why}")]
    Io { path: PathBuf, why: String },
}

/// What the start command varies (`runpod-http.sh`'s environment, read at
/// plan time).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StartOptions {
    pub family: String,
    pub tag: String,
    /// `verify-weights.sh` cells for `weights.log`.
    pub preflight: Vec<String>,
    /// `FV_GEN_TIMEOUT_S`.
    pub cell_timeout_s: u64,
    /// `FV_EXTRA_ENV`: space-separated `K=V` for the run.
    pub extra_env: Vec<String>,
    /// `FV_CELLS`: only these arms.
    pub cells: Vec<String>,
    /// `FV_LPIPS=1`.
    pub lpips: bool,
    /// `FV_IDLE_GPU_MIN` (0: no idle watchdog), `FV_IDLE_GPU_GRACE_MIN`,
    /// `FV_IDLE_NET_BYTES`, `FV_MIN_DRIVER`.
    pub idle_min: u32,
    pub idle_grace_min: u32,
    pub idle_net_bytes: u64,
    pub min_driver: u32,
    /// `FV_SKIP_TAE=1` (the tier's `tae = false`).
    pub skip_tae: bool,
    /// The pod mounts the EU volume at `/workspace` (`volume`, `volume+r2`):
    /// the start command lists its trees and runs the `verify-weights.sh`
    /// preflight. An `r2` tier's pod mounts none (ADR-0019 §16.11), and the
    /// command skips both.
    pub volume: bool,
    /// The runner (`fv-lab` in the image).
    pub runner: String,
    /// The pod's own wall cap (`FV_POD_CAP_S`, the tier's `wall_cap_s`): the
    /// start command deletes the pod this many seconds after the container
    /// starts, with the pod-scoped key, whatever the host that made it does
    /// (docs/adr/0023-lab-report-and-ci-bridge.md §4).
    pub cap_s: u64,
    /// `FV_RUN_DEADLINE` (unix seconds) in the pod's env, not the command:
    /// `pod up` sets it to its create time plus the cap less
    /// [`RUN_DEADLINE_RESERVE_S`], so the runner ends (and writes `DONE`)
    /// before the driver stops waiting ([`wait_limit_s`]). `None` in a plan.
    pub run_deadline: Option<u64>,
}

/// What the runner's deadline leaves before the cap (s): the driver's
/// [`FETCH_RESERVE_S`] plus 5 minutes to write `DONE` and be seen.
pub const RUN_DEADLINE_RESERVE_S: u64 = FETCH_RESERVE_S + 300;
/// What `pod up --wait` / `pod fetch --wait` keep before the cap to fetch a
/// run that has not finished (s): the pod deletes itself at the cap.
pub const FETCH_RESERVE_S: u64 = 900;

/// How long the driver waits for `DONE` (s): until the cap less
/// [`FETCH_RESERVE_S`], counted from the pod's creation, so a run cut short
/// is still fetched (and judged failed) while the pod lives.
pub fn wait_limit_s(cap_s: u64, elapsed_s: f64) -> u64 {
    (cap_s.saturating_sub(FETCH_RESERVE_S) as f64 - elapsed_s.max(0.0)).max(0.0) as u64
}

impl StartOptions {
    /// `runpod-http.sh`'s defaults for a tier. A `volume+r2` or `r2` tier's
    /// idle watchdog waits [`crate::weights::r2_idle_min`] minutes (85 for
    /// 3600 s cells), both before and after the GPU's first use: an R2 fetch
    /// keeps the GPU at 0 % (ADR-0019 §16.6).
    pub fn for_tier(tier: &Tier, tag: &str) -> Self {
        let (idle_min, idle_grace_min) = match tier.weights {
            TierWeights::Volume => (10, 30),
            TierWeights::VolumeR2 | TierWeights::R2 => {
                let m = crate::weights::r2_idle_min(tier.cell_timeout_s);
                (m, m)
            }
        };
        Self {
            family: tier.name.clone(),
            tag: tag.to_owned(),
            preflight: tier.preflight.clone(),
            cell_timeout_s: tier.cell_timeout_s,
            extra_env: Vec::new(),
            cells: Vec::new(),
            lpips: false,
            idle_min,
            idle_grace_min,
            idle_net_bytes: 262_144,
            min_driver: 580,
            skip_tae: !tier.tae,
            volume: tier.weights.mounts_volume(),
            runner: format!("{FV_LAB_BIN} run"),
            cap_s: tier.wall_cap_s,
            run_deadline: None,
        }
    }

    fn check(&self) -> Result<(), PodError> {
        if self.cap_s == 0 {
            return Err(PodError::Invalid(
                "a pod without a wall cap (cap_s 0): every fv-lab pod deletes itself at its cap"
                    .into(),
            ));
        }
        let safe = |s: &str| {
            !s.is_empty()
                && s.bytes().all(|b| {
                    b.is_ascii_alphanumeric()
                        || matches!(b, b'.' | b'_' | b'-' | b'/' | b':' | b',' | b'=')
                })
        };
        for (what, v) in [("family", &self.family), ("tag", &self.tag)] {
            if !safe(v) || v.contains('=') {
                return Err(PodError::Invalid(format!(
                    "{what} `{v}` is not a plain name"
                )));
            }
        }
        for c in self.preflight.iter().chain(&self.cells) {
            if !safe(c) || c.contains('=') {
                return Err(PodError::Invalid(format!("`{c}` is not a plain name")));
            }
        }
        for e in &self.extra_env {
            let ok = e.split_once('=').is_some_and(|(k, _)| {
                !k.is_empty()
                    && k.bytes()
                        .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
            }) && safe(e);
            if !ok {
                return Err(PodError::Invalid(format!(
                    "FV_EXTRA_ENV entry `{e}` is not K=V with a plain value"
                )));
            }
        }
        Ok(())
    }
}

/// The volume's tree listing and `verify-weights.sh` preflight of the start
/// command (`@VOLUME_PREFLIGHT@` of the template), as `runpod-http.sh`
/// renders them: on a pod that mounts the volume, byte for byte.
const VOLUME_PREFLIGHT: &str = r#"( cd /workspace/weights && for d in *; do echo "== $d"; find -L "$d" -maxdepth 3 \( -name '*.safetensors' -o -name '*.json' \) -printf '%s %p\n' 2>/dev/null | head -60; done ) >"$OUT/tree.txt" 2>&1
# A pod script (FV_POD_SCRIPT) gates each of its cells on its own trees.
if [ -z "" ]; then
FV_WEIGHTS=/workspace/weights bash /opt/fastvideo-rs/scripts/gpu/verify-weights.sh @PREFLIGHT@ >"$OUT/weights.log" 2>&1
echo "exit=$?" >>"$OUT/weights.log"
fi
"#;

/// What an `r2` tier's pod has there instead: no volume to list or check
/// (ADR-0019 §16.11); each arm fetches and gates on its own trees.
const NO_VOLUME_PREFLIGHT: &str = "# No volume (weights = \"r2\", docs/adr/0019-fv-lab.md §16.11): no tree listing, no preflight;\n# the runner fetches each arm's trees from R2 and gates on them.\n";

/// The pod's start command (`cmd: ["/bin/bash", "-c", <this>]`, v1's `dockerStartCmd`).
pub fn start_command(o: &StartOptions) -> Result<String, PodError> {
    o.check()?;
    let mut s = START_TEMPLATE.trim_end_matches('\n').to_owned();
    s = s.replace(
        "@VOLUME_PREFLIGHT@\n",
        if o.volume {
            VOLUME_PREFLIGHT
        } else {
            NO_VOLUME_PREFLIGHT
        },
    );
    if o.idle_min == 0 {
        // `idle_watchdog` prints nothing when FV_IDLE_GPU_MIN=0.
        s = s
            .split_once("set -u\n")
            .map(|(_, rest)| format!("set -u\n{rest}"))
            .unwrap_or(s);
    }
    let lpips = if o.lpips { "FV_LPIPS=1" } else { "" };
    for (k, v) in [
        ("@FAMILY@", o.family.clone()),
        ("@TAG@", o.tag.clone()),
        ("@PREFLIGHT@", o.preflight.join(" ")),
        ("@GEN_TIMEOUT@", o.cell_timeout_s.to_string()),
        ("@EXTRA_ENV@", o.extra_env.join(" ")),
        ("@FV_CELLS@", o.cells.join(" ")),
        ("@PROMPTS@", String::new()),
        ("@LPIPS@", lpips.to_owned()),
        ("@IDLE_MIN@", o.idle_min.to_string()),
        ("@GRACE_MIN@", o.idle_grace_min.to_string()),
        ("@NET_BYTES@", o.idle_net_bytes.to_string()),
        ("@MIN_DRIVER@", o.min_driver.to_string()),
        ("@SKIP_TAE@", if o.skip_tae { "1" } else { "0" }.to_owned()),
        ("@RUNNER@", o.runner.clone()),
        ("@CAP_S@", o.cap_s.to_string()),
    ] {
        s = s.replace(k, &v);
    }
    Ok(s)
}

/// `pod up --cells`: every name must be an arm of the tier (a typo or a
/// flag-looking word would otherwise run nothing, silently, or worse).
pub fn check_cells<'a>(
    tier: &str,
    arms: impl IntoIterator<Item = &'a str>,
    cells: &[String],
) -> Result<(), PodError> {
    let arms: Vec<&str> = arms.into_iter().collect();
    match cells.iter().find(|c| !arms.contains(&c.as_str())) {
        Some(c) => Err(PodError::Invalid(format!(
            "--cells `{c}` is not an arm of tier `{tier}`"
        ))),
        None => Ok(()),
    }
}

/// The pods a fv-deploy ledger (`<state>/ledger.tsv`, lines `<UTC>\t<kind>-created
/// <id> …` and `<UTC>\t<kind>-deleted <id> …`) records as created and not
/// since deleted, in creation order: what `fv-lab pod down --from-ledger`
/// deletes. The ledger line is written right after the create, before the
/// backstop and readiness, so a run interrupted at any point after the create
/// leaves its pod here (docs/adr/0023-lab-report-and-ci-bridge.md §4). Only
/// `runpod-pod` lines: fv-lab makes no other kind. A `delete-failed` line
/// keeps the pod listed.
pub fn undeleted_in_ledger(ledger: &str) -> Vec<String> {
    let mut live: Vec<String> = Vec::new();
    for line in ledger.lines() {
        let event = line.split_once('\t').map_or(line, |(_, e)| e);
        let mut words = event.split_whitespace();
        let (Some(what), Some(id)) = (words.next(), words.next()) else {
            continue;
        };
        match what {
            "runpod-pod-created" => {
                if !live.iter().any(|x| x == id) {
                    live.push(id.to_owned());
                }
            }
            "runpod-pod-deleted" => live.retain(|x| x != id),
            _ => {}
        }
    }
    live
}

/// A 7-hex-digit commit (`--sha`).
pub fn check_sha7(sha: &str) -> Result<(), PodError> {
    check_sha7_named("--sha", sha)
}

/// A 7-hex-digit commit given as `what` (a flag or variable, for the error).
pub fn check_sha7_named(what: &str, sha: &str) -> Result<(), PodError> {
    if sha.len() == 7
        && sha
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        Ok(())
    } else {
        Err(PodError::Invalid(format!(
            "{what} `{sha}`: 7 lower-case hex digits"
        )))
    }
}

/// The baseline commit of a pod's run (ADR-0019 §9.2): `--baseline-sha`
/// (`flag`) or one `FV_BASELINE_SHA=<7>` entry of `--extra-env`, not both;
/// 7 hex digits (an empty value is refused); never the run's own commit
/// `sha7` (a byte-identity gate of a build against itself passes whatever it
/// does). A flag is appended to `extra_env`. `needed`: the tier has
/// `bin = "baseline"` arms, so a baseline commit is required.
pub fn baseline_for_pod(
    sha7: &str,
    flag: Option<&str>,
    extra_env: &mut Vec<String>,
    needed: bool,
) -> Result<Option<String>, PodError> {
    const KEY: &str = "FV_BASELINE_SHA=";
    let from_env: Vec<&str> = extra_env
        .iter()
        .filter_map(|e| e.strip_prefix(KEY))
        .collect();
    if from_env.len() > 1 || (flag.is_some() && !from_env.is_empty()) {
        return Err(PodError::Invalid(
            "the baseline commit given twice (--baseline-sha and/or FV_BASELINE_SHA in --extra-env)".into(),
        ));
    }
    let chosen = match (flag, from_env.first()) {
        (Some(f), _) => {
            check_sha7_named("--baseline-sha", f)?;
            Some(f.to_owned())
        }
        (None, Some(v)) => {
            check_sha7_named("--extra-env FV_BASELINE_SHA", v)?;
            Some((*v).to_owned())
        }
        (None, None) => None,
    };
    if let Some(b) = &chosen {
        if b == sha7 {
            return Err(PodError::Invalid(format!(
                "the baseline commit {b} is the run's own commit: a byte-identity gate against itself proves nothing"
            )));
        }
        if flag.is_some() {
            extra_env.push(format!("{KEY}{b}"));
        }
    } else if needed {
        return Err(PodError::Invalid(
            "the tier runs `bin = \"baseline\"` arms: pass --baseline-sha <7>, the baseline commit"
                .into(),
        ));
    }
    Ok(chosen)
}

/// fv-lab's run tag: `<sha>-<MMDDHHMMSS>-<4 hex>` (UTC, and a random
/// suffix). `runpod-http.sh`'s `<sha>-<MMDDHHMM>` repeats within a minute,
/// and two runs sharing a pod name would sweep each other's pod (fv-deploy's
/// exit sweep deletes by exact name); `pod up` also refuses a name that is
/// already live ([`name_taken`]).
pub fn run_tag(sha7: &str, unix: f64, suffix: u16) -> String {
    let (_, m, d, h, mi, sec) = utc_parts(unix);
    format!("{sha7}-{m:02}{d:02}{h:02}{mi:02}{sec:02}-{suffix:04x}")
}

/// Two random bytes from `/dev/urandom`, for [`run_tag`].
pub fn random_suffix() -> Result<u16, PodError> {
    use std::io::Read as _;
    let mut b = [0u8; 2];
    std::fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut b))
        .map_err(|e| PodError::Io {
            path: PathBuf::from("/dev/urandom"),
            why: e.to_string(),
        })?;
    Ok(u16::from_be_bytes(b))
}

/// `fv-lab-<family>-<tag>` (`runpod-http.sh` with `FV_POD_PREFIX=fv-lab`).
pub fn pod_name(family: &str, tag: &str) -> String {
    format!("{POD_PREFIX}{family}-{tag}")
}

/// The `Launch` of `tier` at `sha7`: one pod with the start command, the
/// EU volume at `/workspace` (an `r2` tier: no volume, and any data centre
/// with stock when its region is `any`, ADR-0019 §16.11), the tier's caps
/// under fv-deploy's guards.
pub fn launch(tier: &Tier, sha7: &str, start: &StartOptions) -> Result<Launch, PodError> {
    check_sha7(sha7)?;
    let cmd = start_command(start)?;
    let placement = if tier.weights.mounts_volume() {
        Placement {
            region: Some(tier.region.clone()),
            data_centers: vec![EU_DATA_CENTER.into()],
            volume: Some(VolumeMount {
                id: EU_VOLUME_ID.into(),
                mount_path: POD_VOLUME_MOUNT.into(),
            }),
            cloud: tier.cloud,
        }
    } else {
        // No volume (owner decision 2026-11-30): `any` is no fv-control
        // region and no data centre (Runpod picks one with stock; the pod
        // body carries no `dataCenterIds`); `eu` keeps the EU data centre.
        let any = tier.region == crate::plan::ANY_REGION;
        Placement {
            region: (!any).then(|| tier.region.clone()),
            data_centers: if any {
                Vec::new()
            } else {
                vec![EU_DATA_CENTER.into()]
            },
            volume: None,
            cloud: tier.cloud,
        }
    };
    Ok(Launch {
        schema: LAUNCH_SCHEMA,
        name: pod_name(&tier.name, &start.tag),
        provider: ProviderKind::RunpodPod,
        source: None,
        image: tier.image.image(sha7),
        entrypoint: Vec::new(),
        args: vec!["/bin/bash".into(), "-c".into(), cmd],
        // A `volume+r2` tier's runner fetches the trees the volume lacks, an
        // `r2` tier's every tree: the R2 key as Runpod secret references,
        // never values (ADR-0019 §16).
        env: {
            let mut env = match tier.weights {
                TierWeights::Volume => std::collections::BTreeMap::new(),
                TierWeights::VolumeR2 | TierWeights::R2 => crate::weights::r2_env_refs(),
            };
            // `FV_ORACLE_R2=<up7>` (fv-lab oracle --via r2): the references
            // are fetched from their own bucket with their own key, the
            // Runpod secrets `fv_oracle_r2_*` (never the weights' key;
            // owner 2026-12-02), as references, never values.
            if start
                .extra_env
                .iter()
                .flat_map(|e| e.split_whitespace())
                .any(|e| e.starts_with("FV_ORACLE_R2="))
            {
                env.extend(crate::weights::oracle_r2_env_refs());
            }
            if let Some(d) = start.run_deadline {
                env.insert("FV_RUN_DEADLINE".into(), d.to_string());
            }
            env
        },
        ports: vec!["8000/http".into()],
        gpu: GpuSpec {
            types: vec![tier.gpu.clone()],
            count: tier.gpu_count,
            allowed_cuda: Vec::new(),
            min_cuda: None,
            // The tier's host-RAM floor (`gpu.minRamPerGpu`), when it sets one.
            min_ram_gb: tier.min_ram_gb,
        },
        placement,
        disk: Disk {
            container_gb: tier.container_disk_gb,
            volume_gb: 0,
        },
        weights: tier.weights.launch_source(),
        guards: Guards::all(
            tier.max_usd_per_hr,
            guard::MIN_BALANCE_USD,
            tier.wall_cap_s,
            guard::READY_TIMEOUT_S,
            guard::READY_CYCLES,
        ),
        serverless: None,
    })
}

// ------------------------------------------------------------------ provider

/// Runpod pods whose readiness is the run directory's server: everything is
/// [`Pod`]'s but [`Provider::reach`].
#[derive(Debug)]
pub struct LabPod<'a> {
    pub inner: Pod<'a>,
    pub family: String,
}

impl Provider for LabPod<'_> {
    fn kind(&self) -> ProviderKind {
        self.inner.kind()
    }
    fn offers(&self, q: &OfferQuery) -> Result<Vec<Offer>, ProviderError> {
        self.inner.offers(q)
    }
    fn payload(&self, launch: &Launch) -> Result<Vec<ApiCall>, ProviderError> {
        self.inner.payload(launch)
    }
    fn create(&self, launch: &Launch) -> Result<Instance, ProviderError> {
        self.inner.create(launch)
    }
    fn status(&self, id: &InstanceId) -> Result<InstanceState, ProviderError> {
        self.inner.status(id)
    }
    fn logs(&self, id: &InstanceId, since: Option<&Cursor>) -> Result<LogPage, ProviderError> {
        self.inner.logs(id, since)
    }
    fn destroy(&self, id: &InstanceId) -> Result<(), ProviderError> {
        self.inner.destroy(id)
    }
    fn account(&self) -> Result<Account, ProviderError> {
        self.inner.account()
    }
    fn reach<'b>(
        &'b self,
        instance: &Instance,
        _opts: &ReachOptions<'_>,
    ) -> Result<Box<dyn Reach + 'b>, ProviderError> {
        let base = instance
            .url
            .clone()
            .unwrap_or_else(|| self.inner.api.urls.pod_url(instance.id.as_str()));
        Ok(Box::new(LabReach {
            http: self.inner.api.http(),
            base,
            family: self.family.clone(),
        }))
    }
    fn sweep(
        &self,
        name: &str,
        keep: Option<&InstanceId>,
    ) -> Result<Vec<InstanceId>, ProviderError> {
        self.inner.sweep(name, keep)
    }
    fn bills_at_create(&self) -> bool {
        self.inner.bills_at_create()
    }
}

/// A lab pod's file server through the HTTPS proxy.
pub struct LabReach<'a> {
    pub http: &'a dyn Http,
    pub base: String,
    pub family: String,
}

impl Reach for LabReach<'_> {
    /// Ready when `GET /<family>/` answers 200 (the start command made the
    /// directory before it started the server).
    fn ping(&mut self) -> Probe {
        let url = format!("{}/{}/", self.base, self.family);
        match self
            .http
            .send(&Request::new(Method::Get, &url, Duration::from_secs(30)))
        {
            Ok(r) if r.status == 200 => Probe::Ready,
            Ok(r) => Probe::Down(format!("/{}/ {}", self.family, r.status)),
            Err(e) => Probe::Down(e.to_string()),
        }
    }

    fn call(
        &mut self,
        method: Method,
        path: &str,
        _body: Option<&Value>,
        _stop: &dyn Fn() -> bool,
    ) -> Result<(u16, Value), ProviderError> {
        let url = format!("{}{path}", self.base);
        let r = self
            .http
            .send(&Request::new(method, &url, Duration::from_secs(30)))
            .map_err(|e| ProviderError::Transport {
                what: url.clone(),
                why: e.to_string(),
            })?;
        Ok((r.status, fastvideo_deploy::provider::body_json(&r.body)))
    }
}

// ------------------------------------------------------------------ records

/// What `up` records about a pod (`artifacts/fv-lab/pods/<id>.json`, and
/// `pod.json` in the run directory).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PodRecord {
    pub id: String,
    pub name: String,
    pub family: String,
    pub tag: String,
    pub sha: String,
    pub image: String,
    pub url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usd_per_hr: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_at: Option<f64>,
    pub cap_s: u64,
    /// The tier's host-RAM floor asked for (GB per GPU, `gpu.minRamPerGpu`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_ram_gb: Option<u32>,
    /// What the host gave the pod (the create answer's `memoryInGb`,
    /// `vcpuCount`), when Runpod said.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_gb: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vcpus: Option<f64>,
}

/// The pod records in `dir` (`<state>/pods/*.json`), and one line per file
/// that could not be read or parsed (`<path>: <why>`): skipped, not fatal, so
/// a record of another fv-lab version ([`PodRecord`] refuses unknown fields)
/// or a torn write never stops `pod reap` from reading the rest.
pub fn read_records(dir: &Path) -> (Vec<PodRecord>, Vec<String>) {
    let (mut out, mut skipped) = (Vec::new(), Vec::new());
    let Ok(rd) = std::fs::read_dir(dir) else {
        return (out, skipped);
    };
    let mut paths: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .collect();
    paths.sort();
    for p in paths {
        match std::fs::read_to_string(&p)
            .map_err(|e| e.to_string())
            .and_then(|t| serde_json::from_str::<PodRecord>(&t).map_err(|e| e.to_string()))
        {
            Ok(r) => out.push(r),
            Err(e) => skipped.push(format!("{}: {e}", p.display())),
        }
    }
    (out, skipped)
}

/// Write a pod record (`<state>/pods/<id>.json`, a run's `pod.json`).
pub fn write_record(path: &Path, rec: &PodRecord) -> Result<(), String> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    let text = serde_json::to_string_pretty(rec).map_err(|e| e.to_string())?;
    std::fs::write(path, text + "\n").map_err(|e| format!("{}: {e}", path.display()))
}

/// The steps after a create (its records): when they fail, the pod just
/// created is deleted (`down`) before the error is returned, so no caller
/// is left with a pod it does not know about (review of #216).
pub fn or_delete<T>(
    steps: Result<T, String>,
    id: &str,
    down: impl FnOnce() -> Result<(), String>,
) -> Result<T, String> {
    match steps {
        Ok(t) => Ok(t),
        Err(e) => Err(match down() {
            Ok(()) => format!("{e} (pod {id} deleted)"),
            Err(d) => format!(
                "{e}; and pod {id} could not be deleted: {d} (its backstop deletes it at the cap)"
            ),
        }),
    }
}

/// `artifacts/runpod/<family>/<tag>` under `root`: where `runpod-http.sh`
/// puts a run, so existing summaries and compares read fv-lab runs.
pub fn run_dir(root: &Path, family: &str, tag: &str) -> PathBuf {
    root.join("artifacts/runpod").join(family).join(tag)
}

// ------------------------------------------------------------------ reap

/// An fv-lab pod name, `fv-lab-<tier>-<sha7>-<MMDDHHMMSS>-<4 hex>`, taken apart.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PodName<'a> {
    pub tier: &'a str,
    pub sha: &'a str,
    pub stamp: &'a str,
    pub suffix: &'a str,
}

/// The full fv-lab pattern, or `None`. A `runpod-http.sh` pod made with
/// `FV_POD_PREFIX=fv-lab` (`…-<sha>-<MMDDHHMM>`) does not match.
pub fn parse_pod_name(name: &str) -> Option<PodName<'_>> {
    let rest = name.strip_prefix(POD_PREFIX)?;
    let mut parts = rest.rsplitn(4, '-');
    let suffix = parts.next()?;
    let stamp = parts.next()?;
    let sha = parts.next()?;
    let tier = parts.next()?;
    let hex = |s: &str, n: usize| {
        s.len() == n
            && s.bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    };
    let ok = hex(suffix, 4)
        && stamp.len() == 10
        && stamp.bytes().all(|b| b.is_ascii_digit())
        && hex(sha, 7)
        && crate::plan::is_name(tier);
    ok.then_some(PodName {
        tier,
        sha,
        stamp,
        suffix,
    })
}

/// Whether a live pod (not terminated) already has this exact name.
pub fn name_taken(pods: &[PodListing], name: &str) -> bool {
    pods.iter()
        .any(|p| p.name == name && p.state != InstanceState::Terminated)
}

fn past_cap(p: &PodListing, created: Option<f64>, cap_s: u64, now: f64) -> bool {
    p.state != InstanceState::Terminated
        && created.is_some_and(|t| now - t > (cap_s + REAP_GRACE_S) as f64)
}

/// `pod reap` (the default): the pods this machine's `pod up` recorded
/// (`artifacts/fv-lab/pods/<id>.json`) that are still live and older than
/// their recorded cap plus [`REAP_GRACE_S`]. Nothing else is touched
/// (CLAUDE.md: only pods you created).
pub fn reap_recorded<'a>(
    pods: &'a [PodListing],
    now: f64,
    records: &[PodRecord],
) -> Vec<&'a PodListing> {
    pods.iter()
        .filter(|p| {
            records
                .iter()
                .find(|r| r.id == p.id.as_str())
                .is_some_and(|r| past_cap(p, p.created_at.or(r.created_at), r.cap_s, now))
        })
        .collect()
}

/// `pod reap --account`: every pod whose name is the full fv-lab pattern of a
/// known tier ([`parse_pod_name`]; `caps` maps tier name to its wall cap),
/// older than that cap plus [`REAP_GRACE_S`]. A pod without a readable
/// creation time is never taken.
pub fn reap_account<'a>(
    pods: &'a [PodListing],
    now: f64,
    caps: &[(&str, u64)],
) -> Vec<&'a PodListing> {
    pods.iter()
        .filter(|p| {
            parse_pod_name(&p.name)
                .and_then(|n| caps.iter().find(|(t, _)| *t == n.tier))
                .is_some_and(|(_, cap)| past_cap(p, p.created_at, *cap, now))
        })
        .collect()
}

/// What makes a fetched run a success (`runpod-http.sh run`'s verdicts, made
/// strict): `DONE` says `done <tag>`, `matrix.out` holds `matrix_exit=0` and
/// no other exit, and the host's driver was not too old. The problems; empty
/// when none.
pub fn judge_run(dir: &Path, tag: &str) -> Vec<String> {
    let read = |f: &str| std::fs::read_to_string(dir.join(f)).ok();
    let mut bad = Vec::new();
    match read("DONE") {
        Some(t) if t.lines().next() == Some(format!("done {tag}").as_str()) => {}
        Some(t) => bad.push(format!("DONE says {:?}, not `done {tag}`", t.trim())),
        None => bad.push("no DONE: the run did not finish (or was not fetched)".into()),
    }
    match read("matrix.out") {
        None => bad.push("no matrix.out fetched".into()),
        Some(t) => {
            let exits: Vec<&str> = t
                .lines()
                .filter(|l| l.starts_with("matrix_exit="))
                .collect();
            if exits.is_empty() {
                bad.push("matrix.out has no matrix_exit line".into());
            } else if exits.iter().any(|l| *l != "matrix_exit=0") {
                bad.push(format!(
                    "the runner exited abnormally: {}",
                    exits.join(", ")
                ));
            }
        }
    }
    if let Some(l) = read("box.txt")
        .unwrap_or_default()
        .lines()
        .find(|l| l.starts_with("driver_too_old"))
    {
        bad.push(format!("host driver too old ({l}); rerun"));
    }
    bad
}

// ------------------------------------------------------------------ fetch

/// The `href="…"` targets of a directory listing.
pub fn hrefs(listing: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = listing;
    while let Some(i) = rest.find("href=\"") {
        let after = &rest[i + 6..];
        let Some(j) = after.find('"') else { break };
        out.push(after[..j].to_owned());
        rest = &after[j + 1..];
    }
    out
}

/// One proxy GET (`curl --max-time 30 --fail`).
fn get(http: &dyn Http, url: &str, timeout: Duration) -> Result<Vec<u8>, PodError> {
    let r = http
        .send(&Request::new(Method::Get, url, timeout))
        .map_err(|e| PodError::Fetch {
            url: url.to_owned(),
            why: e.to_string(),
        })?;
    if !r.ok() {
        return Err(PodError::Fetch {
            url: url.to_owned(),
            why: format!("HTTP {}", r.status),
        });
    }
    Ok(r.body)
}

fn get_text(http: &dyn Http, url: &str) -> Option<String> {
    get(http, url, Duration::from_secs(30))
        .ok()
        .map(|b| String::from_utf8_lossy(&b).into_owned())
}

fn save(http: &dyn Http, url: &str, dest: &Path) -> bool {
    match get(http, url, Duration::from_secs(900)) {
        Ok(b) => std::fs::write(dest, b).is_ok(),
        Err(_) => {
            let _ = std::fs::remove_file(dest);
            false
        }
    }
}

/// The run-level files `fetch_results` takes.
pub const RUN_FILES: [&str; 10] = [
    "box.txt",
    "tree.txt",
    "weights.log",
    "matrix.out",
    "live.log",
    "kernels.out",
    "kernels.json",
    "lpips-fetch.log",
    "sysinfo.txt",
    "sampler.log",
];

/// `runpod-http.sh fetch_results`: the run files, then per directory of the
/// run its `summary.json`, `stderr.log`, `stdout.log`, `gpucheck-out/*.json`
/// and every JSON directly in it (benchmark.json, `frames.sha256.json`,
/// compare/, gate/), plus `DONE`. The
/// listing is retried (one failed read once lost a whole run). Returns the
/// directories fetched.
///
/// Beyond the script's fetch (ADR-0019 §11, D1d), the verdict step's files:
/// the run directory's `*.verdict.json`, `*.diff` and `<tier>.arms.json`, and each directory's
/// `*-evidence.log` ([`is_verdict_file`]). `runpod-http.sh` takes them only
/// with `FV_FETCH_TREE=1`.
pub fn fetch_run(
    http: &dyn Http,
    base: &str,
    family: &str,
    tag: &str,
    dest: &Path,
    clock: &dyn Clock,
    log: &dyn LogSink,
) -> Result<Vec<String>, PodError> {
    let ioe = |p: &Path, e: std::io::Error| PodError::Io {
        path: p.to_path_buf(),
        why: e.to_string(),
    };
    std::fs::create_dir_all(dest).map_err(|e| ioe(dest, e))?;
    let run = format!("{base}/{family}/{tag}");
    for f in RUN_FILES {
        save(http, &format!("{run}/{f}"), &dest.join(f));
    }
    // The finish marker, which `judge_run` reads (runpod-http.sh only polls it).
    save(http, &format!("{run}/DONE"), &dest.join("DONE"));
    let mut cells = Vec::new();
    let mut verdicts = Vec::new();
    for attempt in 1..=5 {
        if let Some(l) = get_text(http, &format!("{run}/")) {
            let all = hrefs(&l);
            cells = all
                .iter()
                .filter_map(|h| h.strip_suffix('/').map(str::to_owned))
                .filter(|h| !h.contains('/') && !h.is_empty() && h != "..")
                .collect();
            verdicts = all
                .into_iter()
                .filter(|h| !h.contains('/') && is_verdict_file(h, true))
                .collect();
        }
        if !cells.is_empty() {
            break;
        }
        log.line(&format!(
            "[fv-lab] cell listing empty (attempt {attempt}); retrying"
        ));
        clock.sleep(Duration::from_secs(10));
    }
    for f in &verdicts {
        save(http, &format!("{run}/{f}"), &dest.join(f));
    }
    for cell in &cells {
        let d = dest.join(cell);
        std::fs::create_dir_all(&d).map_err(|e| ioe(&d, e))?;
        for f in ["summary.json", "stderr.log", "stdout.log"] {
            save(http, &format!("{run}/{cell}/{f}"), &d.join(f));
        }
        if let Some(l) = get_text(http, &format!("{run}/{cell}/gpucheck-out/")) {
            for f in hrefs(&l)
                .into_iter()
                .filter(|h| h.ends_with(".json") && !h.contains('/'))
            {
                let g = d.join("gpucheck-out");
                std::fs::create_dir_all(&g).map_err(|e| ioe(&g, e))?;
                save(http, &format!("{run}/{cell}/gpucheck-out/{f}"), &g.join(&f));
            }
        }
        if let Some(l) = get_text(http, &format!("{run}/{cell}/")) {
            for f in hrefs(&l)
                .into_iter()
                .filter(|h| !h.contains('/') && (h.ends_with(".json") || is_verdict_file(h, false)))
            {
                save(http, &format!("{run}/{cell}/{f}"), &d.join(&f));
            }
        }
    }
    log.line(&format!("[fv-lab] results -> {}", dest.display()));
    Ok(cells)
}

/// `FV_FETCH_SKIP`: the relative paths `runpod-http.sh fetch_tree` leaves out
/// (`grep -qE "$FV_FETCH_SKIP" <<<"$rel$e"`), in the subset of extended
/// regular expressions fv-lab reads without a regex engine: alternatives
/// (`|`), each of literal characters (a backslash makes the next
/// non-alphanumeric character literal), `.` for any character, `^` at an
/// alternative's start and `$` at its end. Brackets, groups, repetition,
/// back-references and the GNU escapes (`\d`, `\w`, `\b`, …) are refused, so
/// a pattern either means what grep would match or is an error before any pod
/// exists (docs/adr/0019-fv-lab.md §13). Every skip the repository's scripts
/// and docs pass is in the subset (`/frames/`, `\.cache$`, `png`,
/// `oracle-dump\.tar|/dump/|\.mp4$`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FetchSkip {
    alts: Vec<SkipAlt>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SkipAlt {
    start: bool,
    end: bool,
    /// `None`: `.`, any byte.
    atoms: Vec<Option<u8>>,
}

impl FetchSkip {
    /// Parse a pattern; refuse what the subset does not cover.
    pub fn parse(pattern: &str) -> Result<FetchSkip, String> {
        let refuse = |why: &str| {
            Err(format!(
                "fetch skip `{pattern}`: {why} (fv-lab reads alternatives of literal text, `.`, `\\`-escapes of punctuation, `^` and `$`; docs/dev/fv-lab.md)"
            ))
        };
        let b = pattern.as_bytes();
        let mut alts = Vec::new();
        let mut cur = SkipAlt {
            start: false,
            end: false,
            atoms: Vec::new(),
        };
        let mut i = 0;
        let mut at_start = true;
        while let Some(&c) = b.get(i) {
            match c {
                b'|' => {
                    if cur.atoms.is_empty() && !cur.start && !cur.end {
                        return refuse("an empty alternative matches every path");
                    }
                    alts.push(std::mem::replace(
                        &mut cur,
                        SkipAlt {
                            start: false,
                            end: false,
                            atoms: Vec::new(),
                        },
                    ));
                    at_start = true;
                    i += 1;
                    continue;
                }
                _ if cur.end => return refuse("`$` is only read at the end of an alternative"),
                b'^' if at_start => cur.start = true,
                b'^' => return refuse("`^` is only read at the start of an alternative"),
                b'$' => {
                    if b.get(i + 1).is_some_and(|n| *n != b'|') {
                        return refuse("`$` is only read at the end of an alternative");
                    }
                    cur.end = true;
                }
                b'.' => cur.atoms.push(None),
                b'\\' => {
                    let Some(&n) = b.get(i + 1) else {
                        return refuse("a trailing backslash");
                    };
                    if n.is_ascii_alphanumeric() {
                        return refuse(
                            "a backslash before a letter or digit is a GNU class or back-reference",
                        );
                    }
                    if matches!(n, b'<' | b'>' | b'`' | b'\'') {
                        return refuse("`\\<`, `\\>`, `` \\` `` and `\\'` are GNU anchors");
                    }
                    cur.atoms.push(Some(n));
                    i += 1;
                }
                b'[' | b']' | b'(' | b')' | b'{' | b'}' | b'*' | b'+' | b'?' => {
                    return refuse("brackets, groups and repetition are not read");
                }
                c => cur.atoms.push(Some(c)),
            }
            at_start = false;
            i += 1;
        }
        if cur.atoms.is_empty() && !cur.start && !cur.end {
            return refuse("an empty alternative matches every path");
        }
        alts.push(cur);
        Ok(FetchSkip { alts })
    }

    /// Whether grep -E would match `path` (one line, as bytes).
    pub fn matches(&self, path: &str) -> bool {
        let p = path.as_bytes();
        self.alts.iter().any(|a| {
            let n = a.atoms.len();
            let starts: Vec<usize> = if a.start {
                vec![0]
            } else {
                (0..=p.len()).collect()
            };
            starts.into_iter().any(|s| {
                s + n <= p.len()
                    && (!a.end || s + n == p.len())
                    && a.atoms
                        .iter()
                        .zip(&p[s..s + n])
                        .all(|(atom, c)| atom.is_none_or(|x| x == *c) && *c != b'\n')
            })
        })
    }
}

/// `runpod-http.sh fetch_tree`'s options: `FV_FETCH_SKIP` and
/// `FV_FETCH_MAX_MB` (default 400; 0: no limit, as curl reads it).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeFetch {
    pub skip: Option<FetchSkip>,
    pub max_mb: u64,
}

impl Default for TreeFetch {
    fn default() -> Self {
        TreeFetch {
            skip: None,
            max_mb: 400,
        }
    }
}

/// How deep [`fetch_tree`] descends below the run directory (the deepest
/// run file today is `<arm>/frames/<prompt>/frame-*.png`, three levels).
pub const TREE_DEPTH: usize = 16;

/// `printf '%b' "${e//%/\\x}"`: a listing's href decoded (`%HH`). A `%` not
/// followed by two hex digits, or bytes that are not UTF-8, is refused: the
/// script would write such a name by `printf` rules (`%2` stays, `%Ag` is a
/// one-digit `\xA` then `g`), a server's listing never holds one
/// (`urllib.parse.quote`), and a name fv-lab cannot spell is not guessed.
fn href_name(e: &str) -> Result<String, String> {
    let b = e.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' {
            let v = b
                .get(i + 1..i + 3)
                .and_then(|h| std::str::from_utf8(h).ok())
                .filter(|h| h.bytes().all(|c| c.is_ascii_hexdigit()))
                .and_then(|h| u8::from_str_radix(h, 16).ok())
                .ok_or_else(|| format!("a malformed escape at byte {i}"))?;
            out.push(v);
            i += 3;
            continue;
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8(out).map_err(|_| "not UTF-8 once decoded".to_owned())
}

/// A name that stays one component inside the directory it is joined to.
fn one_component(name: &str) -> bool {
    !name.is_empty() && name != "." && name != ".." && !name.contains(['/', '\\', '\0'])
}

/// A listing entry as [`fetch_tree`] takes it: the local name (a directory
/// keeps the listing's spelling, as the script's `"$dest/${e%/}"`; a file its
/// decoded name) and whether it is a directory; `Err` says why it is refused.
/// Refused: an entry whose spelling or decoded name is empty, `.`, `..`, or
/// holds `/`, `\` or a NUL (an absolute path, `..%2F..`, `%2Fhome%2F…` would
/// otherwise write outside the run's directory, and `./` would recurse
/// forever), and a malformed escape ([`href_name`]).
pub fn tree_entry(e: &str) -> Result<(String, bool), String> {
    let (raw, dir) = match e.strip_suffix('/') {
        Some(r) => (r, true),
        None => (e, false),
    };
    let decoded = href_name(raw)?;
    if !one_component(raw) || !one_component(&decoded) {
        return Err("not a single name inside the run directory".into());
    }
    Ok((if dir { raw.to_owned() } else { decoded }, dir))
}

/// The files [`judge_run`] reads, which the tree fetch takes whatever the
/// skip pattern says: [`RUN_FILES`] and `DONE`.
fn judged_files() -> impl Iterator<Item = &'static str> {
    RUN_FILES.into_iter().chain(["DONE"])
}

/// `FV_FETCH_TREE=1`: `runpod-http.sh fetch_tree`, the whole run directory
/// mirrored from the pod's listing (`<family>/<tag>/`), recursively. Entries
/// `../`, absolute and query hrefs are passed over (as the script does), and
/// so is any entry [`tree_entry`] refuses (logged; the script would follow
/// it); a path (`<family>/<tag>/…`, as the listing spells it) that `skip`
/// matches is not fetched; a file over `max_mb` MiB, or one whose download
/// fails, is left out (`curl --fail --max-filesize … || rm -f`), the size
/// checked while it streams, written under a temporary name and renamed.
///
/// Beyond the script (it must not lose a run that `up --wait` deletes next):
/// the top-level listing is retried 5 times, 10 s apart, as [`fetch_run`]'s;
/// the files [`judge_run`] reads ([`RUN_FILES`], `DONE`) are fetched whatever
/// `skip` matches; a listing that stays empty is an error after those files
/// are fetched. At most [`TREE_DEPTH`] levels. Returns the number of files
/// written.
#[allow(clippy::too_many_arguments)]
pub fn fetch_tree(
    http: &dyn Http,
    base: &str,
    family: &str,
    tag: &str,
    dest: &Path,
    opts: &TreeFetch,
    clock: &dyn Clock,
    log: &dyn LogSink,
) -> Result<usize, PodError> {
    let ioe = |p: &Path, e: std::io::Error| PodError::Io {
        path: p.to_path_buf(),
        why: e.to_string(),
    };
    std::fs::create_dir_all(dest).map_err(|e| ioe(dest, e))?;
    let rel = format!("{family}/{tag}/");
    let mut listing = None;
    for attempt in 1..=5 {
        listing = get_text(http, &format!("{base}/{rel}")).filter(|l| !hrefs(l).is_empty());
        if listing.is_some() {
            break;
        }
        log.line(&format!(
            "[fv-lab] run directory listing empty (attempt {attempt}); retrying"
        ));
        clock.sleep(Duration::from_secs(10));
    }
    let mut n = 0;
    let walked = match &listing {
        Some(l) => tree_dir(http, base, &rel, l, dest, dest, opts, 0, log, &mut n),
        None => Ok(()),
    };
    for f in judged_files() {
        let p = dest.join(f);
        if !p.exists() && save(http, &format!("{base}/{rel}{f}"), &p) {
            n += 1;
        }
    }
    walked?;
    if listing.is_none() {
        return Err(PodError::Fetch {
            url: format!("{base}/{rel}"),
            why: format!(
                "the run directory's listing stayed empty (5 attempts); only {} of the judged files were fetched",
                judged_files().filter(|f| dest.join(f).exists()).count()
            ),
        });
    }
    log.line(&format!("[fv-lab] results -> {}", dest.display()));
    Ok(n)
}

#[allow(clippy::too_many_arguments)]
fn tree_dir(
    http: &dyn Http,
    base: &str,
    rel: &str,
    listing: &str,
    dest: &Path,
    top: &Path,
    opts: &TreeFetch,
    depth: usize,
    log: &dyn LogSink,
    n: &mut usize,
) -> Result<(), PodError> {
    let ioe = |p: &Path, e: std::io::Error| PodError::Io {
        path: p.to_path_buf(),
        why: e.to_string(),
    };
    std::fs::create_dir_all(dest).map_err(|e| ioe(dest, e))?;
    for e in hrefs(listing) {
        if e.is_empty() || e == "../" || e.starts_with('/') || e.starts_with('?') {
            continue;
        }
        let path = format!("{rel}{e}");
        if opts.skip.as_ref().is_some_and(|s| s.matches(&path)) {
            continue;
        }
        let (name, dir) = match tree_entry(&e) {
            Ok(x) => x,
            Err(why) => {
                log.line(&format!("[fv-lab] tree fetch: refused `{path}`: {why}"));
                continue;
            }
        };
        let local = dest.join(&name);
        // One validated component per level: still under the run's directory.
        if !local.starts_with(top) || local.parent() != Some(dest) {
            log.line(&format!(
                "[fv-lab] tree fetch: refused `{path}`: outside the run directory"
            ));
            continue;
        }
        if dir {
            if depth + 1 > TREE_DEPTH {
                log.line(&format!(
                    "[fv-lab] tree fetch: `{path}` is deeper than {TREE_DEPTH} levels; not descended"
                ));
                continue;
            }
            let sub = get_text(http, &format!("{base}/{path}")).unwrap_or_default();
            tree_dir(
                http,
                base,
                &path,
                &sub,
                &local,
                top,
                opts,
                depth + 1,
                log,
                n,
            )?;
            continue;
        }
        let max = if opts.max_mb == 0 {
            u64::MAX
        } else {
            opts.max_mb.saturating_mul(1 << 20)
        };
        let part = dest.join(format!(".{name}.fv-lab-part"));
        let ok = http
            .download_capped(
                &format!("{base}/{path}"),
                &part,
                Duration::from_secs(900),
                max,
            )
            .is_ok()
            && std::fs::rename(&part, &local).is_ok();
        if ok {
            *n += 1;
        } else {
            let _ = std::fs::remove_file(&part);
            let _ = std::fs::remove_file(&local);
        }
    }
    Ok(())
}

/// A file of the verdict step (`plan::Verdict`) the fetch takes: in the run
/// directory (`top`) a verdict (`*.verdict.json`), an evidence diff (`*.diff`)
/// or the run's arm selection (`*.arms.json`); in an arm's directory an
/// evidence file (`*-evidence.log`). And the repeats' (`plan::Repeats`, D1d
/// §15): `hashes.txt` and `determinism.txt` in the run directory, an arm's
/// `hashes.txt` and `digests.txt` (its `hashes.json` is taken as every JSON).
pub fn is_verdict_file(name: &str, top: bool) -> bool {
    if top {
        // `<tier>.arms.json`: the arms the run selected (`run::selection_file`),
        // which `fv-lab gate` reads.
        name.ends_with(".verdict.json")
            || name.ends_with(".diff")
            || name.ends_with(".arms.json")
            || name == "hashes.txt"
            || name == "determinism.txt"
    } else {
        name.ends_with("-evidence.log") || name == "hashes.txt" || name == "digests.txt"
    }
}

/// Why [`wait_done`] stopped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Done {
    /// `DONE` says `done <tag>`.
    Finished,
    /// The pod is gone or stopped before finishing.
    Gone(String),
    /// The wall-clock limit passed.
    Timeout,
    /// Interrupted.
    Interrupted,
}

/// `runpod-http.sh wait_done`: poll `DONE` (it carries the tag, so a proxy
/// error page never reads as finished), print new `live.log` lines, stop
/// when the pod is gone or `limit_s` passed.
#[allow(clippy::too_many_arguments)]
pub fn wait_done(
    http: &dyn Http,
    provider: &dyn Provider,
    id: &InstanceId,
    base: &str,
    family: &str,
    tag: &str,
    limit_s: u64,
    clock: &dyn Clock,
    log: &dyn LogSink,
    interrupted: &dyn Fn() -> bool,
) -> Done {
    let t0 = clock.now();
    let run = format!("{base}/{family}/{tag}");
    let mut last = String::new();
    loop {
        if interrupted() {
            return Done::Interrupted;
        }
        if get_text(http, &format!("{run}/DONE"))
            .is_some_and(|t| t.lines().next() == Some(format!("done {tag}").as_str()))
        {
            return Done::Finished;
        }
        if let Ok(s @ (InstanceState::Terminated | InstanceState::Exited)) = provider.status(id) {
            return Done::Gone(format!("{id} is {s:?} before finishing"));
        }
        if let Some(cur) = get_text(http, &format!("{run}/live.log"))
            .and_then(|t| t.lines().last().map(str::to_owned))
        {
            if !cur.is_empty() && cur != last {
                log.line(&format!("[fv-lab] pod: {cur}"));
                last = cur;
            }
        }
        if clock.now() - t0 >= limit_s as f64 {
            return Done::Timeout;
        }
        clock.sleep(Duration::from_secs(30));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_baseline_commit_of_a_pod_fails_closed() {
        let mut env = vec!["FASTVIDEO_TEST_X=1".to_owned()];
        assert_eq!(
            baseline_for_pod("1234567", Some("7654321"), &mut env, true).unwrap(),
            Some("7654321".to_owned())
        );
        assert_eq!(env, ["FASTVIDEO_TEST_X=1", "FV_BASELINE_SHA=7654321"]);
        let mut via_env = vec!["FV_BASELINE_SHA=7654321".to_owned()];
        assert!(baseline_for_pod("1234567", None, &mut via_env, true).is_ok());
        assert_eq!(via_env.len(), 1);
        let err = |sha: &str, flag: Option<&str>, env: &[&str], needed: bool| {
            let mut e: Vec<String> = env.iter().map(|s| (*s).to_owned()).collect();
            baseline_for_pod(sha, flag, &mut e, needed)
                .unwrap_err()
                .to_string()
        };
        assert!(err("1234567", Some("1234567"), &[], true).contains("own commit"));
        assert!(err("1234567", None, &["FV_BASELINE_SHA=1234567"], true).contains("own commit"));
        assert!(err("1234567", None, &["FV_BASELINE_SHA="], true)
            .contains("--extra-env FV_BASELINE_SHA ``"));
        assert!(err("1234567", None, &["FV_BASELINE_SHA=main"], false).contains("7 lower-case hex"));
        assert!(err("1234567", Some("xyz"), &[], true).contains("--baseline-sha `xyz`"));
        assert!(err(
            "1234567",
            Some("7654321"),
            &["FV_BASELINE_SHA=7654321"],
            true
        )
        .contains("twice"));
        assert!(err("1234567", None, &[], true).contains("--baseline-sha <7>"));
        assert_eq!(
            baseline_for_pod("1234567", None, &mut Vec::new(), false).unwrap(),
            None
        );
    }
    use crate::plan::Tiers;

    const TIERS: &str = r#"
schema = 1
[[tier]]
name = "rtx6000"
description = "d"
provider = "runpod-pod"
gpu = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
gpu_count = 1
region = "eu"
image = "runtime"
max_usd_per_hr = 2.5
wall_cap_s = 14400
cell_timeout_s = 3600
container_disk_gb = 120
weights = "volume"
preflight = ["sol-h3"]
tae = true
cells = ["c"]
"#;

    fn tier() -> Tier {
        Tiers::parse(TIERS, "t").unwrap().tiers.remove(0)
    }

    #[test]
    fn the_launch_passes_fv_deploys_guards() {
        let t = tier();
        let o = StartOptions::for_tier(&t, "abcdef1-10241200");
        let l = launch(&t, "abcdef1", &o).unwrap();
        assert_eq!(l.name, "fv-lab-rtx6000-abcdef1-10241200");
        assert_eq!(
            l.image,
            "ghcr.io/zaitrarrio/fastvideo-rs-runtime:sha-abcdef1"
        );
        assert!(guard::check_guards(&l.guards).is_ok());
        assert_eq!(guard::check_region(&l), Ok(()));
        assert!(l.args[2]
            .contains("/opt/fastvideo-rs/target/release/fv-lab run rtx6000 >\"$OUT/matrix.out\""));
        assert!(l.args[2].contains("verify-weights.sh sol-h3 >"));
        assert!(launch(&t, "ABCDEF1", &o).is_err());
        assert!(launch(&t, "abcdef", &o).is_err());
        assert!(l.env.is_empty(), "a volume tier's pod carries no env");
        assert_eq!(l.gpu.min_ram_gb, None, "no floor unless the tier sets one");
    }

    /// A tier's `min_ram_gb` is the pod body's `gpu.minRamPerGpu`, and nothing
    /// else of the body changes; without it the body has no such field.
    #[test]
    fn a_tiers_host_ram_floor_is_the_pods_min_ram_per_gpu() {
        use fastvideo_deploy::provider::runpod::pod_create_body;
        let t = tier();
        let o = StartOptions::for_tier(&t, "abcdef1-10241200");
        let plain = pod_create_body(&launch(&t, "abcdef1", &o).unwrap());
        assert!(plain["gpu"].get("minRamPerGpu").is_none());
        let t = Tiers::parse(
            &TIERS.replace(
                "container_disk_gb = 120",
                "container_disk_gb = 120\nmin_ram_gb = 192",
            ),
            "t",
        )
        .unwrap()
        .tiers
        .remove(0);
        assert_eq!(t.min_ram_gb, Some(192));
        let l = launch(&t, "abcdef1", &o).unwrap();
        assert_eq!(guard::check_min_ram(&l), Ok(()));
        let mut body = pod_create_body(&l);
        assert_eq!(body["gpu"]["minRamPerGpu"], serde_json::json!(192));
        body["gpu"]
            .as_object_mut()
            .map(|m| m.remove("minRamPerGpu"));
        assert_eq!(body, plain);
    }

    #[test]
    fn a_volume_r2_launch_carries_the_r2_key_as_secret_references_only() {
        let t = Tier {
            weights: TierWeights::VolumeR2,
            ..tier()
        };
        let o = StartOptions::for_tier(&t, "abcdef1-10241200");
        let l = launch(&t, "abcdef1", &o).unwrap();
        // The volume is mounted as on a volume tier, and the start command
        // is the same but for the idle watchdog's limits: an R2 fetch keeps
        // the GPU at 0 % for up to apt + one fetch cap (85 min at 3600 s).
        assert_eq!(l.weights, fastvideo_deploy::provider::WeightsSource::Volume);
        assert!(l.placement.volume.is_some());
        assert_eq!((o.idle_min, o.idle_grace_min), (85, 85));
        let v = tier();
        let vo = StartOptions::for_tier(&v, "abcdef1-10241200");
        assert_eq!((vo.idle_min, vo.idle_grace_min), (10, 30));
        let vl = launch(&v, "abcdef1", &vo).unwrap();
        assert_eq!(
            l.args[2].replace(
                "lim=85; [ \"$used\" = 1 ] && lim=85",
                "lim=30; [ \"$used\" = 1 ] && lim=10"
            ),
            vl.args[2]
        );
        assert!(vl.env.is_empty());
        assert_eq!(
            l.env.keys().map(String::as_str).collect::<Vec<_>>(),
            [
                "FV_WEIGHTS_R2_ACCESS_KEY_ID",
                "FV_WEIGHTS_R2_SECRET_ACCESS_KEY"
            ]
        );
        assert!(l
            .env
            .values()
            .all(|v| v.starts_with("{{ RUNPOD_SECRET_fv_r2_") && v.ends_with(" }}")));
        assert_eq!(guard::check_env(&l, |s| s.contains("rpa_key")), Ok(()));
        // `pod up` adds the run's deadline (any tier), a plain number.
        let mut o = o;
        o.run_deadline = Some(1_900_000_000);
        let l = launch(&t, "abcdef1", &o).unwrap();
        assert_eq!(l.env["FV_RUN_DEADLINE"], "1900000000");
        let vo = StartOptions {
            run_deadline: Some(5),
            ..vo
        };
        assert_eq!(
            launch(&v, "abcdef1", &vo)
                .unwrap()
                .env
                .into_iter()
                .collect::<Vec<_>>(),
            [("FV_RUN_DEADLINE".to_owned(), "5".to_owned())]
        );
    }

    /// `FV_ORACLE_R2=<up7>` (`fv-lab oracle --via r2`, owner 2026-12-02): the
    /// runtime pod also gets the oracle references' own key as Runpod secret
    /// references (`fv_oracle_r2_*`), beside the weights' R2 key; without it
    /// (the live flow) it does not.
    #[test]
    fn an_oracle_r2_launch_carries_the_oracle_key_as_secret_references_only() {
        let t = Tier {
            weights: TierWeights::R2,
            region: "any".into(),
            preflight: Vec::new(),
            ..tier()
        };
        let mut o = StartOptions::for_tier(&t, "abcdef1-10241200");
        assert_eq!(
            launch(&t, "abcdef1", &o).unwrap().env,
            crate::weights::r2_env_refs()
        );
        o.extra_env = vec![
            "FV_ORACLE_R2=1234567".into(),
            "FV_ORACLE_R2_BUCKET=fv-oracle-test".into(),
        ];
        let l = launch(&t, "abcdef1", &o).unwrap();
        let mut want = crate::weights::r2_env_refs();
        want.extend(crate::weights::oracle_r2_env_refs());
        assert_eq!(l.env, want);
        assert!(l
            .env
            .iter()
            .filter(|(k, _)| k.starts_with("FV_ORACLE_R2_"))
            .all(|(_, v)| v.starts_with("{{ RUNPOD_SECRET_fv_oracle_r2_") && v.ends_with(" }}")));
    }

    /// An `r2` tier's launch (ADR-0019 §16.11, owner 2026-11-30): no volume,
    /// weights source `r2`, no data centre when its region is `any` (the pod
    /// body then has no `mounts` and no `dataCenterIds`: Runpod picks any
    /// with stock), the EU data centre when it is `eu`; the R2 key as secret
    /// references and the R2 idle limits as on a `volume+r2` tier; the start
    /// command without the volume's tree listing and preflight, else the
    /// same; fv-deploy's region guard passes it.
    #[test]
    fn an_r2_launch_mounts_no_volume_and_takes_any_data_centre() {
        use fastvideo_deploy::provider::runpod::pod_create_body;
        let t = Tier {
            weights: TierWeights::R2,
            region: "any".into(),
            preflight: Vec::new(),
            ..tier()
        };
        let o = StartOptions::for_tier(&t, "abcdef1-10241200");
        assert!(!o.volume);
        assert_eq!((o.idle_min, o.idle_grace_min), (85, 85));
        let l = launch(&t, "abcdef1", &o).unwrap();
        assert_eq!(l.weights, fastvideo_deploy::provider::WeightsSource::R2);
        assert_eq!(l.placement.volume, None);
        assert_eq!(l.placement.region, None);
        assert!(l.placement.data_centers.is_empty());
        assert_eq!(guard::check_region(&l), Ok(()));
        assert!(guard::check_guards(&l.guards).is_ok());
        let body = pod_create_body(&l);
        assert!(body.get("mounts").is_none(), "{body}");
        assert!(body.get("dataCenterIds").is_none(), "{body}");
        assert_eq!(
            l.env.keys().map(String::as_str).collect::<Vec<_>>(),
            [
                "FV_WEIGHTS_R2_ACCESS_KEY_ID",
                "FV_WEIGHTS_R2_SECRET_ACCESS_KEY"
            ]
        );
        assert!(l
            .env
            .values()
            .all(|v| v.starts_with("{{ RUNPOD_SECRET_fv_r2_") && v.ends_with(" }}")));
        let cmd = &l.args[2];
        assert!(!cmd.contains("/workspace/weights"), "{cmd}");
        assert!(!cmd.contains("verify-weights.sh"), "{cmd}");
        assert!(!cmd.contains("PREFLIGHT@"), "{cmd}");
        assert!(cmd.contains("fetch-tae.sh"), "the TAE fetch stays: {cmd}");
        assert!(cmd.contains("fv-lab run rtx6000 >\"$OUT/matrix.out\""));
        // The same command as the volume+r2 tier's but for that block.
        let vr2 = Tier {
            weights: TierWeights::VolumeR2,
            ..tier()
        };
        let vl = launch(
            &vr2,
            "abcdef1",
            &StartOptions::for_tier(&vr2, "abcdef1-10241200"),
        )
        .unwrap();
        assert_eq!(
            cmd.replace(
                NO_VOLUME_PREFLIGHT,
                &VOLUME_PREFLIGHT.replace("@PREFLIGHT@", "sol-h3")
            ),
            vl.args[2]
        );
        // `eu`: the EU data centre, still no volume.
        let eu = Tier {
            region: "eu".into(),
            ..t.clone()
        };
        let l = launch(
            &eu,
            "abcdef1",
            &StartOptions::for_tier(&eu, "abcdef1-10241200"),
        )
        .unwrap();
        assert_eq!(l.placement.region.as_deref(), Some("eu"));
        assert_eq!(l.placement.data_centers, ["EU-RO-1"]);
        assert_eq!(l.placement.volume, None);
        assert_eq!(guard::check_region(&l), Ok(()));
        assert_eq!(
            pod_create_body(&l)["dataCenterIds"],
            serde_json::json!(["EU-RO-1"])
        );
        assert!(pod_create_body(&l).get("mounts").is_none());
    }

    #[test]
    fn the_driver_stops_waiting_in_time_to_fetch_and_the_runner_before_it() {
        assert_eq!(wait_limit_s(14_400, 0.0), 13_500);
        assert_eq!(wait_limit_s(14_400, 600.0), 12_900);
        assert_eq!(wait_limit_s(14_400, 20_000.0), 0);
        assert_eq!(wait_limit_s(600, 0.0), 0);
        // The runner's deadline is 5 minutes before the driver gives up.
        assert_eq!(RUN_DEADLINE_RESERVE_S, FETCH_RESERVE_S + 300);
    }

    #[test]
    fn start_options_refuse_shell_text() {
        let t = tier();
        let mut o = StartOptions::for_tier(&t, "abcdef1-1");
        o.extra_env = vec!["FASTVIDEO_TEST_X=1".into()];
        assert!(start_command(&o)
            .unwrap()
            .contains("env FASTVIDEO_TEST_X=1 FV_WORK=/workspace"));
        for bad in ["X=$(id)", "x=1", "X=a b", "X"] {
            o.extra_env = vec![bad.into()];
            assert!(start_command(&o).is_err(), "{bad}");
        }
        o.extra_env.clear();
        o.cells = vec!["a\"b".into()];
        assert!(start_command(&o).is_err());
        o.cells.clear();
        o.idle_min = 0;
        assert!(start_command(&o).unwrap().starts_with("set -u\n"));
    }

    #[test]
    fn every_pod_deletes_itself_at_its_wall_cap() {
        let t = tier();
        let mut o = StartOptions::for_tier(&t, "abcdef1-1");
        assert_eq!(o.cap_s, t.wall_cap_s);
        // The self-delete is GraphQL podTerminate with the pod-scoped key: Runpod
        // refuses that key a REST DELETE (HTTP 403, ADR-0023 §4). Success is an
        // HTTP 200 without "errors"; anything else is retried.
        let graphql = r#"-X POST https://api.runpod.io/graphql"#;
        let mutation = r#"--data "{\"query\":\"mutation { podTerminate(input: {podId: \\\"$RUNPOD_POD_ID\\\"}) }\"}""#;
        let success = r#"[ "$_fvsd_code" = 200 ] && ! grep -q '"errors"' "$1.resp" 2>/dev/null && _fvsd_ok=0"#;
        // The key reaches curl on stdin, never in its argv; the answer file is removed.
        let key_on_stdin = r#"printf 'Authorization: Bearer %s\n' "$RUNPOD_API_KEY" | curl "#;
        for idle in [10, 0] {
            o.idle_min = idle;
            let s = start_command(&o).unwrap();
            let cap = format!("    sleep {}\n    while :; do", t.wall_cap_s);
            let at = s.find(&cap).expect("the cap watchdog");
            // Started before anything that can block (the server, the run).
            assert!(at < s.find("fv-gpucheck serve").unwrap());
            assert!(
                s.contains("      fv_self_delete /tmp/cap-watchdog.log && break\n      sleep 60\n")
            );
            // One definition per watchdog (the idle one only when it runs).
            let defs = if idle == 0 { 1 } else { 2 };
            assert_eq!(s.matches(graphql).count(), defs, "idle {idle}");
            assert_eq!(s.matches(mutation).count(), defs, "idle {idle}");
            assert_eq!(s.matches(success).count(), defs, "idle {idle}");
            assert_eq!(s.matches(key_on_stdin).count(), defs, "idle {idle}");
            assert_eq!(s.matches(" -H @- ").count(), defs, "idle {idle}");
            assert_eq!(s.matches(r#"rm -f "$1.resp""#).count(), defs, "idle {idle}");
            assert!(!s.contains("Bearer $RUNPOD_API_KEY"));
            if idle != 0 {
                assert!(s.contains("      fv_self_delete /tmp/idle-watchdog.log\n"));
            }
            // No REST delete anywhere (it never worked with the pod's key).
            assert!(!s.contains("rest.runpod.io"));
            assert!(!s.contains("-X DELETE"));
            assert!(!s.contains("@CAP_S@"));
        }
        o.cap_s = 0;
        assert!(start_command(&o).is_err());
    }

    #[test]
    fn cells_must_be_arms_of_the_tier() {
        let arms = ["sol-h3", "ltx25-distill-sol"];
        assert!(check_cells("gold", arms, &["sol-h3".into()]).is_ok());
        assert!(check_cells("gold", arms, &[]).is_ok());
        for bad in ["--state-dir", "x", "sol-h3 "] {
            assert!(check_cells("gold", arms, &[bad.into()]).is_err(), "{bad}");
        }
    }

    #[test]
    fn the_ledger_lists_pods_created_and_not_deleted() {
        let ledger = "2026-10-24T21:00:00Z\trunpod-pod-created aaa fv-lab-gold-x gpu=G image=I\n\
            2026-10-24T21:00:01Z\trunpod-pod-created bbb fv-lab-gold-y gpu=G image=I\n\
            2026-10-24T21:00:02Z\trunpod-pod-delete-failed bbb over-cap\n\
            2026-10-24T21:00:03Z\trunpod-pod-created ccc fv-lab-gold-z gpu=G image=I\n\
            2026-10-24T21:00:04Z\trunpod-pod-deleted aaa down\n\
            2026-10-24T21:00:05Z\trunpod-serverless-created ddd ep gpu=G image=I\n\
            garbage\n";
        assert_eq!(undeleted_in_ledger(ledger), ["bbb", "ccc"]);
        assert!(undeleted_in_ledger("").is_empty());
        // Created again after a delete (an id is never reused, but the order holds).
        let again =
            "t\trunpod-pod-created a n\nt\trunpod-pod-deleted a x\nt\trunpod-pod-created a n\n";
        assert_eq!(undeleted_in_ledger(again), ["a"]);
    }

    #[test]
    fn tags_are_unique_per_second_and_suffix() {
        // 2026-10-24 12:05:09 UTC.
        let t = 1_792_843_509.0;
        assert_eq!(run_tag("abcdef1", t, 0x00af), "abcdef1-1024120509-00af");
        assert_ne!(run_tag("abcdef1", t, 1), run_tag("abcdef1", t, 2));
        assert_ne!(run_tag("abcdef1", t, 1), run_tag("abcdef1", t + 1.0, 1));
        let n = pod_name("sol-h3x", &run_tag("abcdef1", t, 0xbeef));
        assert_eq!(
            parse_pod_name(&n),
            Some(PodName {
                tier: "sol-h3x",
                sha: "abcdef1",
                stamp: "1024120509",
                suffix: "beef"
            })
        );
        // runpod-http.sh's names (FV_POD_PREFIX=fv-lab) and others never parse.
        for other in [
            "fv-lab-rtx6000-abcdef1-10241205",
            "fv-rtx6000-abcdef1-1024120509-beef",
            "fv-lab-rtx6000-ABCDEF1-1024120509-beef",
            "fv-lab-rtx6000-abcdef1-1024120509-xyz1",
            "fv-lab--abcdef1-1024120509-beef",
        ] {
            assert_eq!(parse_pod_name(other), None, "{other}");
        }
        assert!(random_suffix().is_ok());
    }

    fn listing(id: &str, name: &str, created: Option<f64>, state: InstanceState) -> PodListing {
        PodListing {
            id: InstanceId::new(id),
            name: name.into(),
            state,
            created_at: created,
            usd_per_hr: None,
        }
    }

    #[test]
    fn a_live_pod_with_the_name_blocks_a_create() {
        let pods = vec![
            listing("a", "fv-lab-x", Some(0.0), InstanceState::Running),
            listing("b", "fv-lab-y", Some(0.0), InstanceState::Terminated),
        ];
        assert!(name_taken(&pods, "fv-lab-x"));
        assert!(!name_taken(&pods, "fv-lab-y"));
        assert!(!name_taken(&pods, "fv-lab-z"));
    }

    fn record(id: &str, cap_s: u64, created: Option<f64>) -> PodRecord {
        PodRecord {
            id: id.into(),
            name: format!("fv-lab-rtx6000-{id}"),
            family: "rtx6000".into(),
            tag: "t".into(),
            sha: "abcdef1".into(),
            image: "i".into(),
            url: "u".into(),
            gpu: None,
            usd_per_hr: None,
            created_at: created,
            cap_s,
            min_ram_gb: None,
            memory_gb: None,
            vcpus: None,
        }
    }

    /// An unreadable record (another version's field, a torn write) is
    /// skipped and named; the others are read.
    #[test]
    fn read_records_skips_what_it_cannot_read() {
        let dir = std::env::temp_dir().join(format!("fv-lab-records-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let good = record("p1", 3600, Some(1.0));
        std::fs::write(dir.join("p1.json"), serde_json::to_string(&good).unwrap()).unwrap();
        let mut newer = serde_json::to_value(record("p2", 3600, None)).unwrap();
        newer["field_of_a_later_version"] = serde_json::json!(1);
        std::fs::write(dir.join("p2.json"), newer.to_string()).unwrap();
        std::fs::write(dir.join("p3.json"), "{\"id\":").unwrap();
        std::fs::write(dir.join("notes.txt"), "not a record").unwrap();
        let (records, skipped) = read_records(&dir);
        assert_eq!(records, [good]);
        assert_eq!(skipped.len(), 2, "{skipped:?}");
        assert!(skipped[0].contains("p2.json") && skipped[0].contains("field_of_a_later_version"));
        assert!(skipped[1].contains("p3.json"));
        assert_eq!(read_records(&dir.join("none")), (Vec::new(), Vec::new()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reap_by_default_takes_only_recorded_pods_past_their_cap() {
        let now = 100_000.0;
        let old = Some(now - 14_400.0 - 601.0);
        let n = |i: u16| pod_name("rtx6000", &format!("abcdef1-1024120509-{i:04x}"));
        let pods = vec![
            listing("mine-old", &n(1), old, InstanceState::Running),
            listing(
                "mine-young",
                &n(2),
                Some(now - 14_400.0),
                InstanceState::Running,
            ),
            listing("theirs-old", &n(3), old, InstanceState::Running),
            listing("mine-no-time", &n(4), None, InstanceState::Running),
            listing("mine-gone", &n(5), old, InstanceState::Terminated),
        ];
        let records = vec![
            record("mine-old", 14_400, None),
            record("mine-young", 14_400, None),
            record("mine-no-time", 14_400, old),
            record("mine-gone", 14_400, None),
        ];
        let r: Vec<&str> = reap_recorded(&pods, now, &records)
            .iter()
            .map(|p| p.id.as_str())
            .collect();
        // Another session's pod is never taken; the record's own creation time
        // stands in for a missing createdAt.
        assert_eq!(r, ["mine-old", "mine-no-time"]);
    }

    #[test]
    fn reap_account_needs_the_full_pattern_of_a_known_tier() {
        let now = 100_000.0;
        let old = Some(now - 20_000.0);
        let pods = vec![
            listing(
                "a",
                "fv-lab-rtx6000-abcdef1-1024120509-0001",
                old,
                InstanceState::Running,
            ),
            // runpod-http.sh with FV_POD_PREFIX=fv-lab: it may carry a cap over 4 h.
            listing(
                "b",
                "fv-lab-rtx6000-abcdef1-10241205",
                old,
                InstanceState::Running,
            ),
            listing(
                "c",
                "fv-lab-unknown-abcdef1-1024120509-0001",
                old,
                InstanceState::Running,
            ),
            listing("d", "fv-serve-x", old, InstanceState::Running),
            listing(
                "e",
                "fv-lab-rtx6000-abcdef1-1024120509-0002",
                None,
                InstanceState::Running,
            ),
            listing(
                "f",
                "fv-lab-rtx6000-abcdef1-1024120509-0003",
                Some(now - 100.0),
                InstanceState::Running,
            ),
        ];
        let r: Vec<&str> = reap_account(&pods, now, &[("rtx6000", 14_400)])
            .iter()
            .map(|p| p.id.as_str())
            .collect();
        assert_eq!(r, ["a"]);
    }

    #[test]
    fn a_run_is_good_only_with_done_and_matrix_exit_zero() {
        let d = std::env::temp_dir().join(format!("fv-lab-judge-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let w = |f: &str, t: &str| std::fs::write(d.join(f), t).unwrap();
        assert_eq!(judge_run(&d, "t1").len(), 2, "nothing fetched");
        w("DONE", "done t1\n");
        assert!(judge_run(&d, "t1")[0].contains("no matrix.out"));
        w("matrix.out", "log\n");
        assert!(judge_run(&d, "t1")[0].contains("no matrix_exit"));
        w("matrix.out", "log\nmatrix_exit=2\n");
        assert!(judge_run(&d, "t1")[0].contains("abnormally"));
        w("matrix.out", "log\nmatrix_exit=0\n");
        assert!(judge_run(&d, "t1").is_empty());
        w("DONE", "done other\n");
        assert!(judge_run(&d, "t1")[0].contains("not `done t1`"));
        w("DONE", "done t1\n");
        w("box.txt", "x\ndriver_too_old=570\n");
        assert!(judge_run(&d, "t1")[0].contains("driver too old"));
        let _ = std::fs::remove_dir_all(&d);
    }

    struct Files(std::collections::BTreeMap<String, String>);

    impl Http for Files {
        fn send(
            &self,
            req: &Request,
        ) -> Result<fastvideo_deploy::boot::sys::Response, fastvideo_deploy::boot::sys::SysError>
        {
            let self_listing = req
                .url
                .ends_with("/a/")
                .then(|| "<a href=\"a/\">a/</a>".to_owned());
            Ok(match self.0.get(&req.url).cloned().or(self_listing) {
                Some(b) => fastvideo_deploy::boot::sys::Response {
                    status: 200,
                    body: b.into_bytes(),
                },
                None => fastvideo_deploy::boot::sys::Response {
                    status: 404,
                    body: Vec::new(),
                },
            })
        }
        fn download(
            &self,
            url: &str,
            dest: &Path,
            _: Duration,
        ) -> Result<u64, fastvideo_deploy::boot::sys::SysError> {
            let body = self.0.get(url).cloned().or_else(|| {
                // `…/a/a/…/`: a directory that lists itself, at any depth.
                url.ends_with("/a/")
                    .then(|| "<a href=\"a/\">a/</a>".to_owned())
            });
            match body {
                Some(b) => {
                    std::fs::write(dest, &b)
                        .map_err(|e| fastvideo_deploy::boot::sys::SysError::io(dest, e))?;
                    Ok(b.len() as u64)
                }
                None => Err(fastvideo_deploy::boot::sys::SysError::Status {
                    url: url.into(),
                    status: 404,
                }),
            }
        }
    }

    struct Still;
    impl Clock for Still {
        fn now(&self) -> f64 {
            0.0
        }
        fn sleep(&self, _: Duration) {}
    }
    struct Quiet;
    impl LogSink for Quiet {
        fn line(&self, _: &str) {}
    }

    #[test]
    fn fetch_takes_done_summaries_and_the_frames_digest_but_not_frames() {
        let run = "https://p/rtx6000/t1";
        let files: std::collections::BTreeMap<String, String> = [
            (format!("{run}/DONE"), "done t1\n"),
            (format!("{run}/matrix.out"), "matrix_exit=0\n"),
            (
                format!("{run}/"),
                "<a href=\"a/\">a/</a><a href=\"live.log\">l</a><a href=\"fam-c.verdict.json\">v</a><a href=\"c.evidence.diff\">d</a><a href=\"baseline-fetch.log\">b</a><a href=\"rtx6000.arms.json\">s</a>",
            ),
            (
                format!("{run}/a/"),
                "<a href=\"summary.json\">s</a><a href=\"frames.sha256.json\">f</a><a href=\"benchmark.json\">b</a><a href=\"frames/\">d</a><a href=\"cache-evidence.log\">e</a><a href=\"other.log\">o</a>",
            ),
            (format!("{run}/fam-c.verdict.json"), "{\"verdict\":\"pass\"}"),
            (format!("{run}/c.evidence.diff"), ""),
            (format!("{run}/baseline-fetch.log"), "x"),
            (format!("{run}/rtx6000.arms.json"), "{\"arms\":[\"a\"]}"),
            (format!("{run}/a/cache-evidence.log"), "h3 teacache step 0\n"),
            (format!("{run}/a/other.log"), "x"),
            (format!("{run}/a/summary.json"), "{\"exit\":0}"),
            (format!("{run}/a/frames.sha256.json"), "{\"arm\":\"a\"}"),
            (format!("{run}/a/benchmark.json"), "{}"),
            (format!("{run}/a/frames/frame-000.png"), "png"),
        ]
        .into_iter()
        .map(|(k, v)| (k, v.to_owned()))
        .collect();
        let dest = std::env::temp_dir().join(format!("fv-lab-fetch-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dest);
        let cells = fetch_run(
            &Files(files),
            "https://p",
            "rtx6000",
            "t1",
            &dest,
            &Still,
            &Quiet,
        )
        .unwrap();
        assert_eq!(cells, ["a"]);
        for f in [
            "DONE",
            "matrix.out",
            "a/summary.json",
            "a/frames.sha256.json",
            "a/benchmark.json",
            // The verdict step's files (D1d).
            "fam-c.verdict.json",
            "c.evidence.diff",
            "a/cache-evidence.log",
            "rtx6000.arms.json",
        ] {
            assert!(dest.join(f).is_file(), "{f}");
        }
        assert!(!dest.join("a/frames").exists());
        assert!(!dest.join("baseline-fetch.log").exists());
        assert!(!dest.join("a/other.log").exists());
        assert!(judge_run(&dest, "t1").is_empty());
        let _ = std::fs::remove_dir_all(&dest);
    }

    #[test]
    fn the_fetch_skip_is_greps_ere_subset() {
        let m = |pat: &str, path: &str| FetchSkip::parse(pat).unwrap().matches(path);
        assert!(m("/frames/", "b4a/t1/arm/frames/"));
        assert!(!m("/frames/", "b4a/t1/arm/frames.sha256.json"));
        assert!(m(r"\.cache$", "h3/t1/a/h3.cache"));
        assert!(!m(r"\.cache$", "h3/t1/a/h3.cache.json"));
        assert!(m("png", "x/t/a/frames/f.png"));
        let o = r"oracle-dump\.tar|/dump/|\.mp4$";
        assert!(m(o, "o/t/oracle-dump.tar"));
        assert!(!m(o, "o/t/oracle-dumpXtar"));
        assert!(m(o, "o/t/a/dump/"));
        assert!(m(o, "o/t/a/out.mp4"));
        assert!(!m(o, "o/t/a/out.mp4.json"));
        assert!(m("^fam/", "fam/t/x"));
        assert!(!m("^am/", "fam/t/x"));
        assert!(m("a.c", "xabcx"));
        assert!(!m("a.c", "ac"));
        for bad in [
            "", "a|", "|a", "[ab]", "a*", "(a)", "a+", "a?", "a{2}", r"\d", "a$b", "a^b", "a\\",
            r"\<a", r"a\>", r"\`a", r"a\'",
        ] {
            assert!(FetchSkip::parse(bad).is_err(), "{bad:?}");
        }
        assert_eq!(href_name("my%20file").unwrap(), "my file");
        for bad in ["my%2", "%Ag", "%e9"] {
            assert!(href_name(bad).is_err(), "{bad}");
        }
    }

    struct Lines(std::sync::Mutex<Vec<String>>);
    impl LogSink for Lines {
        fn line(&self, s: &str) {
            self.0.lock().unwrap().push(s.to_owned());
        }
    }

    fn files(items: Vec<(String, String)>) -> Files {
        Files(items.into_iter().collect())
    }

    fn dir_listing(entries: &[&str]) -> String {
        entries
            .iter()
            .map(|e| format!("<li><a href=\"{e}\">x</a></li>\n"))
            .collect()
    }

    #[test]
    fn the_tree_fetch_stays_inside_the_run_directory() {
        let base = std::env::temp_dir().join(format!("fv-lab-tree-escape-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let dest = base.join("runs/fam/t1");
        let evil = base.join("evil");
        let abs: String = evil
            .to_string_lossy()
            .bytes()
            .map(|c| format!("%{c:02X}"))
            .collect();
        let run = "https://p/fam/t1";
        let top = dir_listing(&[
            abs.as_str(),
            "..%2F..%2Fescaped",
            "../../escaped/",
            "./",
            "%2E%2E/",
            "a%5Cb",
            "nul%00x",
            "bad%2",
            "ok%20file.txt",
            "sub/",
            "a/",
            "DONE",
        ]);
        let f = files(vec![
            (format!("{run}/"), top.to_string()),
            (format!("{run}/{abs}"), "pwned".to_string()),
            (format!("{run}/..%2F..%2Fescaped"), "pwned".to_string()),
            (format!("{run}/ok%20file.txt"), "ok".to_string()),
            (
                format!("{run}/sub/"),
                dir_listing(&["./", "deep.txt"]).to_string(),
            ),
            (format!("{run}/sub/deep.txt"), "deep".to_string()),
            (format!("{run}/DONE"), "done t1\n".to_string()),
            (format!("{run}/matrix.out"), "matrix_exit=0\n".to_string()),
        ]);
        let log = Lines(std::sync::Mutex::new(Vec::new()));
        let n = fetch_tree(
            &f,
            "https://p",
            "fam",
            "t1",
            &dest,
            &TreeFetch::default(),
            &Still,
            &log,
        )
        .unwrap();
        assert!(!evil.exists());
        assert!(!base.join("runs/escaped").exists() && !base.join("escaped").exists());
        assert_eq!(
            std::fs::read_to_string(dest.join("ok file.txt")).unwrap(),
            "ok"
        );
        assert_eq!(
            std::fs::read_to_string(dest.join("sub/deep.txt")).unwrap(),
            "deep"
        );
        // The judged files whatever the listing held (matrix.out was not listed).
        assert!(dest.join("DONE").is_file() && dest.join("matrix.out").is_file());
        assert!(judge_run(&dest, "t1").is_empty());
        // A self-listing directory stops at the depth cap.
        let mut depth = 0;
        let mut p = dest.join("a");
        while p.is_dir() {
            depth += 1;
            p = p.join("a");
        }
        assert_eq!(depth, TREE_DEPTH);
        let lines = log.0.lock().unwrap().join("\n");
        for refused in [
            "..%2F..%2Fescaped",
            "./",
            "%2E%2E/",
            "a%5Cb",
            "nul%00x",
            "bad%2",
            "sub/./",
        ] {
            assert!(
                lines.contains(&format!("{refused}`: ")),
                "{refused} not refused:\n{lines}"
            );
        }
        assert!(lines.contains("deeper than 16 levels"));
        assert_eq!(n, 4, "ok file, deep.txt, DONE, matrix.out");
        // No temporary file is left.
        assert!(!std::fs::read_dir(&dest)
            .unwrap()
            .flatten()
            .any(|e| e.file_name().to_string_lossy().ends_with(".fv-lab-part")));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn a_tree_fetch_without_a_listing_still_takes_the_judged_files_and_fails() {
        let dest = std::env::temp_dir().join(format!("fv-lab-tree-nolist-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dest);
        let run = "https://p/fam/t1";
        let f = files(vec![
            (format!("{run}/DONE"), "done t1\n".to_string()),
            (format!("{run}/matrix.out"), "matrix_exit=0\n".to_string()),
            (format!("{run}/live.log"), "x\n".to_string()),
        ]);
        let log = Lines(std::sync::Mutex::new(Vec::new()));
        let e = fetch_tree(
            &f,
            "https://p",
            "fam",
            "t1",
            &dest,
            &TreeFetch::default(),
            &Still,
            &log,
        )
        .unwrap_err()
        .to_string();
        assert!(e.contains("stayed empty (5 attempts)"), "{e}");
        assert_eq!(log.0.lock().unwrap().len(), 5);
        assert!(dest.join("DONE").is_file() && dest.join("live.log").is_file());
        let _ = std::fs::remove_dir_all(&dest);
    }

    #[test]
    fn a_tree_fetch_leaves_out_files_over_the_limit_and_skips_but_not_the_judged_ones() {
        let dest = std::env::temp_dir().join(format!("fv-lab-tree-cap-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dest);
        let run = "https://p/fam/t1";
        let big = "x".repeat((1 << 20) + 1);
        let f = files(vec![
            (
                format!("{run}/"),
                dir_listing(&["big.bin", "small.bin", "live.log", "DONE"]).to_string(),
            ),
            (format!("{run}/big.bin"), big.to_string()),
            (format!("{run}/small.bin"), "s".to_string()),
            (format!("{run}/live.log"), "log\n".to_string()),
            (format!("{run}/DONE"), "done t1\n".to_string()),
        ]);
        let opts = TreeFetch {
            skip: Some(FetchSkip::parse(r"\.log$").unwrap()),
            max_mb: 1,
        };
        fetch_tree(&f, "https://p", "fam", "t1", &dest, &opts, &Still, &Quiet).unwrap();
        assert!(!dest.join("big.bin").exists());
        assert!(dest.join("small.bin").is_file());
        // Skipped by the pattern, fetched as a judged file all the same.
        assert!(dest.join("live.log").is_file());
        let _ = std::fs::remove_dir_all(&dest);
    }

    #[test]
    fn a_failed_step_after_a_create_deletes_the_pod() {
        let downs = std::cell::Cell::new(0);
        let down = || {
            downs.set(downs.get() + 1);
            Ok(())
        };
        assert_eq!(or_delete(Ok(1), "p", down), Ok(1));
        assert_eq!(downs.get(), 0, "a success deletes nothing");
        let e = or_delete::<()>(Err("no record".into()), "p", || {
            downs.set(downs.get() + 1);
            Ok(())
        })
        .unwrap_err();
        assert_eq!(downs.get(), 1);
        assert_eq!(e, "no record (pod p deleted)");
        let e =
            or_delete::<()>(Err("no record".into()), "p", || Err("HTTP 500".into())).unwrap_err();
        assert!(e.contains("could not be deleted: HTTP 500"), "{e}");
    }

    #[test]
    fn hrefs_of_a_listing() {
        let l = "<li><a href=\"a/\">a/</a></li><li><a href=\"b.json\">b</a></li>";
        assert_eq!(hrefs(l), ["a/", "b.json"]);
    }
}
