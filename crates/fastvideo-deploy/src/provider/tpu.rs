//! A Cloud TPU VM serving FastWan through fv-serve's TPU engine
//! (docs/tpu/README.md "fv-serve", ADR-0025): the firewall rule (port 8000,
//! from the given source ranges, to the node's tag) and the Cloud TPU v2
//! node create, reached at the node's external address on port 8000 with the
//! run's key.
//!
//! A TPU VM runs no container: the launch's `image` is the `gs://` URI of a
//! portable fv-serve built with `--features tpu`, which
//! `scripts/tpu/serve-startup.sh` (the `startup-script` metadata item) copies
//! and runs with the worker config from `fv-config` and the env from
//! `fv-env`, after it installs libtpu and fetches the public FastWan weights
//! from the Hub (weights source `hub`; no credentials on the node).
//!
//! Money guards as [`super::gcp::GcpVm`]'s: the quote is [`TPU_PRICES`]
//! (high estimates per hour of the whole node, UNVERIFIED), the floor is checked on the run's
//! budget (`FV_GCP_BUDGET_USD`) less what this run committed (price × cap),
//! and the wall clock is held by fv-deploy's detached backstop and by the
//! node itself (`fv-cap-s`: its startup script deletes the node at the cap;
//! the TPU API has no `maxRunDuration`).

use std::time::Duration;

use serde_json::{json, Value};

use super::gcp::{api_error, cap_of, config_and_env, is_ours, labels, mask_tokens, GcpApi};
use super::runpod::PodReach;
use super::{
    Account, ApiCall, CloudType, Cursor, Instance, InstanceId, InstanceState, Launch, LogPage,
    Offer, OfferQuery, Probe, Provider, ProviderError, ProviderKind, Reach, ReachOptions,
};
use crate::boot::sys::Method;

/// The Cloud TPU v2 API.
pub const TPU_API: &str = "https://tpu.googleapis.com/v2";
/// The default zone: an EU zone that lists v6e (CLAUDE.md: EU only).
pub const DEFAULT_ZONE: &str = "europe-west4-a";
/// The default accelerator: one v6e chip (32 GB HBM holds the bf16 FastWan
/// DiT, UMT5 and TAEHV resident).
pub const ACCELERATOR: &str = "v6e-1";
/// The node's software version for an accelerator type.
pub fn runtime_of(accelerator: &str) -> Option<&'static str> {
    if accelerator.starts_with("v6e-") {
        Some("v2-alpha-tpuv6e")
    } else if accelerator.starts_with("v5litepod-") {
        Some("v2-alpha-tpuv5-lite")
    } else {
        None
    }
}
/// The startup script every node runs.
pub const STARTUP_SCRIPT: &str = include_str!("../../../../scripts/tpu/serve-startup.sh");
/// How many operation polls a create or delete may take (×10 s).
pub const OP_POLLS: u32 = 120;
/// Consecutive operation polls lost in transport before the wait gives up.
pub const OP_LOST_POLLS: u32 = 5;

/// Prices ($/hr for the whole node: accelerator, on-demand, Spot, region).
/// UNVERIFIED: these are deliberately high estimates, not read from a price
/// catalog (the Cloud Billing API is not enabled on the project and the
/// public pricing page renders its tables in JavaScript), so the price cap
/// and the budget floor err on the safe side. Replace them with catalog
/// prices when they can be read. A node the table does not list has no
/// quote and is never created.
pub const TPU_PRICES: [(&str, f64, f64, &str); 4] = [
    ("v6e-1", 3.50, 1.75, "europe-west4"),
    ("v6e-1", 3.50, 1.75, "us-east1"),
    ("v5litepod-1", 1.60, 0.80, "europe-west4"),
    ("v5litepod-1", 1.60, 0.80, "us-east1"),
];

/// The table price of a node.
pub fn price(accelerator: &str, spot: bool, region: &str) -> Option<f64> {
    TPU_PRICES
        .iter()
        .find(|(a, _, _, r)| *a == accelerator && *r == region)
        .map(|(_, od, sp, _)| if spot { *sp } else { *od })
}

fn region_of(zone: &str) -> &str {
    zone.rsplit_once('-').map_or(zone, |(r, _)| r)
}

/// The node's settings that are not in the launch.
#[derive(Clone, Debug, Default)]
pub struct TpuOptions {
    /// The run stamp (`fv-run` label).
    pub run: String,
    pub spot: bool,
    /// Who may reach port 8000 (CIDRs; none is refused).
    pub source_ranges: Vec<String>,
    /// The node's service account: it needs read access to the binary's
    /// bucket and `tpu.nodes.delete` for its own backstop.
    pub service_account: String,
    /// Also serve through a Cloudflare quick tunnel (`fv-tunnel`): the
    /// startup script runs a pinned, sha256-checked cloudflared and puts the
    /// `https://*.trycloudflare.com` name in the guest attribute `fv/url`,
    /// which [`GcpTpu::reach`] prefers to the node's IP. For callers that
    /// cannot open plain HTTP to an IP (an egress proxy); the API keys still
    /// guard every route.
    pub tunnel: bool,
}

fn accelerator_of(l: &Launch) -> Result<&str, ProviderError> {
    let a =
        l.gpu.types.first().map(String::as_str).ok_or_else(|| {
            ProviderError::Unsupported("TPU: no accelerator type (gpu.types)".into())
        })?;
    if runtime_of(a).is_none() {
        return Err(ProviderError::Unsupported(format!(
            "TPU: accelerator {a}: v6e-* or v5litepod-* only"
        )));
    }
    Ok(a)
}

fn zone_of(l: &Launch) -> &str {
    l.placement
        .data_centers
        .first()
        .map_or(DEFAULT_ZONE, String::as_str)
}

/// The node create body.
pub fn node_body(
    l: &Launch,
    o: &TpuOptions,
    project: &str,
    deadline: u64,
) -> Result<Value, ProviderError> {
    if !l.image.starts_with("gs://") {
        return Err(ProviderError::Unsupported(format!(
            "TPU: the image is the gs:// URI of a portable fv-serve built with --features tpu (got {})",
            l.image
        )));
    }
    if !l.entrypoint.is_empty() || !l.args.is_empty() || l.placement.volume.is_some() {
        return Err(ProviderError::Unsupported(
            "TPU: no entrypoint, arguments or volume (the startup script runs fv-serve --config <fv-config>)".into(),
        ));
    }
    if o.service_account.is_empty() {
        return Err(ProviderError::Unsupported(
            "TPU: no service account for the node (FV_TPU_SA, or a service-account key)".into(),
        ));
    }
    let cap_s = cap_of(l)?;
    let accel = accelerator_of(l)?;
    let zone = zone_of(l);
    let (config, env) = config_and_env(l)?;
    let deadline = deadline.to_string();
    let mut scheduling = json!({});
    if o.spot {
        scheduling["spot"] = json!(true);
    }
    Ok(json!({
        "acceleratorType": accel,
        "runtimeVersion": runtime_of(accel),
        "description": format!("fastvideo-rs fv-serve TPU (fv-owner={})", super::gcp::OWNER_LABEL),
        "labels": labels("serve", &o.run, &[("fv-role", "serve"), ("fv-family", "wan"), ("fv-deadline", &deadline)]),
        "tags": [l.name],
        "networkConfig": {
            "network": format!("projects/{project}/global/networks/{}", super::gcp::NETWORK),
            "enableExternalIps": true,
        },
        "serviceAccount": {
            "email": o.service_account,
            "scope": ["https://www.googleapis.com/auth/cloud-platform"],
        },
        "schedulingConfig": scheduling,
        "metadata": {
            "startup-script": STARTUP_SCRIPT,
            "fv-config": config,
            "fv-env": env.to_string(),
            "fv-binary": l.image,
            "fv-cap-s": cap_s.to_string(),
            "fv-name": l.name,
            "fv-zone": zone,
            "fv-project": project,
            "fv-tunnel": if o.tunnel { "1" } else { "0" },
        },
    }))
}

/// The node's firewall rule: fv-serve's port 8000 from `source_ranges` only,
/// to the node's tag. Named and described like the VM rule
/// ([`super::gcp::firewall_body`]) so [`GcpApi`]'s delete finds it.
pub fn firewall_body(name: &str, o: &TpuOptions, project: &str) -> Result<Value, ProviderError> {
    if o.source_ranges.iter().all(|r| r.trim().is_empty()) {
        return Err(ProviderError::Unsupported(
            "TPU: the firewall rule has no source range (pass --source-cidr)".into(),
        ));
    }
    Ok(json!({
        "name": format!("fv-serve-{name}"),
        "network": format!("projects/{project}/global/networks/{}", super::gcp::NETWORK),
        "direction": "INGRESS", "priority": 1000,
        "description": format!("fv-owner={} fv-run={} fv-serve TPU TCP 8000", super::gcp::OWNER_LABEL, o.run),
        "targetTags": [name],
        "sourceRanges": o.source_ranges,
        "allowed": [{"IPProtocol": "tcp", "ports": ["8000"]}],
    }))
}

/// For printing a plan: the startup script and the config shortened.
pub fn redact_for_display(body: &mut Value) {
    for k in ["startup-script", "fv-config"] {
        if let Some(v) = body
            .pointer(&format!("/metadata/{k}"))
            .and_then(Value::as_str)
        {
            let first: String = v.lines().next().unwrap_or("").chars().take(60).collect();
            let short = format!("<{} chars: {first}...>", v.chars().count());
            body["metadata"][k] = json!(short);
        }
    }
}

/// Cloud TPU node `state` → [`InstanceState`] (a deleted node answers 404).
pub fn node_state(state: &str) -> InstanceState {
    match state {
        "READY" => InstanceState::Running,
        "CREATING" | "STARTING" | "RESTARTING" | "REPAIRING" | "UNHIDING" => InstanceState::Pending,
        "STOPPING" | "STOPPED" | "DELETING" | "PREEMPTED" | "TERMINATED" | "HIDING" | "HIDDEN" => {
            InstanceState::Exited
        }
        _ => InstanceState::Unknown,
    }
}

fn external_ip(node: &Value) -> Option<String> {
    node.pointer("/networkEndpoints/0/accessConfig/externalIp")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

/// Cloud TPU nodes.
pub struct GcpTpu<'a> {
    pub api: GcpApi<'a>,
    pub options: TpuOptions,
    /// The TPU API base (`FV_GCP_TPU_API` overrides it in tests).
    pub tpu_api: String,
    committed_usd: std::cell::Cell<f64>,
}

impl std::fmt::Debug for GcpTpu<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GcpTpu")
            .field("api", &self.api)
            .field("options", &self.options)
            .finish_non_exhaustive()
    }
}

impl<'a> GcpTpu<'a> {
    pub fn new(api: GcpApi<'a>, options: TpuOptions) -> Self {
        Self {
            api,
            options,
            tpu_api: TPU_API.into(),
            committed_usd: std::cell::Cell::new(0.0),
        }
    }

    /// What this run has committed of the budget so far.
    pub fn committed_usd(&self) -> f64 {
        self.committed_usd.get()
    }

    fn nodes_url(&self, zone: &str) -> String {
        format!(
            "{}/projects/{}/locations/{zone}/nodes",
            self.tpu_api, self.api.project
        )
    }

    /// The node, `None` when there is none (404).
    pub fn node(&self, zone: &str, name: &str) -> Result<Option<Value>, ProviderError> {
        let url = format!("{}/{name}", self.nodes_url(zone));
        let (s, v) = self.api.send(Method::Get, &url, None, "GET node")?;
        match s {
            404 => Ok(None),
            200..=299 => Ok(Some(v)),
            _ => Err(api_error("GET node", s, &v)),
        }
    }

    /// Polls a long-running TPU operation until `done`; its `error` is a
    /// refusal (capacity, quota: the node was not made).
    fn wait_op(&self, op: &Value, what: &str) -> Result<(), ProviderError> {
        let name = op
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| ProviderError::Decode {
                what: what.to_owned(),
                why: "not an operation (no name)".into(),
            })?
            .to_owned();
        let mut cur = op.clone();
        let mut lost = 0;
        for _ in 0..OP_POLLS {
            if cur.get("done").and_then(Value::as_bool) == Some(true) {
                if let Some(e) = cur.get("error") {
                    let msg = e
                        .get("message")
                        .and_then(Value::as_str)
                        .map_or_else(|| e.to_string(), str::to_owned);
                    return Err(ProviderError::NoCapacity(format!(
                        "{what}: operation failed: {}",
                        super::scrub(&msg, "", 400)
                    )));
                }
                return Ok(());
            }
            self.api.clock.sleep(Duration::from_secs(10));
            // A lost poll is not a lost create: the next poll asks again
            // (one dropped GET ended the second v6e run). Only a run of them
            // gives up.
            match self
                .api
                .ok(Method::Get, &format!("{}/{name}", self.tpu_api), None, what)
            {
                Ok(v) => {
                    cur = v;
                    lost = 0;
                }
                Err(e @ ProviderError::Transport { .. }) => {
                    lost += 1;
                    if lost >= OP_LOST_POLLS {
                        return Err(e);
                    }
                }
                Err(e) => return Err(e),
            }
        }
        Err(ProviderError::Transport {
            what: what.to_owned(),
            why: "the operation is still running after the wait budget".into(),
        })
    }

    /// The node (ours only) and its firewall rule; whether anything was
    /// deleted. A node without `fv-owner=fastvideo-rs` is refused.
    pub fn delete_node(&self, zone: &str, name: &str) -> Result<bool, ProviderError> {
        let mut any = false;
        if let Some(n) = self.node(zone, name)? {
            if !is_ours(&n) {
                return Err(ProviderError::Unsupported(format!(
                    "node {name} has no fv-owner={} label: refusing to delete",
                    super::gcp::OWNER_LABEL
                )));
            }
            let url = format!("{}/{name}", self.nodes_url(zone));
            let (s, op) = self.api.send(Method::Delete, &url, None, "DELETE node")?;
            if s != 404 {
                if !(200..300).contains(&s) {
                    return Err(api_error("DELETE node", s, &op));
                }
                self.wait_op(&op, "DELETE node")?;
                any = true;
            }
        }
        any |= self.api.delete_firewall(name)?;
        Ok(any)
    }

    /// The table price per hour of our live nodes in the API's zone.
    /// The node's guest attributes in the `fv` namespace (`stage`, `log`,
    /// `url`), key → value.
    fn guest_attributes(
        &self,
        node: &str,
    ) -> Result<std::collections::BTreeMap<String, String>, ProviderError> {
        let url = format!(
            "{}/{node}:getGuestAttributes",
            self.nodes_url(&self.api.zone)
        );
        let v = self.api.ok(
            Method::Post,
            &url,
            Some(&json!({"queryPath": "fv/"})),
            "GET guest attributes",
        )?;
        let mut out = std::collections::BTreeMap::new();
        for ga in v
            .get("guestAttributes")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or_default()
        {
            for it in ga
                .pointer("/queryValue/items")
                .and_then(Value::as_array)
                .map(Vec::as_slice)
                .unwrap_or_default()
            {
                if let (Some(k), Some(v)) = (
                    it.get("key").and_then(Value::as_str),
                    it.get("value").and_then(Value::as_str),
                ) {
                    out.insert(k.to_owned(), v.to_owned());
                }
            }
        }
        Ok(out)
    }

    fn live_spend_per_hr(&self) -> Result<f64, ProviderError> {
        let zone = self.api.zone.clone();
        let v = self.api.ok(
            Method::Get,
            &self.nodes_url(&zone),
            None,
            "GET nodes (spend)",
        )?;
        let top = TPU_PRICES.iter().map(|r| r.1).fold(0.0, f64::max);
        let mut sum = 0.0;
        for n in v
            .get("nodes")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or_default()
        {
            let state = node_state(n.get("state").and_then(Value::as_str).unwrap_or(""));
            if !is_ours(n) || state == InstanceState::Exited {
                continue;
            }
            let accel = n
                .get("acceleratorType")
                .and_then(Value::as_str)
                .unwrap_or("");
            let spot = n.pointer("/schedulingConfig/spot").and_then(Value::as_bool) == Some(true);
            sum += price(accel, spot, region_of(&zone)).unwrap_or(top);
        }
        Ok(sum)
    }

    fn deadline(&self, l: &Launch) -> u64 {
        (self.api.clock.now() + l.guards.cap_s.unwrap_or(0) as f64)
            .ceil()
            .max(0.0) as u64
    }

    fn create_url(&self, l: &Launch) -> String {
        format!("{}?nodeId={}", self.nodes_url(zone_of(l)), l.name)
    }
}

impl Provider for GcpTpu<'_> {
    fn kind(&self) -> ProviderKind {
        ProviderKind::GcpTpu
    }

    fn offers(&self, q: &OfferQuery) -> Result<Vec<Offer>, ProviderError> {
        let zone = q.data_center.as_deref().unwrap_or(&self.api.zone);
        Ok(q.gpu_types
            .iter()
            .map(|a| Offer {
                provider: self.kind(),
                gpu_type: a.clone(),
                data_center: Some(zone.to_owned()),
                cloud: CloudType::Secure,
                usd_per_hr: price(a, self.options.spot, region_of(zone)),
                stock: Some("price table (provider/tpu.rs)".into()),
            })
            .collect())
    }

    fn payload(&self, launch: &Launch) -> Result<Vec<ApiCall>, ProviderError> {
        let project = &self.api.project;
        Ok(vec![
            ApiCall {
                method: "POST".into(),
                url: self.api.firewalls_url(),
                body: firewall_body(&launch.name, &self.options, project)?,
            },
            ApiCall {
                method: "POST".into(),
                url: self.create_url(launch),
                body: node_body(launch, &self.options, project, self.deadline(launch))?,
            },
        ])
    }

    /// The firewall rule, then the node (each operation waited on; a refused
    /// node removes its rule); the node's external address is the URL.
    fn create(&self, launch: &Launch) -> Result<Instance, ProviderError> {
        let project = self.api.project.clone();
        let fw = firewall_body(&launch.name, &self.options, &project)?;
        let body = node_body(launch, &self.options, &project, self.deadline(launch))?;
        let zone = zone_of(launch).to_owned();
        let accel = accelerator_of(launch)?.to_owned();
        let op = self.api.ok(
            Method::Post,
            &self.api.firewalls_url(),
            Some(&fw),
            "POST firewall",
        )?;
        self.api.wait(&op, "POST firewall")?;
        let created = self
            .api
            .ok(
                Method::Post,
                &self.create_url(launch),
                Some(&body),
                "POST node",
            )
            .and_then(|op| self.wait_op(&op, "POST node"));
        if let Err(e) = created {
            if e.is_definite_refusal() {
                // A failed create can leave the node in a failed state: drop
                // it with the rule (ours, by label).
                let _ = self.delete_node(&zone, &launch.name);
            }
            return Err(e);
        }
        let ip = self
            .node(&zone, &launch.name)
            .ok()
            .flatten()
            .as_ref()
            .and_then(external_ip);
        let usd = price(&accel, self.options.spot, region_of(&zone));
        self.committed_usd.set(
            self.committed_usd.get()
                + usd.unwrap_or(launch.guards.max_usd_per_hr.unwrap_or(f64::INFINITY))
                    * launch.guards.cap_s.unwrap_or(0) as f64
                    / 3600.0,
        );
        Ok(Instance {
            id: InstanceId::new(launch.name.clone()),
            provider: self.kind(),
            name: launch.name.clone(),
            state: InstanceState::Pending,
            url: ip.map(|ip| format!("http://{ip}:8000")),
            gpu: Some(accel),
            data_center: Some(zone),
            usd_per_hr: usd,
            created_at: Some(self.api.clock.now()),
            memory_gb: None,
            vcpus: None,
        })
    }

    fn status(&self, id: &InstanceId) -> Result<InstanceState, ProviderError> {
        Ok(match self.node(&self.api.zone, id.as_str())? {
            None => InstanceState::Terminated,
            Some(v) => node_state(v.get("state").and_then(Value::as_str).unwrap_or("")),
        })
    }

    /// The startup script's guest attributes (`fv/stage`, `fv/log`: the
    /// last 3000 bytes of the startup and fv-serve logs), admin tokens
    /// masked. No cursor: each call is the latest snapshot.
    fn logs(&self, id: &InstanceId, _since: Option<&Cursor>) -> Result<LogPage, ProviderError> {
        let attrs = self.guest_attributes(id.as_str())?;
        let mut lines = Vec::new();
        for key in ["stage", "url"] {
            if let Some(v) = attrs.get(key) {
                lines.push(format!("{key}: {}", mask_tokens(v)));
            }
        }
        for (key, val) in &attrs {
            if key != "stage" && key != "url" {
                lines.extend(val.lines().map(mask_tokens));
            }
        }
        Ok(LogPage { lines, next: None })
    }

    fn destroy(&self, id: &InstanceId) -> Result<(), ProviderError> {
        self.delete_node(&self.api.zone, id.as_str()).map(|_| ())
    }

    /// As [`super::gcp::GcpVm`]: the run's budget less what this run
    /// committed, our live nodes' table prices as the current spend.
    fn account(&self) -> Result<Account, ProviderError> {
        let b = self
            .api
            .budget_usd
            .ok_or(ProviderError::MissingKey(super::gcp::BUDGET_VAR))?;
        Ok(Account {
            provider: self.kind(),
            balance_usd: b - self.committed_usd.get(),
            spend_per_hr_usd: Some(self.live_spend_per_hr()?),
        })
    }

    fn reach<'b>(
        &'b self,
        instance: &Instance,
        opts: &ReachOptions<'_>,
    ) -> Result<Box<dyn Reach + 'b>, ProviderError> {
        if self.options.tunnel {
            return Ok(Box::new(TunnelReach {
                tpu: self,
                node: instance.id.as_str().to_owned(),
                key: opts.key.map(str::to_owned),
                inner: None,
            }));
        }
        let base = match &instance.url {
            Some(u) => u.clone(),
            None => {
                let ip = self
                    .node(&self.api.zone, instance.id.as_str())?
                    .as_ref()
                    .and_then(external_ip)
                    .ok_or_else(|| ProviderError::Decode {
                        what: "GET node".into(),
                        why: format!("{} has no external address", instance.id),
                    })?;
                format!("http://{ip}:8000")
            }
        };
        Ok(Box::new(PodReach {
            http: self.api.http,
            base,
            key: opts.key.map(str::to_owned),
        }))
    }

    fn sweep(
        &self,
        name: &str,
        keep: Option<&InstanceId>,
    ) -> Result<Vec<InstanceId>, ProviderError> {
        if keep.is_some_and(|k| k.as_str() == name) {
            return Ok(Vec::new());
        }
        Ok(if self.delete_node(&self.api.zone, name)? {
            vec![InstanceId::new(name)]
        } else {
            Vec::new()
        })
    }

    fn bills_at_create(&self) -> bool {
        false
    }
}

/// [`Reach`] through the node's quick tunnel: until the node announces
/// `fv/url` every probe is down ("no tunnel yet"), then [`PodReach`] on it.
struct TunnelReach<'b, 'a> {
    tpu: &'b GcpTpu<'a>,
    node: String,
    key: Option<String>,
    inner: Option<PodReach<'b>>,
}

impl<'b> TunnelReach<'b, '_> {
    fn resolve(&mut self) -> Result<&mut PodReach<'b>, String> {
        if self.inner.is_none() {
            let attrs = self
                .tpu
                .guest_attributes(&self.node)
                .map_err(|e| e.to_string())?;
            let url = attrs
                .get("url")
                .filter(|u| is_tunnel_url(u))
                .ok_or_else(|| format!("{}: no tunnel yet (fv/url)", self.node))?;
            self.inner = Some(PodReach {
                http: self.tpu.api.http,
                base: url.clone(),
                key: self.key.clone(),
            });
        }
        self.inner.as_mut().ok_or_else(|| "no tunnel".to_owned())
    }
}

impl Reach for TunnelReach<'_, '_> {
    fn ping(&mut self) -> Probe {
        match self.resolve() {
            Ok(r) => r.ping(),
            Err(w) => Probe::Down(w),
        }
    }

    fn call(
        &mut self,
        method: Method,
        path: &str,
        body: Option<&Value>,
        stop: &dyn Fn() -> bool,
    ) -> Result<(u16, Value), ProviderError> {
        self.resolve()
            .map_err(|why| ProviderError::Decode {
                what: "guest attributes".into(),
                why,
            })?
            .call(method, path, body, stop)
    }
}

/// A quick tunnel's name as the startup script announces it: one
/// `https://<label>.trycloudflare.com` and nothing else (the node writes
/// the attribute; anything else is not followed).
pub fn is_tunnel_url(u: &str) -> bool {
    u.strip_prefix("https://")
        .and_then(|h| h.strip_suffix(".trycloudflare.com"))
        .is_some_and(|l| !l.is_empty() && l.chars().all(|c| c.is_ascii_alphanumeric() || c == '-'))
}

/// The node's service account from a service-account key's `client_email`
/// (`GCP_SA_KEY_JSON`, the key text possibly prefixed; `GCP_SA_KEY_FILE`).
pub fn key_client_email(key_text: &str) -> Option<String> {
    let start = key_text.find('{')?;
    serde_json::from_str::<Value>(&key_text[start..])
        .ok()?
        .get("client_email")
        .and_then(Value::as_str)
        .map(str::to_owned)
}
