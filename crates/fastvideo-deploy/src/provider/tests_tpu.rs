//! fv-deploy's Cloud TPU provider against a fake Cloud TPU v2 API and a fake
//! Compute firewall API, with a fake fv-serve at the node's address: the
//! launch builder, the bodies, the whole shared `up` lifecycle, failed and
//! foreign nodes, the guest-attribute log. No network.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::{json, Value};

use super::gcp::{GcpApi, StaticToken};
use super::tests::{FakeClock, Lines, RecBackstop};
use super::tpu::{self, GcpTpu, TpuOptions};
use super::*;
use crate::boot::sys::{Http, Method, Request, Response, SysError};
use crate::guard;
use crate::launch::{self, PresetRequest, Repo};
use crate::lifecycle::{Deployer, SmokeOptions, UpOptions};

const TOKEN: &str = "ya29.SENTINEL_TPU_TOKEN";
const RUN_KEY: &str = "fvk-run";
const COMPUTE: &str = "https://compute.test/compute/v1";
const TPU: &str = "https://tpu.test/v2";
const IP: &str = "203.0.113.21";
const ZONE: &str = "europe-west4-a";
const BINARY: &str = "gs://bucket/fv-tpu/serve/fv-serve";

fn resp(status: u16, v: Value) -> Response {
    Response {
        status,
        body: v.to_string().into_bytes(),
    }
}

fn bearer(req: &Request) -> Option<String> {
    req.headers
        .iter()
        .find(|(k, _)| k == "authorization")
        .and_then(|(_, v)| v.strip_prefix("Bearer ").map(str::to_owned))
}

#[derive(Default)]
struct FakeTpu {
    nodes: RefCell<BTreeMap<String, Value>>,
    firewalls: RefCell<BTreeMap<String, Value>>,
    /// The create operation ends in an error (no capacity) and leaves a
    /// failed node behind.
    create_fails: Cell<bool>,
    ops: Cell<u32>,
    polls: Cell<u32>,
    /// The node's `fv/url` (the quick tunnel), once announced.
    tunnel_url: RefCell<Option<String>>,
    /// Guest-attribute reads before the tunnel's name appears.
    tunnel_after: Cell<u32>,
    /// Operation polls lost in transport before one answers.
    lose_polls: Cell<u32>,
    log: RefCell<Vec<Request>>,
}

impl FakeTpu {
    fn tpu(&self, req: &Request, path: &str, query: &str) -> Response {
        let b: Value = req
            .body
            .as_ref()
            .and_then(|b| serde_json::from_slice(b).ok())
            .unwrap_or(Value::Null);
        let parts: Vec<&str> = path.trim_matches('/').split('/').collect();
        match (req.method, parts.as_slice()) {
            (Method::Get, ["projects", "p", "locations", _, "operations", op]) => {
                // Done on the second poll.
                self.polls.set(self.polls.get() + 1);
                if op.starts_with("err") {
                    resp(
                        200,
                        json!({"name": "x", "done": true, "error": {"code": 8, "message": "no more capacity in the zone"}}),
                    )
                } else {
                    resp(200, json!({"name": "x", "done": true}))
                }
            }
            (Method::Post, ["projects", "p", "locations", z, "nodes"]) => {
                let name = query.strip_prefix("nodeId=").unwrap_or("").to_owned();
                let mut n = b.clone();
                n["name"] = json!(format!("projects/p/locations/{z}/nodes/{name}"));
                n["state"] = json!(if self.create_fails.get() {
                    "CREATING"
                } else {
                    "READY"
                });
                n["networkEndpoints"] =
                    json!([{"ipAddress": "10.0.0.2", "accessConfig": {"externalIp": IP}}]);
                self.nodes.borrow_mut().insert(name, n);
                self.ops.set(self.ops.get() + 1);
                let op = if self.create_fails.get() { "err" } else { "op" };
                resp(
                    200,
                    json!({"name": format!("projects/p/locations/{z}/operations/{op}-{}", self.ops.get()), "done": false}),
                )
            }
            (Method::Get, ["projects", "p", "locations", _, "nodes"]) => resp(
                200,
                json!({"nodes": self.nodes.borrow().values().cloned().collect::<Vec<_>>()}),
            ),
            (Method::Get, ["projects", "p", "locations", _, "nodes", n]) => {
                match self.nodes.borrow().get(*n) {
                    Some(v) => resp(200, v.clone()),
                    None => resp(404, json!({"error": {"message": "not found"}})),
                }
            }
            (Method::Delete, ["projects", "p", "locations", z, "nodes", n]) => {
                match self.nodes.borrow_mut().remove(*n) {
                    Some(_) => resp(
                        200,
                        json!({"name": format!("projects/p/locations/{z}/operations/del"), "done": false}),
                    ),
                    None => resp(404, json!({"error": {"message": "not found"}})),
                }
            }
            (Method::Post, ["projects", "p", "locations", _, "nodes", n])
                if n.ends_with(":getGuestAttributes") =>
            {
                let mut items = vec![
                    json!({"namespace": "fv", "key": "stage", "value": "serving"}),
                    json!({"namespace": "fv", "key": "log", "value": "fv-serve up\nadmin token fvadm_s3cr3t ok"}),
                ];
                if self.tunnel_after.get() > 0 {
                    self.tunnel_after.set(self.tunnel_after.get() - 1);
                } else if let Some(u) = self.tunnel_url.borrow().as_ref() {
                    items.push(json!({"namespace": "fv", "key": "url", "value": u}));
                }
                resp(
                    200,
                    json!({"guestAttributes": [{"queryPath": "fv/", "queryValue": {"items": items}}]}),
                )
            }
            _ => resp(
                404,
                json!({"error": {"message": format!("fake tpu: {path}")}}),
            ),
        }
    }

    fn compute(&self, req: &Request, path: &str) -> Response {
        let b: Value = req
            .body
            .as_ref()
            .and_then(|b| serde_json::from_slice(b).ok())
            .unwrap_or(Value::Null);
        let op = || {
            resp(
                200,
                json!({"status": "RUNNING", "selfLink": format!("{COMPUTE}/projects/p/global/operations/fw")}),
            )
        };
        let parts: Vec<&str> = path.trim_matches('/').split('/').collect();
        match (req.method, parts.as_slice()) {
            (Method::Post, ["projects", "p", "global", "operations", "fw", "wait"]) => {
                resp(200, json!({"status": "DONE"}))
            }
            (Method::Post, ["projects", "p", "global", "firewalls"]) => {
                let n = b["name"].as_str().unwrap_or("").to_owned();
                self.firewalls.borrow_mut().insert(n, b);
                op()
            }
            (Method::Get, ["projects", "p", "global", "firewalls", n]) => {
                match self.firewalls.borrow().get(*n) {
                    Some(f) => resp(200, f.clone()),
                    None => resp(404, json!({"error": {"message": "not found"}})),
                }
            }
            (Method::Delete, ["projects", "p", "global", "firewalls", n]) => {
                self.firewalls.borrow_mut().remove(*n);
                op()
            }
            _ => resp(
                404,
                json!({"error": {"message": format!("fake compute: {path}")}}),
            ),
        }
    }

    fn serve(&self, req: &Request, path: &str) -> Response {
        if path == "/ping" {
            return Response {
                status: 200,
                body: Vec::new(),
            };
        }
        if bearer(req).as_deref() != Some(RUN_KEY) {
            return resp(401, json!({"error": "no key"}));
        }
        match (req.method, path) {
            (Method::Get, "/healthz") => resp(200, json!({"state": "ready"})),
            (Method::Get, "/fv/v1/capabilities") => {
                resp(200, json!({"models": [{"id": "fastwan21-1.3b"}]}))
            }
            (Method::Post, "/fv/v1/jobs") => resp(200, json!({"id": "j1", "status": "queued"})),
            (Method::Get, "/fv/v1/jobs/j1") => {
                resp(200, json!({"id": "j1", "status": "succeeded"}))
            }
            _ => resp(404, json!({"error": "not found"})),
        }
    }
}

impl Http for FakeTpu {
    fn send(&self, req: &Request) -> Result<Response, SysError> {
        self.log.borrow_mut().push(req.clone());
        if req.url.starts_with(TPU) && req.url.contains("/operations/") && self.lose_polls.get() > 0
        {
            self.lose_polls.set(self.lose_polls.get() - 1);
            return Err(SysError::Http {
                url: req.url.clone(),
                why: "fake: connection reset".into(),
            });
        }
        for (base, which) in [(TPU, 0), (COMPUTE, 1)] {
            if let Some(p) = req.url.strip_prefix(base) {
                if bearer(req).as_deref() != Some(TOKEN) {
                    return Ok(resp(401, json!({"error": {"message": "no token"}})));
                }
                let (path, query) = p.split_once('?').unwrap_or((p, ""));
                return Ok(if which == 0 {
                    self.tpu(req, path, query)
                } else {
                    self.compute(req, path)
                });
            }
        }
        if let Some(p) = req.url.strip_prefix(&format!("http://{IP}:8000")) {
            return Ok(self.serve(req, p));
        }
        if let Some(t) = self.tunnel_url.borrow().as_ref() {
            if let Some(p) = req.url.strip_prefix(t.as_str()) {
                return Ok(self.serve(req, p));
            }
        }
        Err(SysError::Http {
            url: req.url.clone(),
            why: "fake: unknown host".into(),
        })
    }

    fn download(&self, url: &str, _d: &Path, _t: Duration) -> Result<u64, SysError> {
        Err(SysError::Http {
            url: url.into(),
            why: "no downloads".into(),
        })
    }
}

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn request(image: Option<&str>) -> PresetRequest {
    let mut g = guard::default_guards();
    g.max_usd_per_hr = Some(guard::default_max_usd_per_hr(ProviderKind::GcpTpu));
    PresetRequest {
        family: "wan".into(),
        preset: launch::TPU_PRESET.into(),
        region: "eu".into(),
        kind: ProviderKind::GcpTpu,
        image: image.map(str::to_owned),
        channel: "stable".into(),
        gpu_types: Vec::new(),
        volume: None,
        guards: g,
        key_hash: "hash".into(),
    }
}

fn tpu_launch() -> Launch {
    let repo = Repo::load(&root()).unwrap_or_else(|e| panic!("{e}"));
    launch::from_preset(&repo, &request(Some(BINARY)), "1213120000")
        .unwrap_or_else(|e| panic!("{e}"))
}

fn opts() -> TpuOptions {
    TpuOptions {
        run: "1213120000".into(),
        spot: false,
        source_ranges: vec!["198.51.100.7/32".into()],
        service_account: "sa@p.iam.gserviceaccount.com".into(),
        tunnel: false,
    }
}

fn provider<'a>(
    f: &'a FakeTpu,
    clock: &'a FakeClock,
    tok: &'a StaticToken,
    budget: Option<f64>,
) -> GcpTpu<'a> {
    provider_with(f, clock, tok, budget, opts())
}

fn provider_with<'a>(
    f: &'a FakeTpu,
    clock: &'a FakeClock,
    tok: &'a StaticToken,
    budget: Option<f64>,
    o: TpuOptions,
) -> GcpTpu<'a> {
    let mut api = GcpApi::new(f, clock, tok, "p", ZONE);
    api.compute = COMPUTE.into();
    api.budget_usd = budget;
    let mut p = GcpTpu::new(api, o);
    p.tpu_api = TPU.into();
    p
}

fn never() -> bool {
    false
}

fn leaks(s: &str) -> bool {
    s.contains(TOKEN)
}

fn deployer<'a>(
    p: &'a dyn Provider,
    clock: &'a FakeClock,
    log: &'a Lines,
    bs: &'a RecBackstop,
) -> Deployer<'a> {
    Deployer {
        provider: p,
        clock,
        log,
        backstop: bs,
        ledger: None,
        recorder: None,
        interrupted: &never,
        leaks: &leaks,
        poll: Duration::from_secs(5),
    }
}

fn up_opts() -> UpOptions {
    UpOptions {
        run_key: Some(RUN_KEY.into()),
        smoke: Some(SmokeOptions::default()),
        keep: false,
        capacity_wait_s: 0,
    }
}

#[test]
fn tpu_launch_is_the_fastwan_preset_in_an_eu_zone_with_hub_weights() {
    let l = tpu_launch();
    assert_eq!(l.provider, ProviderKind::GcpTpu);
    assert_eq!(l.name, "fv-deploy-fastwan-tpu-1213120000");
    assert_eq!(l.image, BINARY);
    assert_eq!(l.gpu.types, ["v6e-1"]);
    assert_eq!(l.placement.data_centers, [ZONE]);
    assert_eq!(l.weights, WeightsSource::Hub);
    assert!(l.placement.volume.is_none());
    assert!(l.env.contains_key("FV_WORKER_TOML_B64"));
    assert_eq!(l.env.get("FV_API_KEYS").map(String::as_str), Some("hash"));
    guard::check_region(&l).unwrap_or_else(|e| panic!("{e}"));
    guard::check_guards(&l.guards).unwrap_or_else(|e| panic!("{e}"));

    // No gs:// binary, another preset, the US, a US zone: refused.
    let repo = Repo::load(&root()).unwrap_or_else(|e| panic!("{e}"));
    assert!(launch::from_preset(&repo, &request(None), "s").is_err());
    assert!(launch::from_preset(&repo, &request(Some("ghcr.io/x/y:z")), "s").is_err());
    let mut r = request(Some(BINARY));
    r.preset = "wan".into();
    assert!(launch::from_preset(&repo, &r, "s").is_err());
    r = request(Some(BINARY));
    r.region = "us".into();
    assert!(launch::from_preset(&repo, &r, "s").is_err());
    let mut us = l.clone();
    us.placement.data_centers = vec!["us-east1-d".into()];
    assert!(guard::check_region(&us).is_err());
    let mut vol = l;
    vol.weights = WeightsSource::Volume;
    assert!(guard::check_region(&vol).is_err());
}

#[test]
fn tpu_bodies_carry_the_binary_config_and_cap() {
    let l = tpu_launch();
    let b = tpu::node_body(&l, &opts(), "p", 9_999).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(b["acceleratorType"], "v6e-1");
    assert_eq!(b["runtimeVersion"], "v2-alpha-tpuv6e");
    assert_eq!(b["labels"]["fv-owner"], "fastvideo-rs");
    assert_eq!(b["labels"]["fv-deadline"], "9999");
    assert_eq!(b["tags"], json!([l.name]));
    assert_eq!(b["networkConfig"]["enableExternalIps"], true);
    assert_eq!(b["serviceAccount"]["email"], "sa@p.iam.gserviceaccount.com");
    assert_eq!(b["schedulingConfig"], json!({}));
    let m = &b["metadata"];
    assert_eq!(m["fv-binary"], BINARY);
    assert_eq!(m["fv-cap-s"], l.guards.cap_s.unwrap_or(0).to_string());
    assert_eq!(m["fv-zone"], ZONE);
    assert!(m["startup-script"]
        .as_str()
        .unwrap_or("")
        .starts_with("#!/bin/bash"));
    let config = m["fv-config"].as_str().unwrap_or("");
    assert!(config.contains("backend = \"tpu\""), "{config}");
    let env: Value = serde_json::from_str(m["fv-env"].as_str().unwrap_or("")).unwrap_or_default();
    assert_eq!(env["FV_API_KEYS"], "hash");
    assert!(env.get("FV_WORKER_TOML_B64").is_none());

    let mut spot = opts();
    spot.spot = true;
    let b = tpu::node_body(&l, &spot, "p", 0).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(b["schedulingConfig"], json!({"spot": true}));

    let fw = tpu::firewall_body(&l.name, &opts(), "p").unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(fw["name"], format!("fv-serve-{}", l.name));
    assert_eq!(
        fw["allowed"],
        json!([{"IPProtocol": "tcp", "ports": ["8000"]}])
    );
    assert_eq!(fw["sourceRanges"], json!(["198.51.100.7/32"]));
    let mut open = opts();
    open.source_ranges.clear();
    assert!(tpu::firewall_body(&l.name, &open, "p").is_err());
    let mut nosa = opts();
    nosa.service_account.clear();
    assert!(tpu::node_body(&l, &nosa, "p", 0).is_err());
    let mut v4 = l.clone();
    v4.gpu.types = vec!["v4-8".into()];
    assert!(tpu::node_body(&v4, &opts(), "p", 0).is_err());
}

#[test]
fn tpu_up_creates_rule_and_node_smokes_and_deletes_both() {
    let f = FakeTpu::default();
    let clock = FakeClock::at(1_000.0);
    let tok = StaticToken(TOKEN.into());
    let p = provider(&f, &clock, &tok, Some(20.0));
    let (log, bs) = (Lines::default(), RecBackstop::default());
    let l = tpu_launch();
    let r = deployer(&p, &clock, &log, &bs)
        .up(&l, &up_opts())
        .unwrap_or_else(|e| panic!("{e}: {:?}", log.0.borrow()));
    assert!(r.ok, "{r:?} {:?}", log.0.borrow());
    let inst = r.instance.clone().unwrap_or_else(|| panic!("no instance"));
    assert_eq!(inst.url.as_deref(), Some(&*format!("http://{IP}:8000")));
    assert_eq!(inst.usd_per_hr, tpu::price("v6e-1", false, "europe-west4"));
    assert!(r.deleted);
    assert!(f.nodes.borrow().is_empty() && f.firewalls.borrow().is_empty());
    assert_eq!(bs.0.borrow()[0].0, ProviderKind::GcpTpu);
    assert!(p.committed_usd() > 0.0);
    // The token is a header only.
    for q in f.log.borrow().iter() {
        assert!(!q.url.contains(TOKEN));
        let b = String::from_utf8_lossy(q.body.as_deref().unwrap_or_default()).into_owned();
        assert!(!b.contains(TOKEN));
    }
    assert!(!format!("{p:?}").contains(TOKEN));
}

#[test]
fn tpu_tunnel_waits_for_the_announced_name_and_smokes_through_it() {
    let f = FakeTpu::default();
    *f.tunnel_url.borrow_mut() = Some("https://fv-abc-1.trycloudflare.com".into());
    f.tunnel_after.set(3);
    let clock = FakeClock::at(1_000.0);
    let tok = StaticToken(TOKEN.into());
    let p = provider_with(
        &f,
        &clock,
        &tok,
        Some(20.0),
        TpuOptions {
            tunnel: true,
            ..opts()
        },
    );
    let body = tpu::node_body(&tpu_launch(), &p.options, "p", 1).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(body["metadata"]["fv-tunnel"], "1");
    let (log, bs) = (Lines::default(), RecBackstop::default());
    let r = deployer(&p, &clock, &log, &bs)
        .up(&tpu_launch(), &up_opts())
        .unwrap_or_else(|e| panic!("{e}: {:?}", log.0.borrow()));
    assert!(r.ok, "{r:?} {:?}", log.0.borrow());
    // Nothing went to the node's IP: the probe and the job used the tunnel.
    let log = f.log.borrow();
    assert!(log
        .iter()
        .all(|q| !q.url.starts_with(&format!("http://{IP}"))));
    assert!(log
        .iter()
        .any(|q| q.url == "https://fv-abc-1.trycloudflare.com/fv/v1/jobs"));
    assert!(r.deleted && f.nodes.borrow().is_empty());
}

#[test]
fn tpu_create_outlives_lost_operation_polls_but_not_a_run_of_them() {
    let f = FakeTpu::default();
    f.lose_polls.set(tpu::OP_LOST_POLLS - 1);
    let clock = FakeClock::at(0.0);
    let tok = StaticToken(TOKEN.into());
    let p = provider(&f, &clock, &tok, Some(20.0));
    p.create(&tpu_launch())
        .unwrap_or_else(|e| panic!("lost polls ended the create: {e}"));
    assert_eq!(f.nodes.borrow().len(), 1);

    let f = FakeTpu::default();
    f.lose_polls.set(tpu::OP_LOST_POLLS);
    let p = provider(&f, &clock, &tok, Some(20.0));
    let e = p.create(&tpu_launch()).err().map(|e| e.to_string());
    assert!(e.is_some_and(|e| e.contains("connection reset")));
}

#[test]
fn tpu_tunnel_names_are_quick_tunnels_only() {
    assert!(tpu::is_tunnel_url("https://fv-abc-1.trycloudflare.com"));
    for bad in [
        "http://fv.trycloudflare.com",
        "https://.trycloudflare.com",
        "https://evil.com/x.trycloudflare.com",
        "https://a.b.trycloudflare.com",
        "https://fv.trycloudflare.com.evil.com",
        "https://fv.trycloudflare.com/path",
    ] {
        assert!(!tpu::is_tunnel_url(bad), "{bad}");
    }
}

#[test]
fn tpu_without_a_budget_creates_nothing() {
    let f = FakeTpu::default();
    let clock = FakeClock::at(0.0);
    let tok = StaticToken(TOKEN.into());
    let p = provider(&f, &clock, &tok, None);
    let (log, bs) = (Lines::default(), RecBackstop::default());
    let e = deployer(&p, &clock, &log, &bs)
        .up(&tpu_launch(), &up_opts())
        .err()
        .map(|e| e.to_string())
        .unwrap_or_default();
    assert!(e.contains("FV_GCP_BUDGET_USD"), "{e}");
    assert!(f.log.borrow().iter().all(|r| r.method != Method::Post));
}

#[test]
fn tpu_failed_create_removes_the_node_and_its_rule() {
    let f = FakeTpu::default();
    f.create_fails.set(true);
    let clock = FakeClock::at(0.0);
    let tok = StaticToken(TOKEN.into());
    let p = provider(&f, &clock, &tok, Some(20.0));
    let e = p
        .create(&tpu_launch())
        .err()
        .unwrap_or_else(|| panic!("created"));
    assert!(e.to_string().contains("capacity"), "{e}");
    assert!(e.is_definite_refusal());
    assert!(f.nodes.borrow().is_empty() && f.firewalls.borrow().is_empty());
}

#[test]
fn tpu_never_deletes_what_is_not_ours_and_reads_guest_attributes() {
    let f = FakeTpu::default();
    f.nodes.borrow_mut().insert(
        "other".into(),
        json!({"name": "other", "state": "READY", "labels": {"fv-owner": "someone"}}),
    );
    let clock = FakeClock::at(0.0);
    let tok = StaticToken(TOKEN.into());
    let p = provider(&f, &clock, &tok, Some(20.0));
    assert!(p.destroy(&InstanceId::new("other")).is_err());
    assert!(f.nodes.borrow().contains_key("other"));
    assert_eq!(
        p.status(&InstanceId::new("gone"))
            .unwrap_or_else(|e| panic!("{e}")),
        InstanceState::Terminated
    );
    assert_eq!(
        p.status(&InstanceId::new("other"))
            .unwrap_or_else(|e| panic!("{e}")),
        InstanceState::Running
    );
    let page = p
        .logs(&InstanceId::new("other"), None)
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(page.lines[0], "stage: serving");
    assert!(
        page.lines.iter().all(|l| !l.contains("s3cr3t")),
        "{:?}",
        page.lines
    );
    assert_eq!(tpu::node_state("PREEMPTED"), InstanceState::Exited);
    assert_eq!(tpu::node_state("CREATING"), InstanceState::Pending);
}

#[test]
fn tpu_key_email_and_prices() {
    assert_eq!(
        tpu::key_client_email("GCP_SA_KEY_JSON_VALUE={\"client_email\": \"a@b.iam\"}").as_deref(),
        Some("a@b.iam")
    );
    assert!(tpu::key_client_email("nope").is_none());
    assert!(tpu::price("v6e-1", true, "europe-west4") < tpu::price("v6e-1", false, "europe-west4"));
    assert!(tpu::price("v6e-1", false, "asia-east1").is_none());
}
