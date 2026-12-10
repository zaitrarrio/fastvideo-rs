//! `fv-lab oracle` (docs/adr/0019-fv-lab.md §19): the upstream stacks of
//! `lab/upstream.toml`, the upstream pod's body against `runpod-http.sh
//! plan-upstream` (the payload golden), the plan's refusals, the money
//! guard, and the driver on a fake world: its order, the release of the
//! upstream pods on `ORACLE_REFS_DONE`, on the stock wait, on a timeout and
//! on every error; a reference served only with its dump.
//!
//! The payload golden's intended differences (`fixtures/runpod-http-upstream-<stack>.json`,
//! `scripts/gpu/tests/fv-lab-goldens.sh`):
//!
//! 1. the start command carries the pod's own wall-cap watchdog right after
//!    `set -u`, the block every fv-lab pod has (`src/pod-start.sh.in`,
//!    docs/adr/0023-lab-report-and-ci-bridge.md §4); `runpod-http.sh
//!    upstream`'s pod has none (only the driver's `nohup sleep; curl`);
//! 2. the body carries `env: {}` where the script sends no `env` (fv-deploy's
//!    `create_body` always sends it); a `hub_token` stack's `env` is the
//!    script's, `HF_TOKEN` as the Runpod secret reference
//!    `{{ RUNPOD_SECRET_fv_hf_token }}` (ADR-0019 §20.7 "First attempt");
//!    a selection with an `r2` tree (`sfwan13`, ADR-0019 §21) carries the R2
//!    key as the Runpod secret references on both sides (`r2:<tree>` in the
//!    script's `UP_STEPS`), and its target's container disk;
//! 3. (`up` only, not in a plan) the image is pinned to its digest.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Duration;

use serde_json::{json, Value};

use fastvideo_deploy::provider::runpod::pod_create_body;
use fastvideo_deploy::provider::{Account, ProviderKind};
use fastvideo_lab::oracle::{
    check_balance, check_image_tag, drive, hub_step, hub_token_ref, plan_oracle, runtime_args,
    secret_like, up_steps, upstream_launch, upstream_start_command, OracleOps, OraclePlan,
    OracleRequest, RefState, RuntimePod, Stacks, UpPod, UpState, UpstreamPlan, UpstreamStart, Via,
    FINAL_ASKS, FINAL_ASK_GAP_S, ORACLE_KEY_CAPTURE, ORACLE_KEY_HANDOFF, R2_KEY_CAPTURE,
    R2_KEY_HANDOFF, STOCK_WAIT_S,
};
use fastvideo_lab::plan::Lab;
use fastvideo_lab::weights::{oracle_r2_env_refs, r2_env_refs};

const SHA: &str = "1234567";
const TAG: &str = "1234567-10241200";
const UP_SHA: &str = "1234567890abcdef1234567890abcdef12345678";

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn lab() -> (Lab, Stacks) {
    let root = repo_root();
    let lab = Lab::load(&root).expect("lab/ parses");
    let stacks = Stacks::load(&root).expect("lab/upstream.toml parses");
    (lab, stacks)
}

fn fixture(name: &str) -> Value {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("fixtures")
        .join(name);
    let t = std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    serde_json::from_str(&t).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

/// The cap watchdog block of the runtime pod's start command (between
/// `set -u` and the run's own lines): what difference 1 inserts.
fn cap_block() -> String {
    let t = std::fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/pod-start.sh.in"),
    )
    .expect("pod-start.sh.in");
    let a = t.find("set -u\n").expect("set -u") + "set -u\n".len();
    let b = t
        .find("# All writes on the container disk")
        .expect("the run's lines");
    t[a..b].to_owned()
}

// ------------------------------------------------------------------ the golden

/// The `--via r2` upstream pod (ADR-0019 §24, owner 2026-12-02): an
/// `r2up:<target>@<up7>` step gives the pod the oracle references' own key
/// (Runpod secrets `fv_oracle_r2_*`) beside the weights' R2 key, and the
/// start command takes both out of its environment on its first lines and
/// hands each back to `pod.sh` alone; the body equals `runpod-http.sh
/// plan-upstream`'s for the same steps (the cap watchdog excepted).
#[test]
fn the_r2up_upstream_pod_body_equals_the_script_and_carries_the_oracle_key() {
    let (_, stacks) = lab();
    let stack = stacks
        .stacks
        .iter()
        .find(|s| s.name == "fastvideo-wan22")
        .expect("the stack");
    let targets = vec!["wan22-ti2v".to_owned(), "fastwan22-ti2v".to_owned()];
    let steps = format!(
        "{} r2up:wan22-ti2v@1234567 r2up:fastwan22-ti2v@1234567",
        up_steps(stack, &targets)
    );
    let mut start = UpstreamStart::for_stack(stack, TAG, UP_SHA, &steps);
    assert!(start.has_r2_step() && start.has_r2up_step());
    start
        .extra_env
        .push("FV_UPSTREAM_IMAGE=ghcr.io/zaitrarrio/fastvideo-rs-upstream-fastvideo:latest".into());
    let l = upstream_launch(stack, &targets, "latest", &start).expect("launch");
    let mut ours = pod_create_body(&l);
    let mut theirs = fixture("runpod-http-upstream-fastvideo-wan22-r2up.json");
    // Both pairs, as references only; the oracle pair is not the weights' pair.
    let mut want = r2_env_refs();
    want.extend(oracle_r2_env_refs());
    let want = json!(want);
    assert_eq!(ours["env"], want);
    assert_eq!(theirs["env"], want);
    assert_eq!(
        oracle_r2_env_refs().keys().collect::<Vec<_>>(),
        [
            "FV_ORACLE_R2_ACCESS_KEY_ID",
            "FV_ORACLE_R2_SECRET_ACCESS_KEY"
        ]
    );
    assert!(oracle_r2_env_refs()
        .values()
        .all(|v| v.starts_with("{{ RUNPOD_SECRET_fv_oracle_r2_") && v.ends_with(" }}")));
    // The start command: weights capture, oracle capture, then the rest; one
    // handoff line with both pairs, `env` and pod.sh last.
    let cmd = ours["cmd"][2].as_str().expect("a command").to_owned();
    let mut lines = cmd.lines();
    assert_eq!(lines.next(), Some(R2_KEY_CAPTURE));
    assert_eq!(lines.next(), Some(ORACLE_KEY_CAPTURE));
    let handoff: Vec<&str> = cmd.lines().filter(|l| l.contains("$_fvor2_")).collect();
    assert_eq!(handoff.len(), 1, "{handoff:?}");
    assert!(handoff[0].starts_with(&format!("{R2_KEY_HANDOFF}{ORACLE_KEY_HANDOFF}env ")));
    assert!(handoff[0]
        .ends_with("bash $RUNNER/scripts/gpu/upstream/pod.sh \"$OUT\" >\"$OUT/pod.out\" 2>&1"));
    // Without an `r2up:` step the oracle key is not on the pod.
    let plain = UpstreamStart::for_stack(stack, TAG, UP_SHA, &up_steps(stack, &targets));
    assert!(!plain.has_r2up_step());
    let pl = upstream_launch(stack, &targets, "latest", &plain).expect("launch");
    assert_eq!(pl.env, r2_env_refs());
    assert!(!upstream_start_command(&plain)
        .expect("command")
        .contains("FV_ORACLE_R2_"));
    // The same normalisation as the golden above.
    ours.as_object_mut().and_then(|m| m.remove("env"));
    theirs.as_object_mut().and_then(|m| m.remove("env"));
    let block = cap_block().replace("@CAP_S@", &stack.wall_cap_s.to_string());
    assert_eq!(cmd.matches(&block).count(), 1);
    ours["cmd"][2] = Value::String(cmd.replace(&block, ""));
    if ours != theirs {
        let a = ours["cmd"][2].as_str().unwrap_or("");
        let b = theirs["cmd"][2].as_str().unwrap_or("");
        for (i, (x, y)) in a.lines().zip(b.lines()).enumerate() {
            assert_eq!(x, y, "start command line {i}");
        }
    }
    assert_eq!(ours, theirs);
}

#[test]
fn the_upstream_pod_body_equals_runpod_http_sh_plan_upstream_but_the_cap_watchdog() {
    let (_, stacks) = lab();
    // The selections fv-lab-goldens.sh passes (oracle.sh's start_up settings,
    // UP_STEPS in §15.7's form): the fixture, the stack, its targets.
    let cases: [(&str, &str, &[&str]); 4] = [
        ("fastvideo", "fastvideo", &["fasth3-4step-vsa"]),
        (
            "sol-ltx25",
            "sol-ltx25",
            &["ltx25-512p", "ltx25-512p-dense"],
        ),
        // A target with an R2 tree (ADR-0019 §21).
        ("fastvideo-sfwan13", "fastvideo", &["sfwan13"]),
        // The two Wan 2.2 references, each with its R2 tree (ADR-0019 §22,
        // S6), on their own stack with no volume (§24, owner 2026-12-01).
        (
            "fastvideo-wan22",
            "fastvideo-wan22",
            &["wan22-ti2v", "fastwan22-ti2v"],
        ),
    ];
    for (golden, name, targets) in cases {
        let stack = stacks
            .stacks
            .iter()
            .find(|s| s.name == name)
            .expect("the stack");
        let targets: Vec<String> = targets.iter().map(|t| (*t).to_owned()).collect();
        let start = UpstreamStart::for_stack(stack, TAG, UP_SHA, &up_steps(stack, &targets));
        let l = upstream_launch(stack, &targets, "latest", &start).expect("launch");
        let mut ours = pod_create_body(&l);
        let mut theirs = fixture(&format!("runpod-http-upstream-{golden}.json"));
        // The Hub token: a secret reference on both sides for a hub_token
        // stack (the script: its weights:ltx25 step), on neither otherwise;
        // the R2 key for a selected target with an `r2` tree (the script:
        // its r2:<tree> step); never a value.
        let mut want_env = serde_json::Map::new();
        if stack.hub_token {
            want_env.insert("HF_TOKEN".into(), json!(hub_token_ref()));
        }
        let r2 = stack
            .targets
            .iter()
            .any(|t| targets.contains(&t.name) && !t.r2.is_empty());
        if r2 {
            for (k, v) in r2_env_refs() {
                want_env.insert(k, json!(v));
            }
        }
        let want_env = Value::Object(want_env);
        assert_eq!(
            r2,
            matches!(golden, "fastvideo-sfwan13" | "fastvideo-wan22"),
            "{golden}"
        );
        assert_eq!(ours["env"], want_env, "{golden}");
        assert_eq!(
            theirs.get("env").cloned().unwrap_or_else(|| json!({})),
            want_env,
            "{golden}"
        );
        // The disk: the stack's, or the selected target's when larger.
        let disk = match golden {
            "fastvideo-sfwan13" => 180,
            "fastvideo-wan22" => 210,
            _ => stack.container_disk_gb,
        };
        assert_eq!(ours["disk"], json!(disk), "{golden}");
        // Difference 2: fv-deploy sends `env` always, the script only with an entry.
        ours.as_object_mut().and_then(|m| m.remove("env"));
        theirs.as_object_mut().and_then(|m| m.remove("env"));
        // Difference 1.
        let cmd = ours["cmd"][2].as_str().expect("a command").to_owned();
        let block = cap_block();
        let block = block.replace("@CAP_S@", &stack.wall_cap_s.to_string());
        assert_eq!(cmd.matches(&block).count(), 1, "{golden}: one cap watchdog");
        assert!(cmd.contains(&format!("set -u\n{block}OUT=/root/runs/upstream/{TAG}\n")));
        ours["cmd"][2] = Value::String(cmd.replace(&block, ""));
        if ours != theirs {
            let a = ours["cmd"][2].as_str().unwrap_or("");
            let b = theirs["cmd"][2].as_str().unwrap_or("");
            for (i, (x, y)) in a.lines().zip(b.lines()).enumerate() {
                assert_eq!(x, y, "{golden}: start command line {i}");
            }
            assert_eq!(ours, theirs, "{golden}");
        }
        assert_eq!(
            ours["gpu"]["minRamPerGpu"].as_u64(),
            stack.min_ram_gb.map(u64::from),
            "{golden}"
        );
        // An `any` stack's pod (ADR-0019 §24): no volume, no data centre,
        // weights source r2; a `eu` stack's mounts the EU volume there.
        let any = stack.region == fastvideo_lab::plan::ANY_REGION;
        assert_eq!(any, golden == "fastvideo-wan22", "{golden}");
        assert_eq!(ours.get("mounts").is_none(), any, "{golden}");
        assert_eq!(ours.get("dataCenterIds").is_none(), any, "{golden}");
        assert_eq!(
            l.weights,
            if any {
                fastvideo_deploy::provider::WeightsSource::R2
            } else {
                fastvideo_deploy::provider::WeightsSource::Volume
            },
            "{golden}"
        );
        assert_eq!(l.placement.volume.is_none(), any, "{golden}");
        assert!(
            fastvideo_deploy::guard::check_region(&l).is_ok(),
            "{golden}"
        );
    }
    // Every stack has a golden.
    for s in &stacks.stacks {
        assert!(cases.iter().any(|(_, n, _)| *n == s.name), "{}", s.name);
    }
    // Only the sfwan13 and the two Wan 2.2 TI2V-5B targets fetch from R2,
    // and only their selections carry the key: the fastvideo stack's other
    // targets keep their pod body.
    let r2: Vec<(&str, &[String])> = stacks
        .stacks
        .iter()
        .flat_map(|s| &s.targets)
        .filter(|t| !t.r2.is_empty())
        .map(|t| (t.name.as_str(), t.r2.as_slice()))
        .collect();
    assert_eq!(
        r2,
        [
            ("sfwan13", &["sfwan21-1.3b".to_owned()][..]),
            ("wan22-ti2v", &["wan22-ti2v-5b".to_owned()][..]),
            ("fastwan22-ti2v", &["fastwan22-ti2v-5b".to_owned()][..])
        ]
    );
    // Only the LTX stack reads gated Hub files.
    let hub: Vec<&str> = stacks
        .stacks
        .iter()
        .filter(|s| s.hub_token)
        .map(|s| s.name.as_str())
        .collect();
    assert_eq!(hub, ["sol-ltx25"]);
    assert_eq!(hub_token_ref(), "{{ RUNPOD_SECRET_fv_hf_token }}");
    // No stack env name looks like a secret.
    for s in &stacks.stacks {
        for e in &s.env {
            let k = e.split_once('=').map(|(k, _)| k).unwrap_or_default();
            assert!(!secret_like(k), "{}: {k}", s.name);
        }
    }
    // The script's rule (a weights:ltx25* step) and the stacks' agree.
    for s in &stacks.stacks {
        let ltx = s
            .targets
            .iter()
            .flat_map(|t| &t.steps)
            .any(|st| hub_step(st));
        assert_eq!(ltx, s.hub_token, "{}", s.name);
    }
}

#[test]
fn the_upstream_start_command_is_the_scripts_with_its_values() {
    let (_, stacks) = lab();
    let s = &stacks.stacks[0];
    let t = vec!["fasth3-8step".to_owned(), "fasth3-4step-vsa".to_owned()];
    // The weight steps once each, in the stack's order; the targets as selected.
    assert_eq!(
        up_steps(s, &t),
        "info:box weights:fasth3-8step weights:h3-diffusers oracle:fasth3-8step,fasth3-4step-vsa"
    );
    assert_eq!(
        up_steps(s, &["h3-ref2va-4step".to_owned()]),
        "info:box oracle:h3-ref2va-4step"
    );
    // A target's R2 trees after its weight steps (ADR-0019 §21).
    assert_eq!(
        up_steps(s, &["fasth3-4step-vsa".to_owned(), "sfwan13".to_owned()]),
        "info:box weights:h3-diffusers r2:sfwan21-1.3b oracle:fasth3-4step-vsa,sfwan13"
    );
    let mut o = UpstreamStart::for_stack(s, TAG, UP_SHA, "info:box oracle:fasth3-4step-vsa");
    let cmd = upstream_start_command(&o).expect("command");
    assert!(cmd.contains(&format!("fetch -q --depth 1 origin {UP_SHA} ")));
    assert!(cmd.contains(
        "env FASTVIDEO_DUMP_OPS=0,1,24,47 UP_STEPS=\"info:box oracle:fasth3-4step-vsa\" UP_STEPS_BG=\"\" UP_CELLS=\"\"   UP_CELL_TIMEOUT_S=7200 UP_LOCAL=1"
    ));
    assert!(
        cmd.contains("[ \"net\" = net ] && tx0=$(txb)"),
        "the idle watchdog counts traffic"
    );
    assert!(cmd.contains(&format!("    sleep {}\n", s.wall_cap_s)));
    for m in [
        "@TAG@",
        "@UP_SHA@",
        "@UP_STEPS@",
        "@EXTRA_ENV@",
        "@CAP_S@",
        "@IDLE_MIN@",
    ] {
        assert!(!cmd.contains(m), "{m}");
    }
    // No r2:<tree> step: no R2 line (the key is not in the pod's env).
    assert!(!cmd.contains("_fvr2_") && !cmd.contains("FV_WEIGHTS_R2_"));
    // An r2:<tree> step: the key out of the start command's environment on
    // its first line, before the watchdogs, the file server and the clone,
    // and back to pod.sh alone (S1 of the D1j review; runpod-http.sh's
    // upstream_start_cmd renders the same lines).
    let steps = up_steps(s, &["sfwan13".to_owned()]);
    let r2 = UpstreamStart::for_stack(s, TAG, UP_SHA, &steps);
    assert!(r2.has_r2_step() && !o.has_r2_step());
    let rcmd = upstream_start_command(&r2).expect("command");
    assert_eq!(rcmd.lines().next(), Some(R2_KEY_CAPTURE));
    let handoff: Vec<&str> = rcmd.lines().filter(|l| l.contains("$_fvr2_")).collect();
    assert_eq!(handoff.len(), 1, "{handoff:?}");
    assert!(handoff[0].starts_with(&format!("{R2_KEY_HANDOFF}env ")));
    assert!(handoff[0]
        .ends_with("bash $RUNNER/scripts/gpu/upstream/pod.sh \"$OUT\" >\"$OUT/pod.out\" 2>&1"));
    // The key in the env and the r2 step go together.
    let sf = vec!["sfwan13".to_owned()];
    assert!(upstream_launch(s, &sf, "latest", &r2).is_ok());
    let e = upstream_launch(s, &sf, "latest", &o).unwrap_err();
    assert!(e.contains("disagree"), "{e}");
    let vsa = vec!["fasth3-4step-vsa".to_owned()];
    assert!(upstream_launch(s, &vsa, "latest", &r2)
        .unwrap_err()
        .contains("disagree"));
    // Shell text is refused.
    o.up_steps = "info:box $(id)".into();
    assert!(upstream_start_command(&o).is_err());
    o.up_steps = "info:box".into();
    o.up_sha = "1234567".into();
    assert!(upstream_start_command(&o).is_err());
    o.up_sha = UP_SHA.into();
    o.extra_env = vec!["X=a b".into()];
    assert!(upstream_start_command(&o).is_err());
    o.extra_env.clear();
    o.cap_s = 0;
    assert!(upstream_start_command(&o).is_err());
    for (tag, ok) in [
        ("latest", true),
        ("sha-1234567", true),
        ("sha-123", false),
        ("main", false),
    ] {
        assert_eq!(check_image_tag(tag).is_ok(), ok, "{tag}");
    }
}

// ------------------------------------------------------------------ the stacks file

#[test]
fn every_oracle_cell_has_a_stack_and_every_stack_target_a_cell() {
    let (lab, stacks) = lab();
    stacks.check_against(&lab).expect("stacks and cells agree");
    let refs: Vec<String> = lab
        .tier("oracle")
        .expect("oracle tier")
        .cells
        .iter()
        .filter_map(|c| lab.cells.get(c))
        .filter_map(|c| c.reference.as_ref().map(|r| r.target.clone()))
        .collect();
    assert_eq!(refs.len(), 9);
    for t in &refs {
        assert!(stacks.for_target(t).is_some(), "{t}");
    }
    // The tier's extra cells (ADR-0019 §20): the ten clip-metric targets, all
    // made by the sol-ltx25 stack; the guided one reads the dev DiT's view.
    let extra: Vec<String> = lab
        .tier("oracle")
        .expect("oracle tier")
        .extra_cells
        .iter()
        .filter_map(|c| lab.cells.get(c))
        .filter_map(|c| c.reference.as_ref().map(|r| r.target.clone()))
        .collect();
    assert_eq!(extra.len(), 10);
    for t in &extra {
        let (s, st) = stacks.for_target(t).expect("a stack");
        assert_eq!(s.name, "sol-ltx25", "{t}");
        let want = if t == "ltx25-a2v-guided" {
            "weights:ltx25-dev"
        } else {
            "weights:ltx25"
        };
        assert_eq!(st.steps, [want], "{t}");
    }
    // The H3 LoRA references need the host-RAM floor (docs/oracle.md).
    assert_eq!(
        stacks
            .for_target("fasth3-4step-vsa")
            .map(|(s, _)| s.min_ram_gb),
        Some(Some(192))
    );
}

#[test]
fn the_stacks_file_refuses_what_it_cannot_run() {
    let text = std::fs::read_to_string(repo_root().join("lab/upstream.toml")).unwrap();
    assert!(Stacks::parse(&text, "u").is_ok());
    for (from, to) in [
        ("schema = 1", "schema = 2"),
        ("region = \"eu\"", "region = \"us\""),
        // `any` (ADR-0019 §24) only for a stack whose targets read no volume
        // view: the fastvideo stack's weights:* steps refuse it.
        ("region = \"eu\"", "region = \"any\""),
        ("\nregion = \"any\"\n", "\nregion = \"EU-RO-1\"\n"),
        (
            "name = \"wan22-ti2v\"\nsteps = []",
            "name = \"wan22-ti2v\"\nsteps = [\"weights:h3-diffusers\"]",
        ),
        ("gpu_count = 1", "gpu_count = 2"),
        ("wall_cap_s = 14400", "wall_cap_s = 14401"),
        ("min_ram_gb = 192", "min_ram_gb = 0"),
        ("cell_timeout_s = 7200", "cell_timeout_s = 0"),
        ("container_disk_gb = 150", "container_disk_gb = 0"),
        ("max_usd_per_hr = 2.5", "max_usd_per_hr = 0"),
        ("image = \"fastvideo\"", "image = \"Fast Video\""),
        (
            "env = [\"FASTVIDEO_DUMP_OPS=0,1,24,47\"]",
            "env = [\"FASTVIDEO_DUMP_OPS=$(id)\"]",
        ),
        (
            "steps = [\"weights:h3-diffusers\"]",
            "steps = [\"oracle:x\"]",
        ),
        (
            "name = \"fasth3-4step-dense\"",
            "name = \"fasth3-4step-vsa\"",
        ),
        ("name = \"sol-ltx25\"", "name = \"fastvideo\""),
        (
            "cell_timeout_s = 7200",
            "cell_timeout_s = 7200\nunknown = 1",
        ),
        // The Hub token: typed, required by the LTX steps (as the script's
        // weights:ltx25* rule), and never a value in the file.
        ("hub_token = true", "hub_token = \"yes\""),
        ("hub_token = true", "hub_token = false"),
        ("hub_token = true\n", ""),
        (
            "env = [\"FASTVIDEO_DUMP_OPS=0,1,24,47\"]",
            "env = [\"FASTVIDEO_DUMP_OPS=0,1,24,47\", \"HF_TOKEN=hf_x\"]",
        ),
        (
            "env = [\"FASTVIDEO_DUMP_OPS=0,1,24,47\"]",
            "env = [\"HUGGING_FACE_HUB_TOKEN=x\"]",
        ),
        (
            "env = [\"FASTVIDEO_DUMP_OPS=0,1,24,47\"]",
            "env = [\"FV_WEIGHTS_R2_SECRET_ACCESS_KEY=x\"]",
        ),
        (
            "env = [\"FASTVIDEO_DUMP_OPS=0,1,24,47\"]",
            "env = [\"RUNPOD_API_KEY=x\"]",
        ),
        // A target's R2 trees and disk (ADR-0019 §21): typed tree names, once
        // each; a positive disk.
        ("r2 = [\"sfwan21-1.3b\"]", "r2 = [\"../x\"]"),
        ("r2 = [\"sfwan21-1.3b\"]", "r2 = [\"/abs\"]"),
        ("r2 = [\"sfwan21-1.3b\"]", "r2 = [\"a b\"]"),
        (
            "r2 = [\"sfwan21-1.3b\"]",
            "r2 = [\"sfwan21-1.3b\", \"sfwan21-1.3b\"]",
        ),
        ("r2 = [\"sfwan21-1.3b\"]", "r2 = \"sfwan21-1.3b\""),
        ("container_disk_gb = 180", "container_disk_gb = 0"),
        ("container_disk_gb = 180", "container_disk_gb = -1"),
    ] {
        assert!(text.contains(from), "{from}");
        let bad = text.replacen(from, to, 1);
        assert!(Stacks::parse(&bad, "u").is_err(), "{from} -> {to}");
    }
    // No tier may take the upstream pods' family name (their pod names and
    // run directories, `pod reap --account`).
    let tiers = std::fs::read_to_string(repo_root().join("lab/tiers.toml")).unwrap();
    assert!(fastvideo_lab::plan::Tiers::parse(&tiers, "t").is_ok());
    let e = fastvideo_lab::plan::Tiers::parse(
        &tiers.replacen("name = \"rtx6000\"", "name = \"upstream\"", 1),
        "t",
    )
    .unwrap_err()
    .to_string();
    assert!(e.contains("upstream pods' family"), "{e}");
    // A target no cell reads, or a cell reference no stack makes.
    let (lab, _) = lab();
    let extra = Stacks::parse(
        &text.replacen("name = \"ltx25-4k-dense\"", "name = \"ltx25-no-cell\"", 1),
        "u",
    )
    .unwrap();
    assert!(extra.check_against(&lab).is_err());
    // An R2 tree weights-r2.tsv does not publish: refused against the
    // repository (the plan step would find no manifest to pin).
    let unpublished = Stacks::parse(
        &text.replacen(
            "r2 = [\"sfwan21-1.3b\"]",
            "r2 = [\"sfwan21-1.3b-unpublished\"]",
            1,
        ),
        "u",
    )
    .unwrap();
    let e = unpublished.check_against(&lab).unwrap_err().to_string();
    assert!(
        e.contains("is not a dest of scripts/gpu/weights-r2.tsv"),
        "{e}"
    );
}

/// `sfwan13` (ADR-0019 §21) on the `oracle-r2` tier: one `fastvideo` pod
/// whose steps fetch the tree from R2, with the target's disk and the R2 key
/// as Runpod secret references; the same stack without it keeps its 150 GB
/// and has no key; the runtime side is `pod up --family oracle-r2`.
#[test]
fn the_plan_of_sfwan13_fetches_its_tree_upstream_and_runs_on_oracle_r2() {
    let (lab, stacks) = lab();
    let arms: Vec<String> = lab.cells["oracle-sfwan13"]
        .arms
        .iter()
        .map(|a| a.name.clone())
        .collect();
    let names: Vec<&str> = arms.iter().map(String::as_str).collect();
    let mut r = request(&names);
    // The oracle tier has no sfwan13 cell: its arms are not the tier's.
    let e = plan_oracle(&lab, &stacks, &r).unwrap_err();
    assert!(e.contains("is not an arm of tier `oracle`"), "{e}");
    r.tier = "oracle-r2".into();
    let p = plan_oracle(&lab, &stacks, &r).expect("plan");
    assert_eq!(p.tier, "oracle-r2");
    assert_eq!(p.upstream.len(), 1);
    let u = &p.upstream[0];
    assert_eq!(u.stack, "fastvideo");
    assert_eq!(u.targets, ["sfwan13"]);
    assert_eq!(u.start.up_steps, "info:box r2:sfwan21-1.3b oracle:sfwan13");
    assert_eq!(u.launch.disk.container_gb, 180);
    assert_eq!(u.launch.env, r2_env_refs());
    assert!(u
        .launch
        .env
        .values()
        .all(|v| v.starts_with("{{ RUNPOD_SECRET_fv_r2_")));
    assert_eq!(u.launch.gpu.min_ram_gb, Some(192));
    let a = runtime_args(&p, &["https://a/upstream/t".into()], &p.cells);
    assert!(
        a.windows(2).any(|w| w == ["--family", "oracle-r2"]),
        "{a:?}"
    );
    // The fastvideo stack without it: its disk and no env, as before.
    let p = plan_oracle(&lab, &stacks, &request(&VSA)).expect("plan");
    assert_eq!(p.upstream[0].launch.disk.container_gb, 150);
    assert!(p.upstream[0].launch.env.is_empty());
}

/// The `wan` tier's two oracle cells (ADR-0019 §22, S6): one `fastvideo-wan22`
/// pod (their own stack since §24) making both references, each target's tree
/// fetched from R2 upstream (`r2:wan22-ti2v-5b r2:fastwan22-ti2v-5b`), on 210
/// GB (the stack's 150 and both trees) with the R2 key as Runpod secret
/// references and the stack's 96 GB host-RAM floor; the runtime side is
/// `pod up --family wan`. A cell without a reference may not be selected
/// (`fv-lab pod up` runs those).
#[test]
fn the_plan_of_the_wan_oracle_cells_fetches_both_trees_upstream_and_runs_on_wan() {
    let (lab, stacks) = lab();
    let arms: Vec<String> = ["wan-wan22-ti2v-oracle", "wan-fastwan22-ti2v-oracle"]
        .iter()
        .flat_map(|c| lab.cells[*c].arms.iter().map(|a| a.name.clone()))
        .collect();
    assert_eq!(
        arms,
        [
            "wan5b-oracle",
            "wan5b-oracle-diff",
            "wan5b-oracle-exact",
            "wan5b-oracle-exact-diff",
            "fw22-oracle",
            "fw22-oracle-diff"
        ]
    );
    let names: Vec<&str> = arms.iter().map(String::as_str).collect();
    let mut r = request(&names);
    r.tier = "wan".into();
    let p = plan_oracle(&lab, &stacks, &r).expect("plan");
    assert_eq!(p.tier, "wan");
    assert_eq!(p.upstream.len(), 1);
    let u = &p.upstream[0];
    assert_eq!(u.stack, "fastvideo-wan22");
    assert_eq!(u.targets, ["wan22-ti2v", "fastwan22-ti2v"]);
    assert_eq!(
        u.start.up_steps,
        "info:box r2:wan22-ti2v-5b r2:fastwan22-ti2v-5b oracle:wan22-ti2v,fastwan22-ti2v"
    );
    assert_eq!(u.launch.disk.container_gb, 210);
    // The stack's 150 GB and both trees (34.20 + 24.20 GB) fit 210 GB.
    let sources = fastvideo_lab::weights::TreeSources::load(&repo_root()).expect("trees");
    let both: u64 = ["wan22-ti2v-5b", "fastwan22-ti2v-5b"]
        .iter()
        .map(|t| sources.r2.get(*t).map(|t| t.bytes).expect("an R2 tree"))
        .sum();
    assert!(both.div_ceil(1_000_000_000) + 150 <= 210, "{both}");
    assert_eq!(u.launch.env, r2_env_refs());
    assert_eq!(u.launch.gpu.min_ram_gb, Some(96));
    let a = runtime_args(&p, &["https://a/upstream/t".into()], &p.cells);
    assert!(a.windows(2).any(|w| w == ["--family", "wan"]), "{a:?}");
    // One target alone: its own tree, the same disk.
    let mut one = request(&names[..4]);
    one.tier = "wan".into();
    let p = plan_oracle(&lab, &stacks, &one).expect("plan");
    assert_eq!(p.upstream[0].targets, ["wan22-ti2v"]);
    assert_eq!(
        p.upstream[0].start.up_steps,
        "info:box r2:wan22-ti2v-5b oracle:wan22-ti2v"
    );
    // A generation arm of the tier reads no reference: refused.
    let mut bad = request(&["wan13-dmd"]);
    bad.tier = "wan".into();
    let e = plan_oracle(&lab, &stacks, &bad).unwrap_err();
    assert!(e.contains("reads no upstream reference"), "{e}");
}

/// The dedicated tier (ADR-0019 §24, owner 2026-12-01): the wan5b arms on
/// `wan-oracle-r2` pick the `fastvideo-wan22` stack, and neither pod mounts a
/// volume or names a data centre (both `region = "any"`, weights source
/// `r2`), so the run goes wherever a PRO 6000 is in stock. The projection is
/// the two pods at their caps ($3.00/hr each, 4 h and 2 h) plus the readiness
/// cycles fv-deploy may replace.
#[test]
fn the_plan_of_the_wan5b_arms_on_wan_oracle_r2_picks_the_fastvideo_wan22_stack() {
    let (lab, stacks) = lab();
    let mut r = request(&[
        "wan5b-oracle",
        "wan5b-oracle-diff",
        "wan5b-oracle-exact",
        "wan5b-oracle-exact-diff",
    ]);
    r.tier = "wan-oracle-r2".into();
    let p = plan_oracle(&lab, &stacks, &r).expect("plan");
    assert_eq!(p.tier, "wan-oracle-r2");
    assert_eq!(p.upstream.len(), 1);
    let u = &p.upstream[0];
    assert_eq!(u.stack, "fastvideo-wan22");
    assert_eq!(u.targets, ["wan22-ti2v"]);
    assert_eq!(
        u.start.up_steps,
        "info:box r2:wan22-ti2v-5b oracle:wan22-ti2v"
    );
    assert_eq!(u.launch.disk.container_gb, 210);
    assert_eq!(u.launch.gpu.min_ram_gb, Some(96));
    assert_eq!(u.launch.env, r2_env_refs());
    assert_eq!(u.launch.placement.region, None);
    assert!(u.launch.placement.data_centers.is_empty());
    assert!(u.launch.placement.volume.is_none());
    assert_eq!(
        u.launch.weights,
        fastvideo_deploy::provider::WeightsSource::R2
    );
    let body = pod_create_body(&u.launch);
    assert!(body.get("mounts").is_none());
    assert!(body.get("dataCenterIds").is_none());
    // The runtime side: `pod up --family wan-oracle-r2`, whose own launch is
    // the tier's (`r2`, any data centre; tests/payload_golden.rs).
    let a = runtime_args(&p, &["https://a/upstream/t".into()], &p.cells);
    assert!(
        a.windows(2).any(|w| w == ["--family", "wan-oracle-r2"]),
        "{a:?}"
    );
    let tier = lab.tier("wan-oracle-r2").expect("tier");
    assert_eq!(tier.region, fastvideo_lab::plan::ANY_REGION);
    assert_eq!(tier.min_ram_gb, Some(64));
    assert!(
        (p.projection_usd - 3.0 * ((2.0 + 1.0 / 3.0) + (4.0 + 1.0 / 3.0))).abs() < 1e-9,
        "{}",
        p.projection_usd
    );
    // The `wan` tier still runs the same arms (its pod on the EU volume).
    r.tier = "wan".into();
    let p = plan_oracle(&lab, &stacks, &r).expect("plan");
    assert_eq!(p.upstream[0].stack, "fastvideo-wan22");
    // The fw22 arms alone: the other target of the same stack.
    let mut fw = request(&["fw22-oracle", "fw22-oracle-diff"]);
    fw.tier = "wan-oracle-r2".into();
    let p = plan_oracle(&lab, &stacks, &fw).expect("plan");
    assert_eq!(p.upstream[0].targets, ["fastwan22-ti2v"]);
}

/// `--capacity-wait-s` (one host at a time in stock, 2026-12-01): the
/// runtime side gets `pod up --capacity-wait-s N` only when N is positive,
/// and N plus the readiness timeout must fit the stock wait.
#[test]
fn the_capacity_wait_reaches_the_runtime_side_within_the_stock_wait() {
    let (lab, stacks) = lab();
    let mut r = request(&["wan5b-oracle", "wan5b-oracle-diff"]);
    r.tier = "wan-oracle-r2".into();
    let p = plan_oracle(&lab, &stacks, &r).expect("plan");
    let a = runtime_args(&p, &["https://a/upstream/t".into()], &p.cells);
    assert!(!a.iter().any(|x| x == "--capacity-wait-s"), "{a:?}");
    r.capacity_wait_s = 1800;
    let e = plan_oracle(&lab, &stacks, &r).unwrap_err();
    assert!(
        e.contains("--capacity-wait-s 1800") && e.contains("at most 1500 s"),
        "{e}"
    );
    r.stock_wait_s = 2700;
    let p = plan_oracle(&lab, &stacks, &r).expect("plan");
    assert_eq!(p.capacity_wait_s, 1800);
    let a = runtime_args(&p, &["https://a/upstream/t".into()], &p.cells);
    let i = a
        .iter()
        .position(|x| x == "--capacity-wait-s")
        .expect("the flag");
    assert_eq!(a[i + 1], "1800");
    assert_eq!(&a[a.len() - 2..], ["--yes", "--wait"]);
    assert!(a.windows(2).any(|w| w == ["--wall-cap-s", "7200"]), "{a:?}");
}

// ------------------------------------------------------------------ the plan

fn request(cells: &[&str]) -> OracleRequest {
    OracleRequest {
        tier: "oracle".into(),
        sha: SHA.into(),
        up_sha: UP_SHA.into(),
        image_tag: "latest".into(),
        cells: cells.iter().map(|c| (*c).to_owned()).collect(),
        extra_env: Vec::new(),
        runtime_tag: TAG.into(),
        upstream_tags: vec![
            "1234567-1024120001-aaaa".into(),
            "1234567-1024120002-bbbb".into(),
        ],
        runtime_cap_s: None,
        upstream_cap_s: None,
        stock_wait_s: STOCK_WAIT_S,
        capacity_wait_s: 0,
        via: Via::Live,
        refresh_reference: false,
        refs_wait_s: None,
        hold: false,
        oracle_bucket: None,
    }
}

const VSA: [&str; 5] = [
    "oracle-fasth3-4step-vsa",
    "oracle-fasth3-4step-vsa-diff",
    "oracle-fasth3-4step-vsa-f32",
    "oracle-fasth3-4step-vsa-f32-diff",
    "oracle-fasth3-4step-vsa-bf16-vs-f32",
];

#[test]
fn the_plan_brings_up_one_pod_per_stack_of_the_selected_targets() {
    let (lab, stacks) = lab();
    let p = plan_oracle(&lab, &stacks, &request(&VSA)).expect("plan");
    assert_eq!(p.upstream.len(), 1);
    let u = &p.upstream[0];
    assert_eq!(u.stack, "fastvideo");
    assert_eq!(u.targets, ["fasth3-4step-vsa"]);
    assert_eq!(
        u.start.up_steps,
        "info:box weights:h3-diffusers oracle:fasth3-4step-vsa"
    );
    assert_eq!(u.launch.name, "fv-lab-upstream-1234567-1024120001-aaaa");
    assert_eq!(
        u.launch.image,
        "ghcr.io/zaitrarrio/fastvideo-rs-upstream-fastvideo:latest"
    );
    assert_eq!(u.launch.gpu.min_ram_gb, Some(192));
    // No Hub token for the FastVideo stack: its pod env stays empty.
    assert!(u.launch.env.is_empty(), "{:?}", u.launch.env);
    assert_eq!(p.cells, VSA);
    assert_eq!(
        p.arms_by_target,
        [(
            "fasth3-4step-vsa".to_owned(),
            VSA.map(String::from).to_vec()
        )]
    );
    // The refs wait is what the upstream cap leaves: 14400 - 2100 - 1800.
    assert_eq!((p.stock_wait_s, p.refs_wait_s), (2100, 10500));
    // Two pods for 4 h each (the fastvideo stack at $3.00/hr, the oracle
    // tier at $2.50/hr), and two replaced readiness cycles (2 × 600 s) each.
    assert!(
        (p.projection_usd - (3.0 + 2.5) * (4.0 + 1.0 / 3.0)).abs() < 1e-9,
        "{}",
        p.projection_usd
    );
    // An LTX arm too: a second stack, its own tag, in lab/upstream.toml's order.
    let mut r = request(&["oracle-ltx25-512p", "oracle-ltx25-512p-diff", VSA[0]]);
    r.upstream_cap_s = Some(7200);
    r.runtime_cap_s = Some(5400);
    let p = plan_oracle(&lab, &stacks, &r).expect("plan");
    assert_eq!(
        p.upstream
            .iter()
            .map(|u| u.stack.as_str())
            .collect::<Vec<_>>(),
        ["fastvideo", "sol-ltx25"]
    );
    assert_eq!(
        p.upstream[1].launch.name,
        "fv-lab-upstream-1234567-1024120002-bbbb"
    );
    assert_eq!(
        p.upstream[1].start.up_steps,
        "info:box weights:ltx25 oracle:ltx25-512p"
    );
    assert_eq!(p.upstream[1].launch.disk.container_gb, 250);
    assert_eq!(p.upstream[1].launch.gpu.min_ram_gb, None);
    assert!(p
        .upstream
        .iter()
        .all(|u| u.start.cap_s == 7200 && u.launch.guards.cap_s == Some(7200)));
    assert_eq!(p.refs_wait_s, 7200 - 2100 - 1800);
    // The runtime pod 1.5 h and the sol-ltx25 pod 2 h at $2.50/hr, the
    // fastvideo pod 2 h at $3.00/hr, a readiness cycle (1/3 h) each.
    assert!(
        (p.projection_usd - (2.5 * (1.5 + 2.0 + 2.0 / 3.0) + 3.0 * (2.0 + 1.0 / 3.0))).abs() < 1e-9,
        "{}",
        p.projection_usd
    );
    // The tier's order, whatever --cells' order.
    assert_eq!(
        p.cells,
        [VSA[0], "oracle-ltx25-512p", "oracle-ltx25-512p-diff"]
    );
    // The runtime side's command: the served pods' bases, the arms, the cap.
    let a = runtime_args(
        &p,
        &["https://a-8000.proxy.runpod.net/upstream/t1".into()],
        &[VSA[0].into()],
    );
    assert_eq!(
        a,
        [
            "pod",
            "up",
            "--sha",
            SHA,
            "--family",
            "oracle",
            "--tag",
            TAG,
            "--cells",
            VSA[0],
            "--extra-env",
            "FV_ORACLE_URL=https://a-8000.proxy.runpod.net/upstream/t1",
            "--wall-cap-s",
            "5400",
            "--yes",
            "--wait"
        ]
    );
}

/// The tier's extra cells (ADR-0019 §20.3) are selected by arm like any
/// other: the GPU check's two clip-metric targets bring up one sol-ltx25 pod
/// whose steps are their union, once each, in the stack's order.
#[test]
fn the_plan_takes_the_extra_cells_by_arm() {
    let (lab, stacks) = lab();
    let arms =
        |c: &str| -> Vec<String> { lab.cells[c].arms.iter().map(|a| a.name.clone()).collect() };
    let mut cells = arms("oracle-ltx25-retake");
    cells.extend(arms("oracle-ltx25-a2v-i2v"));
    let names: Vec<&str> = cells.iter().map(String::as_str).collect();
    let p = plan_oracle(&lab, &stacks, &request(&names)).expect("plan");
    assert_eq!(p.upstream.len(), 1);
    assert_eq!(p.upstream[0].stack, "sol-ltx25");
    assert_eq!(p.upstream[0].targets, ["ltx25-a2v-i2v", "ltx25-retake"]);
    assert_eq!(
        p.upstream[0].start.up_steps,
        "info:box weights:ltx25 oracle:ltx25-a2v-i2v,ltx25-retake"
    );
    // weights:ltx25 reads the gated Lightricks/LTX-2.5: the pod's HF_TOKEN is
    // the owner's Runpod secret, by reference (ADR-0019 §20.7 "First attempt").
    assert_eq!(
        p.upstream[0]
            .launch
            .env
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect::<Vec<_>>(),
        [("HF_TOKEN", "{{ RUNPOD_SECRET_fv_hf_token }}")]
    );
    // The tier's order (extra cells in theirs), whatever --cells' order.
    let mut want = arms("oracle-ltx25-a2v-i2v");
    want.extend(arms("oracle-ltx25-retake"));
    assert_eq!(p.cells, want);
    // The GPU check fetches the runtime run's tree (metrics.txt and the
    // clips' copies): `pod up`'s fetch arguments, before --yes --wait.
    let mut p2 = p.clone();
    p2.runtime_fetch = vec![
        "--fetch-tree".into(),
        "--fetch-skip".into(),
        "/frames/".into(),
    ];
    let a = runtime_args(&p2, &["https://a/upstream/t".into()], &p2.cells);
    assert_eq!(
        a[a.len() - 5..],
        [
            "--fetch-tree",
            "--fetch-skip",
            "/frames/",
            "--yes",
            "--wait"
        ]
    );
    assert!(
        !runtime_args(&p, &["https://a/upstream/t".into()], &p.cells)
            .contains(&"--fetch-tree".to_owned())
    );
    // The guided target adds the dev view after the distilled one.
    let mut g = names.clone();
    g.push("oracle-ltx25-a2v-guided");
    let p = plan_oracle(&lab, &stacks, &request(&g)).expect("plan");
    assert_eq!(
        p.upstream[0].start.up_steps,
        "info:box weights:ltx25 weights:ltx25-dev oracle:ltx25-a2v-i2v,ltx25-retake,ltx25-a2v-guided"
    );
}

#[test]
fn the_plan_refuses_before_anything_exists() {
    let (lab, stacks) = lab();
    let refused = |r: OracleRequest, why: &str| {
        let e = plan_oracle(&lab, &stacks, &r).expect_err(why);
        assert!(e.contains(why), "{e} lacks {why}");
    };
    refused(request(&[]), "--cells");
    refused(request(&["nope"]), "is not an arm of tier `oracle`");
    let mut r = request(&VSA);
    r.tier = "rtx6000".into();
    refused(r, "reads no upstream reference");
    let mut r = request(&VSA);
    r.extra_env = vec!["FV_ORACLE_URL=https://x".into()];
    refused(r, "sets FV_ORACLE_URL");
    let mut r = request(&VSA);
    r.extra_env = vec!["FV_ORACLE_TARGETS=fasth3-4step-vsa".into()];
    refused(r, "FV_ORACLE_TARGETS");
    let mut r = request(&VSA);
    r.sha = "abc".into();
    refused(r, "7 lower-case hex");
    let mut r = request(&VSA);
    r.up_sha = SHA.into();
    refused(r, "40 lower-case hex");
    let mut r = request(&VSA);
    r.image_tag = "main".into();
    refused(r, "`latest` or `sha-<7 hex>`");
    let mut r = request(&VSA);
    r.runtime_cap_s = Some(14_401);
    refused(r, "can only be lowered");
    let mut r = request(&VSA);
    r.upstream_cap_s = Some(20_000);
    refused(r, "can only be lowered");
    let mut r = request(&VSA);
    r.stock_wait_s = 0;
    refused(r, "--stock-wait-s 0");
    let mut r = request(&VSA);
    r.refs_wait_s = Some(10_501);
    refused(r, "at most 10500 s");
    let mut r = request(&VSA);
    r.upstream_cap_s = Some(3600);
    refused(r, "at most 0 s");
    let mut r = request(&VSA);
    r.upstream_tags.clear();
    refused(r, "no upstream tag");
}

#[test]
fn the_balance_must_cover_every_pod_of_the_run() {
    let (lab, stacks) = lab();
    let p = plan_oracle(&lab, &stacks, &request(&VSA)).unwrap();
    let acct = |b: f64, s: Option<f64>| Account {
        provider: ProviderKind::RunpodPod,
        balance_usd: b,
        spend_per_hr_usd: s,
    };
    // $23.83 for the two pods at their caps with two replaced readiness
    // cycles each ($3.00 + $2.50 per hour over 4 h 20 min), $8 floor.
    assert!(check_balance(&acct(31.84, None), &p).is_ok());
    assert!(check_balance(&acct(31.83, None), &p).is_err());
    // What the account already spends counts over the run's longest cap.
    assert!(check_balance(&acct(35.84, Some(1.0)), &p).is_ok());
    assert!(check_balance(&acct(35.83, Some(1.0)), &p).is_err());
}

// ------------------------------------------------------------------ the driver

/// A scripted world. Times are seconds since the driver started (each sleep
/// adds its duration).
#[derive(Default)]
struct Fake {
    t: f64,
    events: Vec<String>,
    /// A stack whose pod does not come up.
    up_fails: Option<&'static str>,
    /// When each target's reference is served (absent: never).
    served_at: BTreeMap<&'static str, f64>,
    /// When a target's cell ends without a dump (`ORACLE_DONE` alone), and
    /// its exit (absent: never).
    no_dump_at: BTreeMap<&'static str, (f64, i32)>,
    /// How many asks for a served target still answer Pending (its listing
    /// a proxy error).
    flaky: BTreeMap<&'static str, usize>,
    /// Every ask: (time, target).
    asks: Vec<(f64, String)>,
    /// `--via r2`: what R2 answers for a target (absent: cannot ask), and
    /// when a pod's upload of a target is done (absent: at once), or fails.
    published: BTreeMap<&'static str, bool>,
    upload_at: BTreeMap<&'static str, f64>,
    upload_fails: BTreeMap<&'static str, &'static str>,
    keepalives: usize,
    /// When a stack's upstream run writes DONE / its pod is gone.
    finished_at: BTreeMap<&'static str, f64>,
    gone_at: BTreeMap<&'static str, f64>,
    start_fails: bool,
    /// Relative to the runtime start: its pod recorded, ORACLE_REFS_DONE, its exit.
    started: Option<f64>,
    pod_after: Option<f64>,
    refs_after: Option<f64>,
    exit_after: Option<(f64, bool)>,
    aborted: bool,
    interrupt_at: Option<f64>,
    /// How long each upstream pod takes to come up (s).
    up_takes: f64,
    fetch_fails: bool,
    down_fails: bool,
    ups: usize,
    /// When the caller lifts the hold (absent: never).
    hold_at: Option<f64>,
    urls: Vec<String>,
}

impl Fake {
    fn rt(&self, after: Option<f64>) -> bool {
        matches!((self.started, after), (Some(s), Some(a)) if self.t >= s + a)
    }
    fn count(&self, prefix: &str) -> usize {
        self.events.iter().filter(|e| e.starts_with(prefix)).count()
    }
    fn index(&self, e: &str) -> usize {
        self.events
            .iter()
            .position(|x| x == e)
            .unwrap_or_else(|| panic!("no event `{e}` in {:?}", self.events))
    }
}

impl OracleOps for Fake {
    fn reference_published(&mut self, target: &str, up7: &str) -> Option<bool> {
        self.events.push(format!("ask-r2 {target} {up7}"));
        self.published.get(target).copied()
    }
    fn upload_result(&mut self, pod: &UpPod, target: &str) -> Option<Result<(), String>> {
        if let Some(e) = self.upload_fails.get(target) {
            return Some(Err((*e).to_owned()));
        }
        let _ = pod;
        match self.upload_at.get(target) {
            Some(at) if self.t < *at => None,
            _ => Some(Ok(())),
        }
    }
    fn now(&self) -> f64 {
        self.t
    }
    fn sleep(&mut self, d: Duration) {
        self.t += d.as_secs_f64();
    }
    fn log(&mut self, _line: &str) {}
    fn interrupted(&self) -> bool {
        self.interrupt_at.is_some_and(|t| self.t >= t)
    }
    fn upstream_up(&mut self, p: &UpstreamPlan) -> Result<UpPod, String> {
        self.events.push(format!("up {}", p.stack));
        self.t += self.up_takes;
        if self.up_fails == Some(p.stack.as_str()) {
            return Err("no capacity".into());
        }
        self.ups += 1;
        let id = format!("pod{}", self.ups);
        Ok(UpPod {
            stack: p.stack.clone(),
            url: format!("https://{id}-8000.proxy.runpod.net"),
            id,
            tag: p.start.tag.clone(),
            targets: p.targets.clone(),
        })
    }
    fn reference(&mut self, _pod: &UpPod, target: &str) -> RefState {
        self.asks.push((self.t, target.to_owned()));
        if self.served_at.get(target).is_some_and(|t| self.t >= *t) {
            match self.flaky.get_mut(target) {
                Some(n) if *n > 0 => {
                    *n -= 1;
                    RefState::Pending
                }
                _ => RefState::Served,
            }
        } else if let Some((_, e)) = self.no_dump_at.get(target).filter(|(t, _)| self.t >= *t) {
            RefState::NoDump(format!(
                "ORACLE_DONE without oracle-dump.tar; cell exit {e}"
            ))
        } else {
            RefState::Pending
        }
    }
    fn upstream_state(&mut self, pod: &UpPod) -> UpState {
        let s = pod.stack.as_str();
        if self.gone_at.get(s).is_some_and(|t| self.t >= *t) {
            UpState::Gone
        } else if self.finished_at.get(s).is_some_and(|t| self.t >= *t) {
            UpState::Finished
        } else {
            UpState::Running
        }
    }
    fn keepalive(&mut self, pod: &UpPod) {
        self.keepalives += 1;
        self.events.push(format!("keepalive {}", pod.id));
    }
    fn runtime_start(&mut self, args: &[String]) -> Result<(), String> {
        self.events.push(format!("start {}", args.join(" ")));
        if self.start_fails {
            return Err("spawn failed".into());
        }
        self.started = Some(self.t);
        Ok(())
    }
    fn runtime_pod(&mut self) -> Option<RuntimePod> {
        self.rt(self.pod_after).then(|| RuntimePod {
            id: "rt".into(),
            url: "https://rt-8000.proxy.runpod.net".into(),
            tag: TAG.into(),
        })
    }
    fn runtime_refs_done(&mut self, _rt: &RuntimePod) -> bool {
        self.rt(self.refs_after)
    }
    fn runtime_exit(&mut self) -> Option<bool> {
        if self.aborted {
            return Some(false);
        }
        let (after, ok) = self.exit_after?;
        self.rt(Some(after)).then_some(ok)
    }
    fn runtime_stop(&mut self) {
        self.events.push("stop".into());
        self.aborted = true;
    }
    fn runtime_wait(&mut self, limit: Duration) -> Option<bool> {
        assert_eq!(limit, Duration::from_secs(600));
        self.events.push("wait".into());
        self.runtime_exit()
    }
    fn publish_urls(&mut self, urls: &[String]) {
        self.events.push(format!("urls {}", urls.join(",")));
        self.urls = urls.to_vec();
    }
    fn hold_released(&mut self) -> bool {
        self.hold_at.is_some_and(|t| self.t >= t)
    }
    fn upstream_fetch(&mut self, pod: &UpPod) -> Result<(), String> {
        self.events.push(format!("fetch {}", pod.id));
        if self.fetch_fails {
            Err("proxy 502".into())
        } else {
            Ok(())
        }
    }
    fn upstream_down(&mut self, pod: &UpPod) -> Result<(), String> {
        self.events.push(format!("down {}", pod.id));
        if self.down_fails {
            Err("HTTP 500".into())
        } else {
            Ok(())
        }
    }
}

fn plan(cells: &[&str]) -> OraclePlan {
    let (lab, stacks) = lab();
    plan_oracle(&lab, &stacks, &request(cells)).expect("plan")
}

/// Every pod that came up was deleted exactly once.
fn all_deleted(f: &Fake) {
    for i in 1..=f.ups {
        let id = format!("pod{i}");
        assert_eq!(f.count(&format!("down {id}")), 1, "{id}: {:?}", f.events);
    }
}

/// Every pod that came up was fetched and deleted exactly once, fetch first.
fn all_released(f: &Fake) {
    for i in 1..=f.ups {
        let id = format!("pod{i}");
        assert_eq!(f.count(&format!("fetch {id}")), 1, "{id}: {:?}", f.events);
        assert_eq!(f.count(&format!("down {id}")), 1, "{id}: {:?}", f.events);
        assert!(f.index(&format!("fetch {id}")) < f.index(&format!("down {id}")));
    }
}

#[test]
fn the_driver_waits_for_the_reference_then_runs_and_releases_on_refs_done() {
    let p = plan(&VSA);
    let mut f = Fake {
        served_at: [("fasth3-4step-vsa", 600.0)].into(),
        pod_after: Some(300.0),
        refs_after: Some(600.0),
        exit_after: Some((1500.0, true)),
        ..Fake::default()
    };
    let r = drive(&mut f, &p);
    assert!(r.ok(), "{:?}", r.problems);
    assert_eq!(r.served, ["fasth3-4step-vsa"]);
    assert_eq!(r.runtime_ok, Some(true));
    assert_eq!(r.upstream.len(), 1);
    assert_eq!(
        r.upstream[0].released,
        "the runtime pod has every reference"
    );
    // Order: up, keepalives while the reference is made, the runtime side
    // with the pod's base, keepalives, release, and nothing after the release.
    assert_eq!(f.events[0], "up fastvideo");
    let start = f
        .events
        .iter()
        .position(|e| e.starts_with("start "))
        .expect("started");
    // The served bases are published (`--url-file`) right before the start.
    assert_eq!(
        f.events[start - 1],
        "urls https://pod1-8000.proxy.runpod.net/upstream/1234567-1024120001-aaaa"
    );
    assert!(f.events[1..start - 1].iter().all(|e| e == "keepalive pod1"));
    assert_eq!(
        start - 2,
        10,
        "a keepalive a minute for the 600 s of the reference"
    );
    assert!(f.events[start].contains(
        "--extra-env FV_ORACLE_URL=https://pod1-8000.proxy.runpod.net/upstream/1234567-1024120001-aaaa"
    ));
    assert!(f.events[start].contains(&format!("--cells {}", VSA.join(","))));
    let fetch = f.index("fetch pod1");
    assert!(start < fetch && fetch + 1 == f.index("down pod1"));
    assert!(f.events[start + 1..fetch]
        .iter()
        .all(|e| e == "keepalive pod1"));
    assert_eq!(
        f.events.len(),
        fetch + 2,
        "nothing after the release: {:?}",
        f.events
    );
    all_released(&f);
    // The run took until the runtime side ended, not the upstream pod's life.
    assert!(f.t >= 600.0 + 1500.0);
}

#[test]
fn the_upstream_pods_go_when_the_runtime_side_ends_without_refs_done() {
    let p = plan(&VSA);
    let mut f = Fake {
        served_at: [("fasth3-4step-vsa", 0.0)].into(),
        pod_after: Some(300.0),
        exit_after: Some((900.0, false)),
        ..Fake::default()
    };
    let r = drive(&mut f, &p);
    assert!(!r.ok());
    assert_eq!(r.runtime_ok, Some(false));
    assert_eq!(r.upstream[0].released, "the runtime side ended");
    assert!(r.problems.iter().any(|x| x.contains("runtime side failed")));
    all_released(&f);
}

#[test]
fn no_runtime_pod_within_the_stock_wait_stops_it_and_releases() {
    let p = plan(&VSA);
    let mut f = Fake {
        served_at: [("fasth3-4step-vsa", 0.0)].into(),
        pod_after: None,
        ..Fake::default()
    };
    let r = drive(&mut f, &p);
    assert!(!r.ok());
    assert!(
        r.problems
            .iter()
            .any(|x| x == "no runtime pod after 2100 s"),
        "{:?}",
        r.problems
    );
    assert_eq!(r.upstream[0].released, "no runtime pod after 2100 s");
    // Asked to stop, the upstream pods released, then waited for.
    assert!(f.index("stop") < f.index("fetch pod1"));
    assert!(f.index("down pod1") < f.index("wait"));
    all_released(&f);
    assert!(f.t >= 2100.0 && f.t < 2100.0 + 61.0, "{}", f.t);
}

#[test]
fn a_reference_never_served_releases_without_a_runtime_pod() {
    let mut p = plan(&VSA);
    p.refs_wait_s = 3600;
    let mut f = Fake::default();
    let r = drive(&mut f, &p);
    assert!(!r.ok());
    assert_eq!(r.missing, ["fasth3-4step-vsa"]);
    assert!(!r.runtime_started);
    assert_eq!(f.count("start "), 0);
    assert_eq!(r.upstream[0].released, "no reference was served");
    all_released(&f);
    assert!(f.t >= 3600.0 && f.t < 3661.0);
}

#[test]
fn an_upstream_run_that_ends_without_its_reference_is_not_waited_for() {
    // Two stacks: the LTX reference is served, the H3 run ends without its.
    let p = plan(&[
        VSA[0],
        VSA[1],
        "oracle-ltx25-512p",
        "oracle-ltx25-512p-diff",
    ]);
    let mut f = Fake {
        served_at: [("ltx25-512p", 120.0)].into(),
        finished_at: [("fastvideo", 300.0)].into(),
        pod_after: Some(60.0),
        refs_after: Some(120.0),
        exit_after: Some((600.0, true)),
        ..Fake::default()
    };
    let r = drive(&mut f, &p);
    assert_eq!(r.served, ["ltx25-512p"]);
    assert_eq!(r.missing, ["fasth3-4step-vsa"]);
    assert!(!r.ok(), "a missing reference fails the run");
    // The H3 pod went before the runtime side started; the runtime side ran
    // the LTX arms only, against the LTX pod alone.
    let start = f
        .events
        .iter()
        .position(|e| e.starts_with("start "))
        .unwrap();
    assert!(f.index("down pod1") < start);
    assert!(f.events[start].contains("--cells oracle-ltx25-512p,oracle-ltx25-512p-diff "));
    assert!(f.events[start].contains("FV_ORACLE_URL=https://pod2-8000.proxy.runpod.net/upstream/"));
    assert!(!f.events[start].contains("pod1"));
    assert_eq!(r.upstream[0].released, "none of its references was served");
    assert_eq!(
        r.upstream[1].released,
        "the runtime pod has every reference"
    );
    all_released(&f);
    // Waited until the H3 run ended (300 s), not the refs wait.
    assert!(f.t < 300.0 + 120.0 + 600.0 + 120.0);
}

/// The §20.7 check's arms (ADR-0019 §20.7): one sol-ltx25 pod, two targets.
fn metrics_plan() -> OraclePlan {
    let (lab, stacks) = lab();
    let mut cells: Vec<String> = Vec::new();
    for c in ["oracle-ltx25-a2v-i2v", "oracle-ltx25-retake"] {
        cells.extend(lab.cells[c].arms.iter().map(|a| a.name.clone()));
    }
    let names: Vec<&str> = cells.iter().map(String::as_str).collect();
    plan_oracle(&lab, &stacks, &request(&names)).expect("plan")
}

/// The 2026-10-26 §20.7 run: the upstream weights step failed (a gated Hub
/// repository without a token), both cells exited 2 and wrote `ORACLE_DONE`
/// without a dump. Served means a dump exists: both targets are missing with
/// the reason, no runtime pod is made, the upstream pod is released at once
/// (not at the references' deadline) and the run fails.
#[test]
fn oracle_done_without_a_dump_is_missing_and_no_runtime_pod_starts() {
    let p = metrics_plan();
    let mut f = Fake {
        no_dump_at: [("ltx25-a2v-i2v", (120.0, 2)), ("ltx25-retake", (180.0, 2))].into(),
        pod_after: Some(0.0),
        refs_after: Some(0.0),
        exit_after: Some((0.0, true)),
        ..Fake::default()
    };
    let r = drive(&mut f, &p);
    assert!(!r.ok());
    assert!(r.served.is_empty(), "{:?}", r.served);
    assert_eq!(r.missing, ["ltx25-a2v-i2v", "ltx25-retake"]);
    assert_eq!(
        r.problems,
        ["references not served: ltx25-a2v-i2v (ORACLE_DONE without oracle-dump.tar; cell exit 2), ltx25-retake (ORACLE_DONE without oracle-dump.tar; cell exit 2)"]
    );
    assert!(!r.runtime_started);
    assert_eq!(f.count("start "), 0);
    assert_eq!(f.count("urls "), 0);
    assert_eq!(r.upstream.len(), 1);
    assert_eq!(r.upstream[0].released, "no reference was served");
    all_released(&f);
    // Released at the poll after the second cell ended, not at the deadline.
    assert!(f.t >= 180.0 && f.t < 180.0 + 61.0, "{}", f.t);
}

/// One reference with its dump, one without: the runtime side runs the
/// served target's arms only, and the run still fails, naming why.
#[test]
fn a_reference_without_its_dump_drops_its_arms_and_fails_the_run() {
    let p = metrics_plan();
    let mut f = Fake {
        served_at: [("ltx25-a2v-i2v", 120.0)].into(),
        no_dump_at: [("ltx25-retake", (60.0, 2))].into(),
        pod_after: Some(60.0),
        refs_after: Some(120.0),
        exit_after: Some((600.0, true)),
        ..Fake::default()
    };
    let r = drive(&mut f, &p);
    assert_eq!(r.served, ["ltx25-a2v-i2v"]);
    assert_eq!(r.missing, ["ltx25-retake"]);
    assert_eq!(
        r.problems,
        ["references not served: ltx25-retake (ORACLE_DONE without oracle-dump.tar; cell exit 2)"]
    );
    assert!(!r.ok());
    let start = f
        .events
        .iter()
        .find(|e| e.starts_with("start "))
        .expect("started");
    assert!(start.contains("--cells oracle-ltx25-a2v-i2v,"), "{start}");
    assert!(!start.contains("retake"), "{start}");
    assert_eq!(r.runtime_ok, Some(true));
    all_released(&f);
}

/// Review of #218: `ORACLE_DONE` and `DONE` in one poll window (§19.7's run
/// wrote both at 17:29:26), and the listing answering a proxy error once. The
/// pod reads Finished, but its pending reference is asked again
/// (`FINAL_ASKS`, `FINAL_ASK_GAP_S` apart) before it fails: served.
#[test]
fn a_finished_pod_is_asked_again_before_its_reference_fails() {
    let p = plan(&VSA);
    let mut f = Fake {
        served_at: [("fasth3-4step-vsa", 300.0)].into(),
        finished_at: [("fastvideo", 300.0)].into(),
        flaky: [("fasth3-4step-vsa", 1)].into(),
        pod_after: Some(60.0),
        refs_after: Some(120.0),
        exit_after: Some((600.0, true)),
        ..Fake::default()
    };
    let r = drive(&mut f, &p);
    assert!(r.ok(), "{:?}", r.problems);
    assert_eq!(r.served, ["fasth3-4step-vsa"]);
    assert!(r.runtime_started);
    // Asked at 300 (the proxy error), then again at once: no sleep needed.
    let at300: Vec<f64> = f
        .asks
        .iter()
        .map(|(t, _)| *t)
        .filter(|t| *t >= 300.0)
        .collect();
    assert_eq!(at300, [300.0, 300.0], "{:?}", f.asks);
    all_released(&f);

    // A listing that keeps failing: FINAL_ASKS more asks, FINAL_ASK_GAP_S
    // apart, then the target fails as before (no runtime pod).
    let mut f = Fake {
        served_at: [("fasth3-4step-vsa", 300.0)].into(),
        finished_at: [("fastvideo", 300.0)].into(),
        flaky: [("fasth3-4step-vsa", 99)].into(),
        ..Fake::default()
    };
    let r = drive(&mut f, &p);
    assert_eq!(r.missing, ["fasth3-4step-vsa"]);
    assert!(!r.runtime_started);
    let late: Vec<f64> = f
        .asks
        .iter()
        .map(|(t, _)| *t)
        .filter(|t| *t >= 300.0)
        .collect();
    assert_eq!(
        late.len(),
        1 + FINAL_ASKS as usize,
        "the poll's ask and the final ones: {late:?}"
    );
    assert_eq!(
        late.last().copied(),
        Some(300.0 + (FINAL_ASKS as f64 - 1.0) * FINAL_ASK_GAP_S as f64)
    );
    all_released(&f);
}

#[test]
fn a_gone_upstream_pod_drops_its_targets() {
    let p = plan(&VSA);
    let mut f = Fake {
        gone_at: [("fastvideo", 120.0)].into(),
        ..Fake::default()
    };
    let r = drive(&mut f, &p);
    assert_eq!(r.missing, ["fasth3-4step-vsa"]);
    assert_eq!(f.count("start "), 0);
    all_released(&f);
    assert!(f.t < 200.0);
}

#[test]
fn a_second_upstream_pod_that_fails_releases_the_first() {
    let p = plan(&[VSA[0], "oracle-ltx25-512p"]);
    let mut f = Fake {
        up_fails: Some("sol-ltx25"),
        ..Fake::default()
    };
    let r = drive(&mut f, &p);
    assert!(!r.ok());
    assert!(r.problems[0].contains("upstream pod (sol-ltx25) did not come up: no capacity"));
    assert_eq!(
        f.events,
        ["up fastvideo", "up sol-ltx25", "fetch pod1", "down pod1"]
    );
    assert!(!r.runtime_started);
    // The first stack failing creates nothing more.
    let mut f = Fake {
        up_fails: Some("fastvideo"),
        ..Fake::default()
    };
    let r = drive(&mut f, &p);
    assert!(!r.ok());
    assert_eq!(f.events, ["up fastvideo"]);
}

#[test]
fn a_runtime_side_that_does_not_start_releases() {
    let p = plan(&VSA);
    let mut f = Fake {
        served_at: [("fasth3-4step-vsa", 0.0)].into(),
        start_fails: true,
        ..Fake::default()
    };
    let r = drive(&mut f, &p);
    assert!(!r.ok());
    assert!(r
        .problems
        .iter()
        .any(|x| x.contains("did not start: spawn failed")));
    assert_eq!(r.upstream[0].released, "the runtime side did not start");
    all_released(&f);
}

#[test]
fn an_interrupt_stops_the_runtime_side_and_releases() {
    let p = plan(&VSA);
    let mut f = Fake {
        served_at: [("fasth3-4step-vsa", 0.0)].into(),
        pod_after: Some(60.0),
        exit_after: Some((10_000.0, true)),
        interrupt_at: Some(600.0),
        ..Fake::default()
    };
    let r = drive(&mut f, &p);
    assert!(!r.ok());
    // Stop, delete the upstream pods without a fetch (it may take 900 s a
    // file), then wait for the runtime side.
    assert!(f.index("stop") < f.index("down pod1"));
    assert!(f.index("down pod1") < f.index("wait"));
    assert_eq!(f.count("fetch "), 0, "{:?}", f.events);
    assert_eq!(r.upstream[0].released, "interrupted");
    assert_eq!(
        r.upstream[0].fetched,
        Err("not fetched (interrupted)".into())
    );
    all_deleted(&f);
    // Interrupted while the reference is made: no runtime side at all.
    let mut f = Fake {
        interrupt_at: Some(120.0),
        ..Fake::default()
    };
    let r = drive(&mut f, &p);
    assert!(!r.ok() && !r.runtime_started);
    assert_eq!(f.count("fetch "), 0);
    all_deleted(&f);
}

#[test]
fn a_failed_upstream_delete_fails_the_run_and_a_failed_fetch_does_not_stop_the_delete() {
    let p = plan(&VSA);
    let mut f = Fake {
        served_at: [("fasth3-4step-vsa", 0.0)].into(),
        pod_after: Some(0.0),
        refs_after: Some(60.0),
        exit_after: Some((120.0, true)),
        fetch_fails: true,
        down_fails: true,
        ..Fake::default()
    };
    let r = drive(&mut f, &p);
    assert_eq!(r.runtime_ok, Some(true));
    assert!(!r.ok());
    assert!(r
        .problems
        .iter()
        .any(|x| x.contains("not deleted: HTTP 500")));
    assert_eq!(r.upstream[0].fetched, Err("proxy 502".into()));
    all_released(&f);
}

#[test]
fn a_hold_keeps_the_upstream_pods_for_another_reader_until_lifted() {
    let (lab, stacks) = lab();
    let mut r = request(&VSA);
    r.hold = true;
    let p = plan_oracle(&lab, &stacks, &r).expect("plan");
    assert!(p.hold);
    assert_eq!(p.hold_limit_s, 14_400 - 900);
    // The runtime pod has every reference at 600 s; the hold is lifted at
    // 1200 s (the other reader done): the release waits for it.
    let mut f = Fake {
        served_at: [("fasth3-4step-vsa", 0.0)].into(),
        pod_after: Some(300.0),
        refs_after: Some(600.0),
        exit_after: Some((3000.0, true)),
        hold_at: Some(1200.0),
        ..Fake::default()
    };
    let rep = drive(&mut f, &p);
    assert!(rep.ok(), "{:?}", rep.problems);
    assert_eq!(
        rep.upstream[0].released,
        "the runtime pod has every reference; the hold is lifted"
    );
    // The URL was published before the runtime side started.
    let urls = f.index("urls https://pod1-8000.proxy.runpod.net/upstream/1234567-1024120001-aaaa");
    let start = f
        .events
        .iter()
        .position(|e| e.starts_with("start "))
        .unwrap();
    assert!(urls < start);
    // Released at the first tick at or after 1200 s, keepalives until then.
    let fetch = f.index("fetch pod1");
    assert_eq!(
        f.events[start + 1..fetch]
            .iter()
            .filter(|e| *e == "keepalive pod1")
            .count(),
        21,
        "a keepalive a minute from 0 s to 1200 s: {:?}",
        f.events
    );
    all_released(&f);
    // The runtime side ends first: the release still waits for the hold.
    let mut f = Fake {
        served_at: [("fasth3-4step-vsa", 0.0)].into(),
        pod_after: Some(60.0),
        exit_after: Some((600.0, true)),
        hold_at: Some(2400.0),
        ..Fake::default()
    };
    let rep = drive(&mut f, &p);
    assert_eq!(
        rep.upstream[0].released,
        "the runtime side ended; the hold is lifted"
    );
    assert!(f.t >= 2400.0 && f.t < 2461.0, "{}", f.t);
    all_released(&f);
    // Never lifted: the hold's limit releases them.
    let mut f = Fake {
        served_at: [("fasth3-4step-vsa", 0.0)].into(),
        pod_after: Some(60.0),
        exit_after: Some((600.0, true)),
        ..Fake::default()
    };
    let rep = drive(&mut f, &p);
    assert_eq!(
        rep.upstream[0].released,
        "the runtime side ended; the hold's limit passed"
    );
    assert!(f.t >= 13_500.0 && f.t < 13_561.0, "{}", f.t);
    all_released(&f);
    // The stock wait does not wait for a hold.
    let mut f = Fake {
        served_at: [("fasth3-4step-vsa", 0.0)].into(),
        ..Fake::default()
    };
    let rep = drive(&mut f, &p);
    assert_eq!(rep.upstream[0].released, "no runtime pod after 2100 s");
    all_released(&f);
}

#[test]
fn the_references_deadline_counts_from_the_first_create() {
    // Two stacks, each 1500 s to come up: the deadline (the upstream cap less
    // the stock wait and the fetch reserve) counts from before the first
    // create, so the first pod's cap is never passed while waiting.
    let mut p = plan(&[VSA[0], "oracle-ltx25-512p"]);
    p.refs_wait_s = 3600;
    let mut f = Fake {
        up_takes: 1500.0,
        ..Fake::default()
    };
    let r = drive(&mut f, &p);
    assert_eq!(r.missing.len(), 2);
    assert!(f.t >= 3600.0 && f.t < 3661.0, "{}", f.t);
    all_released(&f);
}

#[test]
fn without_refs_done_the_upstream_pods_go_a_fetch_reserve_after_the_runtime_pod_is_ready() {
    let p = plan(&VSA);
    let mut f = Fake {
        served_at: [("fasth3-4step-vsa", 0.0)].into(),
        pod_after: Some(300.0),
        exit_after: Some((5000.0, true)),
        ..Fake::default()
    };
    let r = drive(&mut f, &p);
    assert_eq!(
        r.upstream[0].released,
        "no ORACLE_REFS_DONE 1800 s after the runtime pod was ready"
    );
    // Released at 300 + 1800 s, not when the runtime side ended (5000 s).
    let keepalives = f.count("keepalive pod1");
    assert_eq!(keepalives, (300 + 1800) / 60 + 1, "{:?}", f.events);
    assert_eq!(r.runtime_pod.as_ref().map(|p| p.id.as_str()), Some("rt"));
    all_released(&f);
}

#[test]
fn a_hold_does_not_keep_the_pods_after_a_failed_runtime_side() {
    let (lab, stacks) = lab();
    let mut r = request(&VSA);
    r.hold = true;
    let p = plan_oracle(&lab, &stacks, &r).expect("plan");
    let mut f = Fake {
        served_at: [("fasth3-4step-vsa", 0.0)].into(),
        pod_after: Some(60.0),
        exit_after: Some((600.0, false)),
        hold_at: Some(5000.0),
        ..Fake::default()
    };
    let rep = drive(&mut f, &p);
    assert_eq!(rep.upstream[0].released, "the runtime side ended");
    assert!(f.t < 700.0, "{}", f.t);
    all_released(&f);
}

// ------------------------------------------------------------------ --via r2

/// The wan5b arms on `wan-oracle-r2` through the R2-staged flow (ADR-0019
/// §24, owner 2026-12-01 "support both oracle flows").
fn r2_request() -> OracleRequest {
    let mut r = request(&[
        "wan5b-oracle",
        "wan5b-oracle-diff",
        "wan5b-oracle-exact",
        "wan5b-oracle-exact-diff",
    ]);
    r.tier = "wan-oracle-r2".into();
    r.via = Via::R2;
    r
}

fn r2_plan() -> OraclePlan {
    let (lab, stacks) = lab();
    plan_oracle(&lab, &stacks, &r2_request()).expect("plan")
}

/// The oracle references' bucket (owner 2026-12-02): unset, both sides use the
/// default `fv-oracle-refs` and no bucket is passed; set, it rides to both
/// sides as a plain env var; the weights bucket and a bad name are refused;
/// the live flow passes none.
#[test]
fn the_r2_plan_passes_a_configured_oracle_bucket_to_both_sides_and_refuses_the_weights_bucket() {
    let (lab, stacks) = lab();
    let default = r2_plan();
    assert!(!default
        .extra_env
        .iter()
        .any(|e| e.contains("ORACLE_R2_BUCKET")));
    assert!(!default.upstream[0]
        .start
        .extra_env
        .iter()
        .any(|e| e.contains("ORACLE_R2_BUCKET")));
    let mut r = r2_request();
    r.oracle_bucket = Some("fv-oracle-test".into());
    let p = plan_oracle(&lab, &stacks, &r).expect("plan");
    assert!(p.upstream[0]
        .start
        .extra_env
        .contains(&"FV_ORACLE_R2_BUCKET=fv-oracle-test".to_owned()));
    let a = runtime_args(&p, &[], &p.cells);
    assert!(
        a.contains(&"FV_ORACLE_R2_BUCKET=fv-oracle-test".to_owned()),
        "{a:?}"
    );
    assert!(!upstream_start_command(&p.upstream[0].start)
        .expect("command")
        .contains("fv-weights"));
    for bad in ["fv-weights", "Bad_Name", "-x-", "ab"] {
        let mut r = r2_request();
        r.oracle_bucket = Some(bad.into());
        assert!(plan_oracle(&lab, &stacks, &r).is_err(), "{bad}");
    }
    let mut live = r2_request();
    live.via = Via::Live;
    live.oracle_bucket = Some("fv-oracle-test".into());
    let p = plan_oracle(&lab, &stacks, &live).expect("plan");
    assert!(!p.upstream[0]
        .start
        .extra_env
        .iter()
        .any(|e| e.contains("ORACLE_R2_BUCKET")));
}

/// The r2 plan: the upstream pod's steps end with the publish step, its env
/// names the image reference.json records, the runtime side gets
/// `FV_ORACLE_R2=<up7>` and no `FV_ORACLE_URL`; a volume tier (no R2 key on
/// its pod) and `--hold-upstream` are refused.
#[test]
fn the_r2_plan_publishes_upstream_and_points_the_runtime_side_at_r2() {
    let (lab, stacks) = lab();
    let p = r2_plan();
    assert_eq!(p.via, Via::R2);
    assert_eq!(p.up7, "1234567");
    let u = &p.upstream[0];
    assert_eq!(u.stack, "fastvideo-wan22");
    assert_eq!(
        u.start.up_steps,
        "info:box r2:wan22-ti2v-5b oracle:wan22-ti2v r2up:wan22-ti2v@1234567"
    );
    assert!(
        u.start
            .extra_env
            .iter()
            .any(|e| e
                == "FV_UPSTREAM_IMAGE=ghcr.io/zaitrarrio/fastvideo-rs-upstream-fastvideo:latest"),
        "{:?}",
        u.start.extra_env
    );
    // The publish step's key: the references' own, beside the weights'.
    let mut want = r2_env_refs();
    want.extend(oracle_r2_env_refs());
    assert_eq!(u.launch.env, want);
    let cmd = upstream_start_command(&u.start).expect("command");
    assert!(cmd.contains("r2up:wan22-ti2v@1234567"));
    assert!(cmd.contains("FV_UPSTREAM_IMAGE="));
    let a = runtime_args(&p, &[], &p.cells);
    assert!(
        a.windows(2)
            .any(|w| w == ["--extra-env", "FV_ORACLE_R2=1234567"]),
        "{a:?}"
    );
    assert!(!a.iter().any(|x| x.starts_with("FV_ORACLE_URL=")), "{a:?}");
    assert!(a.windows(2).any(|w| w == ["--family", "wan-oracle-r2"]));
    // The live plan is untouched: no publish step, FV_ORACLE_URL.
    let mut live = r2_request();
    live.via = Via::Live;
    let p = plan_oracle(&lab, &stacks, &live).expect("plan");
    assert_eq!(
        p.upstream[0].start.up_steps,
        "info:box r2:wan22-ti2v-5b oracle:wan22-ti2v"
    );
    assert!(p.upstream[0]
        .start
        .extra_env
        .iter()
        .all(|e| !e.starts_with("FV_UPSTREAM_IMAGE")));
    let a = runtime_args(&p, &["https://a/upstream/t".into()], &p.cells);
    assert!(
        a.iter().any(|x| x == "FV_ORACLE_URL=https://a/upstream/t"),
        "{a:?}"
    );
    // Refusals.
    let mut vol = request(&VSA);
    vol.via = Via::R2;
    let e = plan_oracle(&lab, &stacks, &vol).unwrap_err();
    assert!(e.contains("no R2 setup on its pod"), "{e}");
    let mut hold = r2_request();
    hold.hold = true;
    let e = plan_oracle(&lab, &stacks, &hold).unwrap_err();
    assert!(e.contains("--hold-upstream"), "{e}");
    assert_eq!(Via::parse("r2"), Ok(Via::R2));
    assert_eq!(Via::parse("live"), Ok(Via::Live));
    assert!(Via::parse("http").is_err());
}

/// Not yet published: the upstream pod comes up, serves and publishes its
/// reference, is fetched and deleted before the runtime side starts, with
/// no keepalive; the runtime side then runs on R2.
#[test]
fn the_r2_driver_publishes_releases_then_runs_the_runtime_side() {
    let p = r2_plan();
    let mut f = Fake {
        published: [("wan22-ti2v", false)].into(),
        served_at: [("wan22-ti2v", 600.0)].into(),
        upload_at: [("wan22-ti2v", 700.0)].into(),
        finished_at: [("fastvideo-wan22", 720.0)].into(),
        pod_after: Some(300.0),
        exit_after: Some((1500.0, true)),
        ..Fake::default()
    };
    let r = drive(&mut f, &p);
    assert!(r.ok(), "{:?}", r.problems);
    assert_eq!(r.served, ["wan22-ti2v"]);
    assert_eq!(r.runtime_ok, Some(true));
    assert_eq!(f.keepalives, 0, "no keepalive in the r2 flow");
    assert_eq!(f.events[0], "ask-r2 wan22-ti2v 1234567");
    assert_eq!(f.events[1], "up fastvideo-wan22");
    let fetch = f.index("fetch pod1");
    let down = f.index("down pod1");
    let start = f
        .events
        .iter()
        .position(|e| e.starts_with("start "))
        .expect("started");
    assert!(fetch < down && down < start, "{:?}", f.events);
    assert!(f.events[start].contains("--extra-env FV_ORACLE_R2=1234567"));
    assert!(!f.events[start].contains("FV_ORACLE_URL"));
    assert!(
        !f.events.iter().any(|e| e.starts_with("urls ")),
        "no URL file"
    );
    assert_eq!(r.upstream.len(), 1);
    assert!(
        r.upstream[0].released.contains("published"),
        "{}",
        r.upstream[0].released
    );
    all_deleted(&f);
    // The driver cannot ask R2 (no key here): the pod is created all the same.
    let mut f = Fake {
        served_at: [("wan22-ti2v", 600.0)].into(),
        finished_at: [("fastvideo-wan22", 720.0)].into(),
        pod_after: Some(300.0),
        exit_after: Some((1500.0, true)),
        ..Fake::default()
    };
    let r = drive(&mut f, &p);
    assert!(r.ok(), "{:?}", r.problems);
    assert_eq!(f.events[1], "up fastvideo-wan22");
}

/// Already published: no upstream pod; the runtime side runs on the
/// published reference. With --refresh-reference it is refused instead.
#[test]
fn the_r2_driver_reuses_a_published_reference_and_refuses_to_refresh_it() {
    let p = r2_plan();
    let mut f = Fake {
        published: [("wan22-ti2v", true)].into(),
        pod_after: Some(300.0),
        exit_after: Some((900.0, true)),
        ..Fake::default()
    };
    let r = drive(&mut f, &p);
    assert!(r.ok(), "{:?}", r.problems);
    assert_eq!(r.served, ["wan22-ti2v"]);
    assert!(
        !f.events.iter().any(|e| e.starts_with("up ")),
        "{:?}",
        f.events
    );
    assert_eq!(f.ups, 0);
    assert!(f
        .events
        .iter()
        .any(|e| e.starts_with("start ") && e.contains("FV_ORACLE_R2=1234567")));
    let (lab, stacks) = lab();
    let mut req = r2_request();
    req.refresh_reference = true;
    let p = plan_oracle(&lab, &stacks, &req).expect("plan");
    let mut f = Fake {
        published: [("wan22-ti2v", true)].into(),
        ..Fake::default()
    };
    let r = drive(&mut f, &p);
    assert!(!r.ok());
    assert_eq!(f.ups, 0);
    assert!(!f.events.iter().any(|e| e.starts_with("start ")));
    assert!(
        r.problems.iter().any(|p| p.contains("never overwritten")),
        "{:?}",
        r.problems
    );
}

/// The upload refused (the pod's key is read-only): the pod is released,
/// nothing runs, and the refusal is in the problems.
#[test]
fn the_r2_driver_stops_when_the_upload_is_refused() {
    let p = r2_plan();
    let mut f = Fake {
        published: [("wan22-ti2v", false)].into(),
        served_at: [("wan22-ti2v", 600.0)].into(),
        upload_fails: [(
            "wan22-ti2v",
            "R2 write refused (HTTP 403): the oracle key (Runpod secrets fv_oracle_r2_*) cannot write bucket fv-oracle-refs",
        )]
        .into(),
        finished_at: [("fastvideo-wan22", 720.0)].into(),
        pod_after: Some(300.0),
        exit_after: Some((1500.0, true)),
        ..Fake::default()
    };
    let r = drive(&mut f, &p);
    assert!(!r.ok());
    assert!(r.served.is_empty());
    assert_eq!(r.missing, ["wan22-ti2v"]);
    assert!(!r.runtime_started);
    assert!(!f.events.iter().any(|e| e.starts_with("start ")));
    all_deleted(&f);
    assert!(
        r.problems
            .iter()
            .any(|p| p.contains("upload failed: R2 write refused (HTTP 403)")),
        "{:?}",
        r.problems
    );
}
