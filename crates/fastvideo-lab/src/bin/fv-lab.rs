//! `fv-lab`: the validation driver (docs/adr/0019-fv-lab.md, docs/dev/fv-lab.md).
//!
//! ```text
//! fv-lab run <tier|cell> [--dry-run] [--cells a,b] [--work D] [--scratch D] [--tag T]
//!                 [--baseline-sha <7>] [--runs-dir D]
//!                 the on-pod runner (runpod-matrix.sh's frame, the cells of lab/);
//!                 --dry-run prints each arm's command line and writes nothing
//! fv-lab gate <run dir> [--family T] [--cells a,b] [--out D] [--check] [--gpucheck B] [--policy F]
//!                 a finished run's promotion gates and verdicts, evaluated again from
//!                 its files into <run dir>.regate (no GPU): exit 0 all passed, 1 a failure
//!                 or nothing evaluated; --check: 1 when the run's files differ from those
//! fv-lab check    parse and validate lab/tiers.toml, lab/cells/*.toml and lab/upstream.toml
//! fv-lab schema tiers|cell|upstream
//! fv-lab pod up --sha <7> --family <tier> [--yes] [--wait] [--cells …] [--extra-env K=V …]
//!                 [--baseline-sha <7>]   (required by a tier with `bin = "baseline"` arms)
//!                 [--wall-cap-s S]       (lower the tier's wall cap)
//!                 one pod of the tier on fv-deploy's guards: price cap, $8 floor, EU
//!                 volume, backstop at the tier's wall cap, ready within 600 s (3 cycles);
//!                 without --yes it prints the plan; --wait also waits, fetches and deletes
//! fv-lab pod status <id> | fetch <id> [--wait] [--down] [--fetch-tree [--fetch-skip ERE] [--fetch-max-mb N]]
//!                 | down <id> | reap [--yes] [--account]
//!                 --fetch-tree: the whole run directory (runpod-http.sh FV_FETCH_TREE=1)
//!                 reap: the pods recorded here past their cap; --account: every
//!                 fv-lab-<tier>-<sha7>-<MMDDHHMMSS>-<hex4> pod past its tier's cap
//! fv-lab oracle --sha <7> --cells <arms…> [--yes] [--family oracle] [--up-sha <commit>]
//!                 [--upstream-image-tag latest|sha-<7>] [--extra-env K=V …] [--wall-cap-s S]
//!                 [--upstream-wall-cap-s S] [--stock-wait-s S] [--refs-wait-s S] [--tag T]
//!                 an oracle run (ADR-0019 §19): the upstream reference pods of
//!                 lab/upstream.toml up (fv-deploy's guards, as `pod up`), their references
//!                 waited for, the tier's runtime pod (`pod up --wait`) with FV_ORACLE_URL,
//!                 the upstream pods fetched and deleted on ORACLE_REFS_DONE, on the stock
//!                 wait or on any failure; without --yes it prints the plan (no key needed)
//! fv-lab gold check [--max-age-days N] [--today YYYY-MM-DD]
//!                 every gold file parses and resolves against families/, a validated
//!                 commit exists (git), and the per-variant validation age (Markdown)
//! fv-lab gold cells [--write | --check]
//!                 the `gold` tier's cells, generated from lab/gold/ and families/
//! fv-lab report tiers [--runs artifacts/runpod/<tier>/<tag>[,<tag dir>…]] [--check] [--out F]
//!                 docs/perf/tiers.md from the gold files and one run set (several
//!                 runs of one tier and commit, e.g. a gold run split with --cells, as one)
//! fv-lab report summary <run dir> [--kind tier|hd|h3-graphs|h3-tier-options|h3-trim-nvfp4|fasth3-nvfp4]
//!                 [--family T] [--json OUT]
//!                 what a run's summary scripts printed, from its files (the retired
//!                 families' live.log lines, hd_report.py, the experiments' *-summary.py)
//! fv-lab report table --kind sol-bench|timings <run dir>... [--json F] [--out F] [--stdout]
//!                 sol_bench_table.py (and its results.json), timings.sh (timings.md)
//! fv-lab backstop --kind K --id ID --deadline T --armed-file F   (started by `pod up`)
//! ```
//!
//! The Runpod key comes from `RUNPOD_API_KEY` and is never printed.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use clap::{Args, Parser, Subcommand};
use serde_json::json;

use fastvideo_deploy::boot::env::BootEnv;
use fastvideo_deploy::boot::http::ReqwestHttp;
use fastvideo_deploy::boot::sys::{
    Clock, Http, LogSink, RealClock, Request, Response, StderrLog, SysError,
};
use fastvideo_deploy::guard::{self, run_backstop, DetachedBackstop};
use fastvideo_deploy::launch::{ghcr_resolve, utc_stamp};
use fastvideo_deploy::lifecycle::{Deployer, Ledger, UpOptions};
use fastvideo_deploy::provider::runpod::{Pod, RunpodApi, RunpodUrls, API_KEY_VAR};
use fastvideo_deploy::provider::{
    Instance, InstanceId, InstanceState, Provider, ProviderKind, ReachOptions,
};

use fastvideo_lab::oracle::{
    check_balance, check_full_sha, drive, plan_oracle, reference_base, runtime_args, OracleRequest,
    Stacks, UPSTREAM_FAMILY,
};
use fastvideo_lab::oracle_live::LiveOps;
use fastvideo_lab::plan::{Lab, Paths, Tier, TierWeights};
use fastvideo_lab::pod::{
    baseline_for_pod, check_cells, check_sha7_named, fetch_run, fetch_tree, judge_run, launch,
    name_taken, or_delete, random_suffix, reap_account, reap_recorded, run_dir, run_tag,
    undeleted_in_ledger, wait_done, wait_limit_s, write_record, Done, FetchSkip, LabPod, PodRecord,
    StartOptions, TreeFetch, RUN_DEADLINE_RESERVE_S,
};
use fastvideo_lab::run::{dry_run_lines, gate_selection, Decision, RunConfig, RunError, Runner};
use fastvideo_lab::schema;
use fastvideo_lab::weights::{check_off_volume, R2Key, R2Setup, TreeSources, WEIGHTS_DIR};
use fastvideo_lab::{experiments, goldcell, goldcheck, report, summary, table};

/// `-V` / `--version`: the tools release this binary was built as
/// (`FV_RELEASE_VERSION` at build time, docs/dev/tools-releases.md; the
/// release gate checks it), else the workspace version.
const VERSION: &str = match option_env!("FV_RELEASE_VERSION") {
    Some(v) => v,
    None => env!("CARGO_PKG_VERSION"),
};

#[derive(Parser)]
#[command(
    name = "fv-lab",
    version = VERSION,
    about = "The lab's validation driver: run a tier's cells on a pod, and the pod itself (docs/dev/fv-lab.md)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run a tier (or one cell) on this GPU box.
    Run(RunArgs),
    /// Re-evaluate a finished run's gates and verdicts from its files (no GPU).
    Gate(GateArgs),
    /// Parse and validate lab/tiers.toml and lab/cells/*.toml.
    Check {
        #[arg(long)]
        root: Option<PathBuf>,
    },
    /// Print a JSON Schema (tiers, cell).
    Schema { name: String },
    /// A Runpod pod for a tier.
    #[command(subcommand)]
    Pod(PodCmd),
    /// An oracle run: the upstream reference pods, the runtime tier with
    /// FV_ORACLE_URL, and their release (ADR-0019 §19).
    Oracle(OracleArgs),
    /// The gold files: the CI check and the `gold` tier's cells.
    #[command(subcommand)]
    Gold(GoldCmd),
    /// Reports generated from run sets.
    #[command(subcommand)]
    Report(ReportCmd),
    /// The detached backstop `pod up` starts (not for direct use).
    #[command(hide = true)]
    Backstop {
        #[arg(long)]
        kind: String,
        #[arg(long)]
        id: String,
        #[arg(long)]
        deadline: f64,
        #[arg(long)]
        armed_file: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum GoldCmd {
    /// Every gold file parses and resolves against families/*.toml, every
    /// `last_validated.commit` is a commit here, and the validation age per
    /// variant (Markdown on stdout, for $GITHUB_STEP_SUMMARY).
    Check {
        /// Fail when a validated variant is older than this (default: warn only).
        #[arg(long)]
        max_age_days: Option<i64>,
        /// The day ages are counted to (default today, UTC).
        #[arg(long)]
        today: Option<String>,
        #[arg(long)]
        root: Option<PathBuf>,
    },
    /// The `gold` tier's cells (lab/cells/gold-<variant>.toml), generated from
    /// the gold and family files: print them, write them, or check them.
    Cells {
        #[arg(long, conflicts_with = "check")]
        write: bool,
        #[arg(long)]
        check: bool,
        #[arg(long)]
        root: Option<PathBuf>,
    },
}

#[derive(Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
enum SummaryKind {
    /// The lines the retired families' script branches copied into live.log.
    Tier,
    /// scripts/gpu/hd_report.py (without the keyframe sharpness).
    Hd,
    /// scripts/gpu/experiments/h3-graphs-summary.py.
    H3Graphs,
    /// scripts/gpu/experiments/h3-tier-options-summary.py.
    H3TierOptions,
    /// scripts/gpu/experiments/h3-trim-nvfp4-summary.py.
    H3TrimNvfp4,
    /// scripts/gpu/experiments/fasth3-nvfp4-summary.py.
    Fasth3Nvfp4,
}

#[derive(Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
enum TableKind {
    /// scripts/gpu/sol_bench_table.py: our sol-bench cells and sol-engine's numbers.
    SolBench,
    /// scripts/gpu/timings.sh: a validate.sh run's stage reports (<run>/remote/*.json).
    Timings,
}

#[derive(Subcommand)]
enum ReportCmd {
    /// docs/perf/tiers.md: the gold variants as one run set measured them.
    Tiers {
        /// The run set, relative to the root (artifacts/runpod/<tier>/<tag>);
        /// several runs of one tier and one commit, repeated or comma
        /// separated (so a run directory must not contain a comma), are
        /// rendered as one (an arm that passed in more than one run is
        /// refused); with --check, default the runs the committed file names.
        #[arg(long, value_delimiter = ',')]
        runs: Option<Vec<String>>,
        /// Fail when the committed file differs from the rendering.
        #[arg(long)]
        check: bool,
        /// The table (default docs/perf/tiers.md under the root).
        #[arg(long)]
        out: Option<PathBuf>,
        /// Print instead of writing.
        #[arg(long, conflicts_with = "check")]
        stdout: bool,
        /// The gold files (default lab/gold under the root).
        #[arg(long)]
        gold: Option<PathBuf>,
        #[arg(long)]
        root: Option<PathBuf>,
    },
    /// One run directory's summary, read from its files: what the replaced
    /// summary scripts printed (docs/adr/0019-fv-lab.md §13).
    Summary {
        /// The run directory (artifacts/runpod/<tier>/<tag>, or an experiment's fetch).
        run_dir: PathBuf,
        #[arg(long, value_enum, default_value = "tier")]
        kind: SummaryKind,
        /// The tier (`--kind tier`; default the run directory's parent's name).
        #[arg(long)]
        family: Option<String>,
        /// Also write the summary's record (`--json OUT` of the h3-tier-options,
        /// h3-trim-nvfp4 and fasth3-nvfp4 scripts).
        #[arg(long)]
        json: Option<PathBuf>,
        #[arg(long)]
        root: Option<PathBuf>,
    },
    /// A table over run directories (sol-bench) or a validate.sh run's timings.
    Table {
        #[arg(long, value_enum)]
        kind: TableKind,
        /// Run directories (sol-bench: each holding <cell>/benchmark.json;
        /// timings: one validate.sh run directory).
        #[arg(required = true)]
        runs: Vec<PathBuf>,
        /// sol-bench: where results.json goes (default: the first run
        /// directory's parent, as sol_bench_table.py writes it).
        #[arg(long)]
        json: Option<PathBuf>,
        /// timings: where timings.md goes (default <run>/timings.md).
        #[arg(long)]
        out: Option<PathBuf>,
        /// Print only; write no results.json / timings.md.
        #[arg(long)]
        stdout: bool,
    },
}

#[derive(Args)]
struct RunArgs {
    /// A tier of lab/tiers.toml (`rtx6000`, `gold`) or a cell of lab/cells/.
    target: String,
    /// Every arm of the tier (`fv-lab run gold --all`): the default for a
    /// tier, said explicitly; not with --cells.
    #[arg(long, conflicts_with = "cells")]
    all: bool,
    /// Print the command lines (as runpod-matrix.sh FV_DRY_RUN=1); run and write nothing.
    #[arg(long)]
    dry_run: bool,
    /// The tier whose run directory a single cell writes into.
    #[arg(long)]
    family: Option<String>,
    /// Only these arms (FV_CELLS; comma or space separated).
    #[arg(long)]
    cells: Option<String>,
    /// The volume mount, weights under <work>/weights (FV_WORK, /workspace).
    #[arg(long)]
    work: Option<PathBuf>,
    /// Where everything is written (FV_SCRATCH, default <work>).
    #[arg(long)]
    scratch: Option<PathBuf>,
    /// The run tag: runs/<tier>/<tag> (FV_RUN_TAG).
    #[arg(long)]
    tag: Option<String>,
    /// The run directory itself, instead of <scratch>/runs/<tier>/<tag>
    /// (FV_RUNS_DIR, as runpod-matrix.sh reads it: one run's cells into another's
    /// directory).
    #[arg(long)]
    runs_dir: Option<PathBuf>,
    /// fv-gpucheck (FV_GPUCHECK).
    #[arg(long)]
    gpucheck: Option<PathBuf>,
    /// Per-arm wall cap in s, 0 = none (FV_GEN_TIMEOUT_S; default the tier's).
    #[arg(long)]
    cell_timeout_s: Option<u64>,
    /// The commit whose runtime image's fv-gpucheck the `bin = "baseline"`
    /// arms run (FV_BASELINE_SHA; fetched by scripts/gpu/fetch-baseline.sh).
    #[arg(long)]
    baseline_sha: Option<String>,
    /// The root holding lab/ and scripts/gpu (FV_LAB_ROOT; default: found above
    /// the current directory, then above this binary).
    #[arg(long)]
    root: Option<PathBuf>,
}

#[derive(Args)]
struct GateArgs {
    /// The run directory: a fetched `artifacts/runpod/<tier>/<tag>` or a pod's
    /// `<scratch>/runs/<tier>/<tag>`.
    run_dir: PathBuf,
    /// The tier (default: the run directory's parent's name).
    #[arg(long)]
    family: Option<String>,
    /// Only these arms (default: the run's `<tier>.arms.json`, which `fv-lab
    /// run` writes; without it, every arm of the tier when the run holds them
    /// all, else an error: pass the arms the run selected).
    #[arg(long)]
    cells: Option<String>,
    /// Where the re-evaluated gate reports and verdicts go (default: a sibling
    /// `<run dir>.regate`); never the run directory or inside it.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Compare the derived files with the run's own (verdicts, evidence and
    /// diffs byte for byte, gate reports by status): exit 1 on any
    /// difference, whether the verdicts pass or not.
    #[arg(long)]
    check: bool,
    /// fv-gpucheck for the promotion gates (FV_GPUCHECK; any build, the gate
    /// is CPU only); needed only when the tier has gates.
    #[arg(long)]
    gpucheck: Option<PathBuf>,
    /// The gate policy (FV_GATE_POLICY; default <root>/scripts/gpu/gate-policy.toml).
    #[arg(long)]
    policy: Option<PathBuf>,
    #[arg(long)]
    root: Option<PathBuf>,
}

#[derive(Subcommand)]
enum PodCmd {
    /// Create a pod for the tier and wait until it serves its run directory.
    Up(UpArgs),
    /// The pod's state, its server and the run's last log lines.
    Status(IdArgs),
    /// Fetch the run into artifacts/runpod/<tier>/<tag>/.
    Fetch {
        #[command(flatten)]
        id: IdArgs,
        /// Wait for the run to finish first.
        #[arg(long)]
        wait: bool,
        /// Delete the pod after the fetch.
        #[arg(long)]
        down: bool,
        #[command(flatten)]
        tree: TreeArgs,
    },
    /// Delete a pod (recorded here or not), or with --from-ledger every pod the
    /// ledger shows created and not deleted.
    Down(DownArgs),
    /// Delete the pods `pod up` recorded on this machine that are older than
    /// their wall cap (+10 min).
    Reap {
        /// Delete (without it, only list).
        #[arg(long)]
        yes: bool,
        /// Account-wide instead: every pod named fv-lab-<known tier>-<sha7>-<MMDDHHMMSS>-<4 hex>
        /// past its tier's cap, whoever created it.
        #[arg(long)]
        account: bool,
        #[arg(long)]
        root: Option<PathBuf>,
        #[arg(long)]
        state_dir: Option<PathBuf>,
    },
}

/// `runpod-http.sh`'s `FV_FETCH_TREE=1`, `FV_FETCH_SKIP`, `FV_FETCH_MAX_MB`.
#[derive(Args, Clone)]
struct TreeArgs {
    /// Mirror the whole run directory instead of the summaries (frames, mp4s,
    /// wavs, every file; FV_FETCH_TREE=1).
    #[arg(long)]
    fetch_tree: bool,
    /// Relative paths (`<tier>/<tag>/…`) not to fetch: an extended regular
    /// expression of alternatives of literal text, `.`, `^` and `$`
    /// (FV_FETCH_SKIP; e.g. `/frames/`).
    #[arg(long, requires = "fetch_tree")]
    fetch_skip: Option<String>,
    /// Files above this many MiB are not fetched (FV_FETCH_MAX_MB, default 400; 0: no limit).
    #[arg(long, requires = "fetch_tree")]
    fetch_max_mb: Option<u64>,
}

impl TreeArgs {
    /// The tree fetch asked for, checked (the skip pattern parses).
    fn tree(&self) -> Result<Option<TreeFetch>, String> {
        if !self.fetch_tree {
            return Ok(None);
        }
        Ok(Some(TreeFetch {
            skip: self
                .fetch_skip
                .as_deref()
                .map(FetchSkip::parse)
                .transpose()?,
            max_mb: self.fetch_max_mb.unwrap_or(400),
        }))
    }
}

#[derive(Args)]
struct UpArgs {
    /// The commit whose runtime image the pod boots (7 hex digits).
    #[arg(long)]
    sha: String,
    /// The tier (lab/tiers.toml).
    #[arg(long)]
    family: String,
    /// Create (without it: print the plan).
    #[arg(long)]
    yes: bool,
    /// Then wait for the run, fetch it and delete the pod.
    #[arg(long)]
    wait: bool,
    /// Only these arms (FV_CELLS on the pod).
    #[arg(long, num_args = 1..)]
    cells: Vec<String>,
    /// K=V settings for the run (FV_EXTRA_ENV).
    #[arg(long, num_args = 1..)]
    extra_env: Vec<String>,
    /// LPIPS in the compares (FV_LPIPS=1).
    #[arg(long)]
    lpips: bool,
    /// The baseline commit of a tier with `bin = "baseline"` arms
    /// (FV_BASELINE_SHA on the pod; required for such a tier).
    #[arg(long)]
    baseline_sha: Option<String>,
    /// The run tag (default <sha>-<MMDDHHMMSS>-<4 random hex>).
    #[arg(long)]
    tag: Option<String>,
    /// A wall cap in seconds below the tier's `wall_cap_s` (runpod-http.sh's
    /// FV_POD_CAP_S): the backstop's deadline and the pod's own cap. Never 0
    /// and never above the tier's.
    #[arg(long)]
    wall_cap_s: Option<u64>,
    /// Retry a create refused for want of capacity (no host for the GPU at
    /// the quote) every 75 s for up to this long (s; fv-deploy
    /// `UpOptions::capacity_wait_s`). 0: one try, as before.
    #[arg(long, default_value_t = 0)]
    capacity_wait_s: u64,
    /// With --wait: how the run is fetched.
    #[command(flatten)]
    tree: TreeArgs,
    #[arg(long)]
    root: Option<PathBuf>,
    /// Ledger, pod records, backstop logs (default <root>/artifacts/fv-lab).
    #[arg(long)]
    state_dir: Option<PathBuf>,
}

#[derive(Args)]
struct OracleArgs {
    /// The commit whose runtime image the runtime pod boots (7 hex digits).
    #[arg(long)]
    sha: String,
    /// The runtime tier (lab/tiers.toml), one whose cells read upstream references.
    #[arg(long, default_value = fastvideo_lab::oracle::ORACLE_TIER)]
    family: String,
    /// The arms to run (whole targets: e.g. every arm of oracle-fasth3-4step-vsa).
    #[arg(long, num_args = 1..)]
    cells: Vec<String>,
    /// The commit the upstream pods clone for scripts/gpu/upstream (default:
    /// --sha), resolved to its full hash with git.
    #[arg(long)]
    up_sha: Option<String>,
    /// The upstream images' tag: `latest` (pinned to its digest at create) or `sha-<7>`.
    #[arg(long, default_value = "latest")]
    upstream_image_tag: String,
    /// More K=V settings for the runtime run (FV_EXTRA_ENV; not FV_ORACLE_URL).
    #[arg(long, num_args = 1..)]
    extra_env: Vec<String>,
    /// A wall cap below the runtime tier's (s).
    #[arg(long)]
    wall_cap_s: Option<u64>,
    /// A wall cap below the upstream stacks' (s).
    #[arg(long)]
    upstream_wall_cap_s: Option<u64>,
    /// How long the runtime pod may take to be ready before the upstream pods
    /// are released and the run fails (s).
    #[arg(long, default_value_t = fastvideo_lab::oracle::STOCK_WAIT_S)]
    stock_wait_s: u64,
    /// The runtime side's `pod up --capacity-wait-s`: retry its create every
    /// 75 s for up to this long when no host has capacity (s), within the
    /// stock wait (it must leave the readiness timeout: capacity wait + 600
    /// <= --stock-wait-s). 0: one try. The upstream pods stay up meanwhile
    /// (the driver's keepalive).
    #[arg(long, default_value_t = 0)]
    capacity_wait_s: u64,
    /// How long the references may take, counted from the first upstream
    /// create (s; default: what the upstream cap leaves after the stock wait
    /// and the fetch).
    #[arg(long)]
    refs_wait_s: Option<u64>,
    /// The runtime run's tag (default <sha>-<MMDDHHMMSS>-<4 random hex>).
    #[arg(long)]
    tag: Option<String>,
    /// How the references reach the runtime pod: `live` (the upstream pods
    /// serve them over HTTP and stay up until fetched: two hosts at once) or
    /// `r2` (each upstream pod publishes its reference into the oracle references' R2 bucket
    /// (fv-oracle-refs, with its own key) as oracle/<target>/<up7> and is released; the runtime pod
    /// fetches it from there: one host at a time; a published reference is
    /// reused and its upstream pod not created). ADR-0019 §24.
    #[arg(long, default_value = "live")]
    via: String,
    /// With --via r2: refuse a reference already published for this
    /// --up-sha instead of reusing it (the same up_sha is the same reference
    /// and is never overwritten: a new reference needs a new --up-sha).
    #[arg(long)]
    refresh_reference: bool,
    /// Write the served references' base URLs (FV_ORACLE_URL's value) to this
    /// file once they are served, before the runtime pod is created.
    #[arg(long)]
    url_file: Option<PathBuf>,
    /// Keep the upstream pods until this file exists (another reader of the
    /// same references, e.g. the GPU check's script side; ADR-0019 §19.7),
    /// at most until their cap less 15 min; the stock wait, a failed runtime
    /// side and an interrupt release them at once.
    #[arg(long)]
    hold_upstream: Option<PathBuf>,
    /// The runtime side's fetch (`pod up --wait`'s): the whole run directory
    /// with --fetch-tree (the clip-metric targets' metrics.txt and clips,
    /// ADR-0019 §20.6), else the summaries.
    #[command(flatten)]
    tree: TreeArgs,
    /// Create (without it: print the plan).
    #[arg(long)]
    yes: bool,
    #[arg(long)]
    root: Option<PathBuf>,
    /// Ledger, pod records, backstop logs (default <root>/artifacts/fv-lab).
    #[arg(long)]
    state_dir: Option<PathBuf>,
}

#[derive(Args)]
struct DownArgs {
    /// The pod id (no record needed).
    #[arg(
        required_unless_present = "from_ledger",
        conflicts_with = "from_ledger"
    )]
    id: Option<String>,
    /// Every pod `<state>/ledger.tsv` records as created (`runpod-pod-created`)
    /// and not deleted: the cleanup after an interrupted `pod up`, whose record
    /// is only written once the pod is ready (docs/adr/0023-lab-report-and-ci-bridge.md §4).
    #[arg(long)]
    from_ledger: bool,
    #[arg(long)]
    root: Option<PathBuf>,
    #[arg(long)]
    state_dir: Option<PathBuf>,
}

#[derive(Args)]
struct IdArgs {
    /// The pod id `pod up` printed.
    id: String,
    #[arg(long)]
    root: Option<PathBuf>,
    #[arg(long)]
    state_dir: Option<PathBuf>,
}

fn env_nonempty(k: &str) -> Option<String> {
    std::env::var(k).ok().filter(|v| !v.is_empty())
}

fn find_root(arg: Option<&PathBuf>) -> Result<PathBuf, String> {
    if let Some(r) = arg
        .cloned()
        .or_else(|| env_nonempty("FV_LAB_ROOT").map(PathBuf::from))
    {
        return Ok(r);
    }
    let cwd = std::env::current_dir().map_err(|e| e.to_string())?;
    if let Some(r) = Lab::find_root(&cwd) {
        return Ok(r);
    }
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    exe.parent().and_then(Lab::find_root).ok_or_else(|| {
        "no lab/tiers.toml above the current directory or this binary (--root)".into()
    })
}

fn print_json(v: &impl serde::Serialize) {
    match serde_json::to_string_pretty(v) {
        Ok(s) => println!("{s}"),
        Err(e) => eprintln!("[fv-lab] json: {e}"),
    }
}

/// `FV_ORACLE_URL`: base URLs separated by spaces (the script's) or commas.
fn oracle_urls(s: &str) -> Vec<String> {
    s.split(|c: char| c.is_whitespace() || c == ',')
        .filter(|u| !u.is_empty())
        .map(|u| u.trim_end_matches('/').to_owned())
        .collect()
}

fn split_list(s: &str) -> Vec<String> {
    s.split([',', ' '])
        .filter(|x| !x.is_empty())
        .map(str::to_owned)
        .collect()
}

// ------------------------------------------------------------------ run

fn cmd_run(a: &RunArgs) -> Result<ExitCode, String> {
    let root = find_root(a.root.as_ref())?;
    let lab = Lab::load(&root).map_err(|e| e.to_string())?;
    let only: Option<Vec<String>> = a
        .cells
        .clone()
        .or_else(|| env_nonempty("FV_CELLS"))
        .map(|s| split_list(&s));
    // A tier's extra cells run when the selection names one of their arms
    // (ADR-0019 §20.3).
    let (tier, cells) = lab
        .resolve_selected(&a.target, a.family.as_deref(), only.as_deref())
        .map_err(|e| e.to_string())?;
    // A script knob no tier reads (a retired family's mode knob, b4a's
    // FV_B4A_CELLS) would be ignored: refused (`knobs`; ADR-0019 §11.5, §12).
    fastvideo_lab::knobs::check_run_env(&tier.name, env_nonempty)?;
    if a.all && tier.name != a.target {
        return Err(format!(
            "--all runs a whole tier; `{}` is a cell (of `{}`)",
            a.target, tier.name
        ));
    }
    let mut cfg = RunConfig::new(&tier.name, &root);
    cfg.work = a
        .work
        .clone()
        .or_else(|| env_nonempty("FV_WORK").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("/workspace"));
    cfg.scratch = a
        .scratch
        .clone()
        .or_else(|| env_nonempty("FV_SCRATCH").map(PathBuf::from))
        .unwrap_or_else(|| cfg.work.clone());
    cfg.tag = a.tag.clone().or_else(|| env_nonempty("FV_RUN_TAG"));
    cfg.runs_dir = a
        .runs_dir
        .clone()
        .or_else(|| env_nonempty("FV_RUNS_DIR").map(PathBuf::from));
    if let Some(b) = a
        .gpucheck
        .clone()
        .or_else(|| env_nonempty("FV_GPUCHECK").map(PathBuf::from))
    {
        cfg.bin = b;
    }
    cfg.cell_timeout_s = match (a.cell_timeout_s, env_nonempty("FV_GEN_TIMEOUT_S")) {
        (Some(t), _) => t,
        (None, Some(t)) => t
            .parse()
            .map_err(|_| format!("FV_GEN_TIMEOUT_S `{t}` is not a number of seconds"))?,
        (None, None) => tier.cell_timeout_s,
    };
    cfg.only = only;
    cfg.lpips = env_nonempty("FV_LPIPS").as_deref() == Some("1");
    cfg.gate_policy = env_nonempty("FV_GATE_POLICY").map(PathBuf::from);
    cfg.aux_dir = env_nonempty("FV_AUX_DIR").map(PathBuf::from);
    cfg.tae_dir = env_nonempty("FV_TAE_DIR").map(PathBuf::from);
    cfg.baseline_sha = a
        .baseline_sha
        .clone()
        .or_else(|| env_nonempty("FV_BASELINE_SHA"));
    // The oracle cells' references (ADR-0019 §15): the upstream pods' base
    // URLs, space or comma separated (a comma is what `pod up --extra-env`
    // can carry), and how long a reference may take there.
    cfg.oracle_urls = env_nonempty("FV_ORACLE_URL")
        .map(|u| oracle_urls(&u))
        .unwrap_or_default();
    // Or the oracle references' R2 bucket (`fv-lab oracle --via r2`): the upstream commit
    // whose references are the trees oracle/<target>/<up7>.
    cfg.oracle_r2 = env_nonempty("FV_ORACLE_R2");
    if let Some(u) = &cfg.oracle_r2 {
        check_sha7_named("FV_ORACLE_R2", u).map_err(|e| e.to_string())?;
        // The references' own bucket and key (owner 2026-12-02), never the
        // weights store's: the key is held in memory, handed to the plan
        // step alone.
        if let Some(b) = env_nonempty(fastvideo_lab::weights::ORACLE_R2_BUCKET_ENV) {
            fastvideo_lab::weights::check_oracle_bucket(&b)?;
            cfg.oracle_bucket = Some(b);
        }
        cfg.oracle_key = R2Key::oracle_from_env(env_nonempty);
    }
    // http(s) only: the upstream pods' proxy (review of #202).
    if let Some(u) = cfg
        .oracle_urls
        .iter()
        .find(|u| !fastvideo_lab::run::oracle_url_ok(u, false))
    {
        return Err(format!(
            "FV_ORACLE_URL entry `{u}` is not an http(s):// URL (the upstream pods' base URL)"
        ));
    }
    if let Some(w) = env_nonempty("FV_ORACLE_WAIT_S") {
        cfg.oracle_wait_s = w
            .parse()
            .map_err(|_| format!("FV_ORACLE_WAIT_S `{w}` is not a number of seconds"))?;
    }
    if let Some(sha) = &cfg.baseline_sha {
        check_sha7_named("--baseline-sha / FV_BASELINE_SHA", sha).map_err(|e| e.to_string())?;
    }
    if Lab::needs_baseline(&cells) && cfg.baseline_sha.is_none() {
        return Err(format!(
            "{} runs baseline arms: pass --baseline-sha <7> (FV_BASELINE_SHA), the baseline commit",
            a.target
        ));
    }
    // A `volume+r2` tier (ADR-0019 §16): `{weights}` is the merged root on
    // the scratch disk, and the trees the volume lacks come from R2; an `r2`
    // tier (§16.11) mounts no volume, so every tree comes from R2. The key
    // is read here (the Runpod secrets fill these in on the pod), held in
    // memory and handed to the plan step only.
    if matches!(tier.weights, TierWeights::VolumeR2 | TierWeights::R2) {
        let r2_root = cfg.scratch.join(WEIGHTS_DIR);
        if let Err(e) = check_off_volume(&cfg.scratch, &r2_root, &cfg.work) {
            eprintln!("[fv-lab] FATAL: {e}");
            return Ok(ExitCode::from(2));
        }
        let sources = if tier.weights.mounts_volume() {
            TreeSources::load(&root)?
        } else {
            TreeSources::load_r2_only(&root)?
        };
        cfg.r2 = Some(R2Setup::new(
            sources,
            &cfg.scratch,
            R2Key::from_env(env_nonempty),
        ));
    }
    cfg.deadline = match env_nonempty("FV_RUN_DEADLINE") {
        None => None,
        Some(d) => Some(
            d.parse::<u64>()
                .map_err(|_| format!("FV_RUN_DEADLINE `{d}` is not unix seconds"))?
                as f64,
        ),
    };
    let paths: Paths = cfg.paths();
    let steps = Lab::steps(&cells, &cfg.bin, &paths).map_err(|e| e.to_string())?;
    if a.dry_run {
        use std::io::Write as _;
        let now = RealClock.now();
        let mut out = std::io::stdout().lock();
        for l in dry_run_lines(&cfg, &steps) {
            if writeln!(out, "[{}] {l}", fastvideo_deploy::boot::sys::utc_hms(now)).is_err() {
                break;
            }
        }
        return Ok(ExitCode::SUCCESS);
    }
    for k in ["FV_PROMPTS", "FV_PROMPT", "FV_SEED"] {
        if let Some(v) = env_nonempty(k) {
            eprintln!(
                "[fv-lab] {k}={v} is ignored: a cell's prompts and seeds are its workload (lab/cells)"
            );
        }
    }
    let mut runner = Runner::new(cfg);
    match runner.run(&steps) {
        Ok(()) => Ok(ExitCode::SUCCESS),
        Err(e @ RunError::Fatal(_)) => {
            eprintln!("[fv-lab] {e}");
            Ok(ExitCode::from(2))
        }
        Err(e) => Err(e.to_string()),
    }
}

// ------------------------------------------------------------------ gate

/// `fv-lab gate <run dir>` (docs/adr/0019-fv-lab.md §11): the tier's
/// promotion gates (`fv-gpucheck gate`) and verdicts evaluated again from a
/// finished run's files, with the runner's own code; no arm or compare runs.
/// Exit 0 when everything evaluated passed, 1 when anything failed or nothing
/// could be evaluated.
fn cmd_gate(a: &GateArgs) -> Result<ExitCode, String> {
    let root = find_root(a.root.as_ref())?;
    let lab = Lab::load(&root).map_err(|e| e.to_string())?;
    let run_dir = a
        .run_dir
        .canonicalize()
        .map_err(|e| format!("{}: not a run directory ({e})", a.run_dir.display()))?;
    if !run_dir.is_dir() {
        return Err(format!("{}: not a run directory", a.run_dir.display()));
    }
    let family = match &a.family {
        Some(f) => f.clone(),
        None => run_dir
            .parent()
            .and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy().into_owned())
            .filter(|n| lab.tier(n).is_some())
            .ok_or_else(|| {
                format!(
                    "{}: its parent is no tier of lab/tiers.toml; pass --family",
                    a.run_dir.display()
                )
            })?,
    };
    let tier = lab
        .tier(&family)
        .ok_or_else(|| format!("no tier `{family}` in lab/tiers.toml"))?;
    let mut cfg = RunConfig::new(&tier.name, &root);
    cfg.runs_dir = Some(run_dir.clone());
    if let Some(b) = a
        .gpucheck
        .clone()
        .or_else(|| env_nonempty("FV_GPUCHECK").map(PathBuf::from))
    {
        cfg.bin = b;
    }
    cfg.gate_policy = a
        .policy
        .clone()
        .or_else(|| env_nonempty("FV_GATE_POLICY").map(PathBuf::from));
    // Every arm of the tier, its extra cells' too (ADR-0019 §20.3); the
    // run's selection then picks the cells.
    let arms: Vec<String> = tier
        .all_cells()
        .filter_map(|c| lab.cells.get(c))
        .flat_map(|c| &c.arms)
        .map(|arm| arm.name.clone())
        .collect();
    cfg.only = Some(gate_selection(
        &tier.name,
        &arms,
        &run_dir,
        a.cells.as_deref().map(split_list),
    )?);
    let (_, cells) = lab
        .resolve_selected(&family, None, cfg.only.as_deref())
        .map_err(|e| e.to_string())?;
    // The commands are rendered but never run here: a baseline arm needs
    // some binary path to render.
    let mut paths: Paths = cfg.paths();
    if paths.baseline.is_none() {
        paths.baseline = Some(PathBuf::from("fv-gpucheck.baseline"));
    }
    let steps = Lab::steps(&cells, &cfg.bin, &paths).map_err(|e| e.to_string())?;
    let flat = fastvideo_lab::Step::flatten(&steps);
    let gates = flat
        .iter()
        .filter(|s| matches!(s, fastvideo_lab::Step::Gate { .. }))
        .count();
    if gates > 0 && !fastvideo_deploy::boot::sys::is_executable(&cfg.bin) {
        return Err(format!(
            "{} has {gates} promotion gate(s) and fv-gpucheck is not at {} (--gpucheck, FV_GPUCHECK)",
            tier.name,
            cfg.bin.display()
        ));
    }
    // Never into the run directory: its files are the evidence of what the
    // pod wrote, and a comparison after an overwrite compares fv-lab with
    // itself (Runner::regate refuses it too).
    let out = match &a.out {
        Some(o) => o.clone(),
        None => {
            let mut name = run_dir.file_name().unwrap_or_default().to_owned();
            name.push(".regate");
            run_dir.with_file_name(name)
        }
    };
    let mut runner = Runner::offline(cfg, &out);
    let outcomes = runner.regate(&steps).map_err(|e| e.to_string())?.to_vec();
    let count = |d: Decision| outcomes.iter().filter(|o| o.decision == d).count();
    let failed: Vec<&str> = outcomes
        .iter()
        .filter(|o| o.decision == Decision::Fail)
        .map(|o| o.what.as_str())
        .collect();
    let decided = outcomes.len() - count(Decision::Skipped);
    println!(
        "fv-lab gate {}: {decided} evaluated, {} failed{}, {} skipped (a gate whose arms did not both run); written to {}",
        tier.name,
        failed.len(),
        if failed.is_empty() {
            String::new()
        } else {
            format!(" ({})", failed.join(", "))
        },
        count(Decision::Skipped),
        out.display()
    );
    if decided == 0 {
        println!("nothing to evaluate: no gate whose arms ran and no verdict cell in the run");
        return Ok(ExitCode::from(1));
    }
    if a.check {
        // The judge's question: are the run's own files what fv-lab derives
        // from it? Not whether the verdicts pass.
        let diffs = runner.differences(&steps);
        for d in &diffs {
            println!("DIFF {d}");
        }
        println!(
            "fv-lab gate --check: {} difference(s) between {} and the run",
            diffs.len(),
            out.display()
        );
        return Ok(if diffs.is_empty() {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(1)
        });
    }
    Ok(if failed.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    })
}

// ------------------------------------------------------------------ pod

/// The plan's HTTP: never called.
struct NoHttp;

impl Http for NoHttp {
    fn send(&self, req: &Request) -> Result<Response, SysError> {
        Err(SysError::Http {
            url: req.url.clone(),
            why: "plan makes no request".into(),
        })
    }
    fn download(&self, url: &str, _dest: &Path, _t: Duration) -> Result<u64, SysError> {
        Err(SysError::Http {
            url: url.to_owned(),
            why: "plan makes no request".into(),
        })
    }
}

/// The first SIGINT / SIGTERM sets the flag (the lifecycle deletes what it
/// created); a second one quits at once (the backstop still deletes).
fn interrupt_flag() -> Arc<AtomicBool> {
    let flag = Arc::new(AtomicBool::new(false));
    let f = Arc::clone(&flag);
    std::thread::spawn(move || {
        let Ok(rt) = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
        else {
            return;
        };
        rt.block_on(async move {
            use tokio::signal::unix::{signal, SignalKind};
            let Ok(mut term) = signal(SignalKind::terminate()) else {
                return;
            };
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {}
                _ = term.recv() => {}
            }
            eprintln!("[fv-lab] interrupted: deleting what this run created (again to quit now)");
            f.store(true, Ordering::SeqCst);
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {}
                _ = term.recv() => {}
            }
            eprintln!("[fv-lab] second signal: quitting; the backstop deletes at the cap");
            std::process::exit(130);
        });
    });
    flag
}

fn state_dir(arg: Option<&PathBuf>, root: &Path) -> PathBuf {
    arg.cloned()
        .unwrap_or_else(|| root.join("artifacts/fv-lab"))
}

fn read_record(state: &Path, id: &str) -> Result<PodRecord, String> {
    let p = state.join("pods").join(format!("{id}.json"));
    let t = std::fs::read_to_string(&p).map_err(|e| {
        format!(
            "{}: {e} (pods `fv-lab pod up` created on this machine)",
            p.display()
        )
    })?;
    serde_json::from_str(&t).map_err(|e| format!("{}: {e}", p.display()))
}

fn tier<'a>(lab: &'a Lab, name: &str) -> Result<&'a Tier, String> {
    lab.tier(name)
        .ok_or_else(|| format!("no tier `{name}` in lab/tiers.toml"))
}

fn cmd_up(u: &UpArgs) -> Result<bool, String> {
    let root = find_root(u.root.as_ref())?;
    let lab = Lab::load(&root).map_err(|e| e.to_string())?;
    let t = tier(&lab, &u.family)?;
    let capped;
    let t = match u.wall_cap_s {
        None => t,
        Some(c) if c == 0 || c > t.wall_cap_s => {
            return Err(format!(
                "--wall-cap-s {c}: a tier's cap can only be lowered (1..={} s for `{}`)",
                t.wall_cap_s, t.name
            ));
        }
        Some(c) => {
            capped = Tier {
                wall_cap_s: c,
                ..t.clone()
            };
            &capped
        }
    };
    // A skip pattern fv-lab cannot read fails here, before any pod exists.
    let tree = u.tree.tree()?;
    if tree.is_some() && !u.wait {
        return Err(
            "--fetch-tree: the fetch of `pod up --wait` (or `pod fetch --fetch-tree`)".into(),
        );
    }
    let clock = RealClock;
    let tag = match &u.tag {
        Some(t) => t.clone(),
        None => run_tag(
            &u.sha,
            clock.now(),
            random_suffix().map_err(|e| e.to_string())?,
        ),
    };
    let mut so = StartOptions::for_tier(t, &tag);
    // The runner ends before the driver stops waiting (pod::wait_limit_s).
    so.run_deadline =
        Some((clock.now() as u64 + t.wall_cap_s).saturating_sub(RUN_DEADLINE_RESERVE_S));
    so.cells = u.cells.iter().flat_map(|c| split_list(c)).collect();
    so.extra_env = u.extra_env.clone();
    // What no tier reads would be ignored on the pod: refused (`knobs`).
    fastvideo_lab::knobs::check_extra_env(&t.name, &so.extra_env)?;
    check_cells(
        &t.name,
        t.all_cells()
            .filter_map(|c| lab.cells.get(c))
            .flat_map(|c| c.arms.iter().map(|a| a.name.as_str())),
        &so.cells,
    )
    .map_err(|e| e.to_string())?;
    // The cells the pod runs: the tier's, and its extra cells the selection
    // names an arm of (ADR-0019 §20.3).
    let only = (!so.cells.is_empty()).then_some(so.cells.as_slice());
    let (_, cells) = lab
        .resolve_selected(&t.name, None, only)
        .map_err(|e| e.to_string())?;
    baseline_for_pod(
        &u.sha,
        u.baseline_sha.as_deref(),
        &mut so.extra_env,
        Lab::needs_baseline(&cells),
    )
    .map_err(|e| format!("tier `{}`: {e}", t.name))?;
    // A tier of oracle cells reads upstream references (ADR-0019 §15):
    // without their URL every cell is skipped, and a reference the upstream
    // pods never make is waited for (FV_ORACLE_WAIT_S, 3 h) on a GPU pod.
    // With --cells, only the oracle cells holding a selected arm: the run
    // skips the others without fetching or waiting (`Runner::reference_cell`,
    // `start_prefetch`), so `wan`'s non-oracle arms need no URL (§22.18).
    if cells.iter().any(|c| {
        c.reference.is_some() && only.is_none_or(|o| c.arms.iter().any(|a| o.contains(&a.name)))
    }) {
        let urls: Vec<String> = so
            .extra_env
            .iter()
            .flat_map(|e| e.split_whitespace())
            .filter_map(|e| e.strip_prefix("FV_ORACLE_URL="))
            .flat_map(oracle_urls)
            .collect();
        // FV_ORACLE_R2=<up7> (fv-lab oracle --via r2): the references come
        // from the oracle references' R2 bucket, which needs the pod's
        // oracle key (its own Runpod secrets) and the R2 tools (a tier whose
        // weights are r2 or volume+r2).
        let r2 = so
            .extra_env
            .iter()
            .flat_map(|e| e.split_whitespace())
            .find_map(|e| e.strip_prefix("FV_ORACLE_R2="))
            .map(str::to_owned);
        if let Some(b) = so
            .extra_env
            .iter()
            .flat_map(|e| e.split_whitespace())
            .find_map(|e| e.strip_prefix("FV_ORACLE_R2_BUCKET="))
        {
            fastvideo_lab::weights::check_oracle_bucket(b)?;
        }
        if let Some(u) = &r2 {
            check_sha7_named("FV_ORACLE_R2", u).map_err(|e| e.to_string())?;
            if t.weights == fastvideo_lab::plan::TierWeights::Volume {
                return Err(format!(
                    "--extra-env FV_ORACLE_R2={u}: tier `{}` has no R2 setup on its pod (weights = \"volume\"); references from the oracle references' R2 bucket need an r2 or volume+r2 tier",
                    t.name
                ));
            }
        }
        if let Some(u) = urls
            .iter()
            .find(|u| !fastvideo_lab::run::oracle_url_ok(u, false))
        {
            return Err(format!(
                "--extra-env FV_ORACLE_URL entry `{u}` is not an http(s):// URL (the upstream pods' base URL)"
            ));
        }
        let url = !urls.is_empty() || r2.is_some();
        if !url || so.cells.is_empty() {
            return Err(format!(
                "tier `{}` reads upstream references: pass --extra-env FV_ORACLE_URL=<base URL>[,<base URL>] (the upstream pods, fv-lab oracle) or FV_ORACLE_R2=<up7> (the references published in R2, fv-lab oracle --via r2) and --cells with the arms of the targets they make (each missing reference is waited for up to FV_ORACLE_WAIT_S)",
                t.name
            ));
        }
    }
    so.lpips = u.lpips;
    let mut l = launch(t, &u.sha, &so).map_err(|e| e.to_string())?;
    guard::check_guards(&l.guards).map_err(|e| e.to_string())?;
    guard::check_region(&l).map_err(|e| e.to_string())?;
    if !u.yes {
        eprintln!("[fv-lab] dry run (add --yes to create): the plan follows");
        let api = RunpodApi::new(
            &NoHttp,
            &clock,
            "",
            RunpodUrls::from_env(&BootEnv::from_process()),
        );
        let p = LabPod {
            inner: Pod::new(api),
            family: t.name.clone(),
        };
        let calls = p.payload(&l).map_err(|e| e.to_string())?;
        print_json(&json!({
            "launch": l,
            "requests": calls,
            "note": "`--yes` pins the image to its digest; the pod runs `fv-lab run` and serves its run directory on 8000",
        }));
        return Ok(true);
    }
    let env = BootEnv::from_process();
    let http = ReqwestHttp::new().map_err(|e| e.to_string())?;
    let log = StderrLog;
    let api = RunpodApi::from_env(&http, &clock, &env).map_err(|e| e.to_string())?;
    // Never two live pods with one name: fv-deploy's exit sweep deletes by
    // exact name, so a second run would delete the first run's pod.
    let live = Pod::new(RunpodApi::from_env(&http, &clock, &env).map_err(|e| e.to_string())?)
        .list()
        .map_err(|e| e.to_string())?;
    if name_taken(&live, &l.name) {
        return Err(format!(
            "a live pod is already named {}: not creating another (pick another --tag)",
            l.name
        ));
    }
    let state = state_dir(u.state_dir.as_ref(), &root);
    std::fs::create_dir_all(&state).map_err(|e| format!("{}: {e}", state.display()))?;
    let tag_image = l.image.clone();
    l.image = ghcr_resolve(&http, &tag_image).map_err(|e| e.to_string())?;
    log.line(&format!(
        "[fv-lab] {} on {}: image {} ({tag_image}){}",
        l.name,
        t.gpu,
        l.image,
        t.min_ram_gb
            .map(|g| format!(", host RAM floor {g} GB per GPU (gpu.minRamPerGpu)"))
            .unwrap_or_default()
    ));
    let api_key = env.get(API_KEY_VAR).unwrap_or("").to_owned();
    let leaks = |s: &str| !api_key.is_empty() && s.contains(api_key.as_str());
    let provider = LabPod {
        inner: Pod::new(api),
        family: t.name.clone(),
    };
    let stamp = utc_stamp(clock.now());
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let backstop = DetachedBackstop::new(
        exe,
        Some(state.join(format!("backstop-{stamp}.log"))),
        state.join("armed"),
    );
    let ledger = Ledger {
        path: state.join("ledger.tsv"),
    };
    let flag = interrupt_flag();
    let interrupted = || flag.load(Ordering::SeqCst);
    let d = Deployer {
        provider: &provider,
        clock: &clock,
        log: &log,
        backstop: &backstop,
        ledger: Some(&ledger),
        recorder: None,
        interrupted: &interrupted,
        leaks: &leaks,
        poll: Duration::from_secs(5),
    };
    let report = d
        .up(
            &l,
            &UpOptions {
                run_key: None,
                smoke: None,
                keep: true,
                capacity_wait_s: u.capacity_wait_s,
            },
        )
        .map_err(|e| e.to_string())?;
    print_json(&report);
    let Some(inst) = report.instance else {
        return Err("up returned no pod".into());
    };
    let rec = PodRecord {
        id: inst.id.to_string(),
        name: l.name.clone(),
        family: t.name.clone(),
        tag: tag.clone(),
        sha: u.sha.clone(),
        image: l.image.clone(),
        url: inst
            .url
            .clone()
            .unwrap_or_else(|| provider.inner.api.urls.pod_url(inst.id.as_str())),
        gpu: inst.gpu.clone(),
        usd_per_hr: inst.usd_per_hr,
        created_at: inst.created_at,
        cap_s: t.wall_cap_s,
        min_ram_gb: t.min_ram_gb,
        memory_gb: inst.memory_gb,
        vcpus: inst.vcpus,
    };
    // The pod exists: a record that cannot be written deletes it (or_delete).
    let out = run_dir(&root, &t.name, &tag);
    or_delete(
        write_record(&state.join("pods").join(format!("{}.json", rec.id)), &rec)
            .and_then(|()| write_record(&out.join("pod.json"), &rec)),
        &rec.id,
        || {
            d.destroy_retry(&inst.id, "record-failed")
                .map_err(|e| e.to_string())
        },
    )?;
    log.line(&format!(
        "[fv-lab] pod {} runs `fv-lab run {}` (tag {tag}); results: fv-lab pod fetch {} --wait --down",
        rec.id, t.name, rec.id
    ));
    if !u.wait {
        return Ok(true);
    }
    let result = finish(
        &provider,
        &http,
        &rec,
        &root,
        true,
        tree.as_ref(),
        &clock,
        &log,
        &interrupted,
    );
    // The pod goes whatever the wait or the fetch did.
    let deleted = d.destroy_retry(&inst.id, "done").map_err(|e| {
        format!(
            "could not delete {}: {e} (the backstop deletes it at the cap)",
            inst.id
        )
    });
    after_delete(result, deleted)
}

/// A run's result once its pod's delete was attempted: the delete's error
/// wins only when the run itself had none (both are reported).
fn after_delete(result: Result<bool, String>, deleted: Result<(), String>) -> Result<bool, String> {
    match (result, deleted) {
        (r, Ok(())) => r,
        (Ok(_), Err(d)) => Err(d),
        (Err(r), Err(d)) => Err(format!("{r}; and {d}")),
    }
}

/// Wait (optionally), fetch, and judge the run as `runpod-http.sh run` does.
#[allow(clippy::too_many_arguments)]
fn finish(
    provider: &dyn Provider,
    http: &dyn Http,
    rec: &PodRecord,
    root: &Path,
    wait: bool,
    tree: Option<&TreeFetch>,
    clock: &dyn Clock,
    log: &dyn LogSink,
    interrupted: &dyn Fn() -> bool,
) -> Result<bool, String> {
    let mut ok = true;
    let id = InstanceId::new(rec.id.clone());
    if wait {
        // Until the cap less the fetch's reserve: a run cut short is still
        // fetched (and judged failed) before the pod deletes itself.
        let elapsed = rec.created_at.map_or(0.0, |c| (clock.now() - c).max(0.0));
        let limit = wait_limit_s(rec.cap_s, elapsed);
        match wait_done(
            http,
            provider,
            &id,
            &rec.url,
            &rec.family,
            &rec.tag,
            limit,
            clock,
            log,
            interrupted,
        ) {
            Done::Finished => {}
            other => {
                log.line(&format!("[fv-lab] the run did not finish: {other:?}"));
                ok = false;
            }
        }
    }
    let dest = run_dir(root, &rec.family, &rec.tag);
    match tree {
        // FV_FETCH_TREE=1: the whole run directory, as runpod-http.sh mirrors it.
        Some(t) => {
            fetch_tree(http, &rec.url, &rec.family, &rec.tag, &dest, t, clock, log)
                .map_err(|e| e.to_string())?;
        }
        None => {
            fetch_run(http, &rec.url, &rec.family, &rec.tag, &dest, clock, log)
                .map_err(|e| e.to_string())?;
        }
    }
    // A success needs the fetched DONE and `matrix_exit=0` (pod::judge_run).
    for problem in judge_run(&dest, &rec.tag) {
        log.line(&format!("[fv-lab] {problem}"));
        ok = false;
    }
    Ok(ok)
}

fn with_pod<T>(
    id: &IdArgs,
    f: impl FnOnce(&LabPod<'_>, &ReqwestHttp, PodRecord, &Path, &Path) -> Result<T, String>,
) -> Result<T, String> {
    let root = find_root(id.root.as_ref())?;
    let state = state_dir(id.state_dir.as_ref(), &root);
    let rec = read_record(&state, &id.id)?;
    let env = BootEnv::from_process();
    let http = ReqwestHttp::new().map_err(|e| e.to_string())?;
    let http2 = ReqwestHttp::new().map_err(|e| e.to_string())?;
    let api = RunpodApi::from_env(&http, &RealClock, &env).map_err(|e| e.to_string())?;
    let p = LabPod {
        inner: Pod::new(api),
        family: rec.family.clone(),
    };
    f(&p, &http2, rec, &root, &state)
}

fn deployer_down(p: &dyn Provider, state: &Path, id: &InstanceId) -> Result<(), String> {
    let ledger = Ledger {
        path: state.join("ledger.tsv"),
    };
    let never = || false;
    let leaks = |_: &str| false;
    let none = DetachedBackstop::new(PathBuf::new(), None, state.join("armed"));
    let d = Deployer {
        provider: p,
        clock: &RealClock,
        log: &StderrLog,
        backstop: &none,
        ledger: Some(&ledger),
        recorder: None,
        interrupted: &never,
        leaks: &leaks,
        poll: Duration::from_secs(5),
    };
    d.destroy_retry(id, "down").map_err(|e| e.to_string())
}

/// `pod down <id>` or `pod down --from-ledger`: deletes by id through
/// fv-deploy's retries and ledger; no pod record is needed (a pod is deleted
/// by id, and a 404 counts as deleted).
fn cmd_down(a: &DownArgs) -> Result<bool, String> {
    let root = find_root(a.root.as_ref())?;
    let state = state_dir(a.state_dir.as_ref(), &root);
    let ids = match (&a.id, a.from_ledger) {
        (Some(id), false) => vec![id.clone()],
        (None, true) => {
            let p = state.join("ledger.tsv");
            let text = match std::fs::read_to_string(&p) {
                Ok(t) => t,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
                Err(e) => return Err(format!("{}: {e}", p.display())),
            };
            undeleted_in_ledger(&text)
        }
        _ => return Err("give a pod id or --from-ledger".into()),
    };
    if ids.is_empty() {
        println!("no pod to delete (the ledger shows none created and not deleted)");
        return Ok(true);
    }
    let env = BootEnv::from_process();
    let http = ReqwestHttp::new().map_err(|e| e.to_string())?;
    let api = RunpodApi::from_env(&http, &RealClock, &env).map_err(|e| e.to_string())?;
    // The family only matters to readiness (`reach`), which a delete never asks.
    let p = LabPod {
        inner: Pod::new(api),
        family: String::new(),
    };
    let mut ok = true;
    for id in ids {
        match deployer_down(&p, &state, &InstanceId::new(id.clone())) {
            Ok(()) => println!("deleted {id}"),
            Err(e) => {
                eprintln!("[fv-lab] pod {id}: {e}");
                ok = false;
            }
        }
    }
    Ok(ok)
}

fn cmd_pod(c: &PodCmd) -> Result<bool, String> {
    match c {
        PodCmd::Up(u) => cmd_up(u),
        PodCmd::Status(id) => with_pod(id, |p, http, rec, _, _| {
            let iid = InstanceId::new(rec.id.clone());
            let st = p.status(&iid).map_err(|e| e.to_string())?;
            let inst = Instance {
                id: iid,
                provider: ProviderKind::RunpodPod,
                name: rec.name.clone(),
                state: InstanceState::Unknown,
                url: Some(rec.url.clone()),
                gpu: rec.gpu.clone(),
                data_center: None,
                usd_per_hr: rec.usd_per_hr,
                created_at: rec.created_at,
                memory_gb: rec.memory_gb,
                vcpus: rec.vcpus,
            };
            let ping = p
                .reach(&inst, &ReachOptions::default())
                .map(|mut r| format!("{:?}", r.ping()))
                .unwrap_or_else(|e| e.to_string());
            let tail: Vec<String> = http
                .send(&Request::new(
                    fastvideo_deploy::boot::sys::Method::Get,
                    format!("{}/{}/{}/live.log", rec.url, rec.family, rec.tag),
                    Duration::from_secs(30),
                ))
                .ok()
                .filter(|r| r.ok())
                .map(|r| {
                    let t = String::from_utf8_lossy(&r.body).into_owned();
                    let v: Vec<&str> = t.lines().collect();
                    v[v.len().saturating_sub(5)..]
                        .iter()
                        .map(|s| (*s).to_owned())
                        .collect()
                })
                .unwrap_or_default();
            print_json(
                &json!({"id": rec.id, "family": rec.family, "tag": rec.tag, "state": st, "server": ping, "live_log": tail}),
            );
            Ok(true)
        }),
        PodCmd::Fetch {
            id,
            wait,
            down,
            tree,
        } => with_pod(id, |p, http, rec, root, state| {
            let tree = tree.tree()?;
            let flag = interrupt_flag();
            let interrupted = || flag.load(Ordering::SeqCst);
            let result = finish(
                p,
                http,
                &rec,
                root,
                *wait,
                tree.as_ref(),
                &RealClock,
                &StderrLog,
                &interrupted,
            );
            if !*down {
                return result;
            }
            // --down deletes whatever the wait or the fetch did.
            after_delete(
                result,
                deployer_down(p, state, &InstanceId::new(rec.id.clone())),
            )
        }),
        PodCmd::Down(a) => cmd_down(a),
        PodCmd::Reap {
            yes,
            account,
            root,
            state_dir: sd,
        } => {
            let root = find_root(root.as_ref())?;
            let lab = Lab::load(&root).map_err(|e| e.to_string())?;
            let state = state_dir(sd.as_ref(), &root);
            let env = BootEnv::from_process();
            let http = ReqwestHttp::new().map_err(|e| e.to_string())?;
            let api = RunpodApi::from_env(&http, &RealClock, &env).map_err(|e| e.to_string())?;
            let pod = Pod::new(api);
            let pods = pod.list().map_err(|e| e.to_string())?;
            let now = RealClock.now();
            let old = if *account {
                let mut caps: Vec<(&str, u64)> = lab
                    .tiers
                    .tiers
                    .iter()
                    .map(|t| (t.name.as_str(), t.wall_cap_s))
                    .collect();
                // The upstream pods of `fv-lab oracle` (fv-lab-upstream-<tag>),
                // past the longest stack cap.
                let stacks = Stacks::load(&root).map_err(|e| e.to_string())?;
                if let Some(cap) = stacks.stacks.iter().map(|s| s.wall_cap_s).max() {
                    caps.push((UPSTREAM_FAMILY, cap));
                }
                reap_account(&pods, now, &caps)
            } else {
                let records = read_records(&state);
                reap_recorded(&pods, now, &records)
            };
            let mut ok = true;
            for p in &old {
                let age = p.created_at.map_or(0.0, |t| now - t);
                if *yes {
                    match deployer_down(&pod, &state, &p.id) {
                        Ok(()) => println!("reaped {} ({}, {age:.0} s old)", p.id, p.name),
                        Err(e) => {
                            eprintln!("[fv-lab] reap of {} failed: {e}", p.id);
                            ok = false;
                        }
                    }
                } else {
                    println!(
                        "would reap {} ({}, {age:.0} s old; --yes deletes)",
                        p.id, p.name
                    );
                }
            }
            if old.is_empty() {
                println!(
                    "nothing to reap ({})",
                    if *account {
                        "no fv-lab-<tier>-<sha7>-<stamp>-<suffix> pod past its tier's cap"
                    } else {
                        "no pod recorded here is past its cap; --account for the account-wide sweep"
                    }
                );
            }
            Ok(ok)
        }
    }
}

/// Every pod record of this machine (`<state>/pods/*.json`).
/// This machine's pod records (`<state>/pods/*.json`); one it cannot read
/// (another version's, a torn write) is skipped with a warning naming it, so
/// the others are still reaped.
fn read_records(state: &Path) -> Vec<PodRecord> {
    let (records, skipped) = fastvideo_lab::pod::read_records(&state.join("pods"));
    for w in skipped {
        eprintln!("[fv-lab] WARN: skipping pod record {w}");
    }
    records
}

// ------------------------------------------------------------------ oracle

/// `--up-sha` (or `--sha`) as the full commit the upstream pods clone: a
/// 40-hex value as it is, anything else through `git rev-parse` in `root`.
fn full_commit(root: &Path, rev: &str) -> Result<String, String> {
    if check_full_sha(rev).is_ok() {
        return Ok(rev.to_owned());
    }
    let out = std::process::Command::new("git")
        .arg("-C")
        .arg(root)
        .args(["rev-parse", "--verify", "--quiet"])
        .arg(format!("{rev}^{{commit}}"))
        .output()
        .map_err(|e| format!("git rev-parse {rev}: {e}"))?;
    let sha = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    if !out.status.success() || check_full_sha(&sha).is_err() {
        return Err(format!(
            "the upstream commit `{rev}` is not a commit of {} (git rev-parse); pass --up-sha <40 hex>",
            root.display()
        ));
    }
    Ok(sha)
}

/// `fv-lab oracle`: the plan, or (`--yes`) the run.
fn cmd_oracle(a: &OracleArgs) -> Result<ExitCode, String> {
    let root = find_root(a.root.as_ref())?;
    let lab = Lab::load(&root).map_err(|e| e.to_string())?;
    let stacks = Stacks::load(&root).map_err(|e| e.to_string())?;
    check_sha7_named("--sha", &a.sha).map_err(|e| e.to_string())?;
    let up_sha = full_commit(&root, a.up_sha.as_deref().unwrap_or(&a.sha))?;
    let clock = RealClock;
    let tag = || -> Result<String, String> {
        Ok(run_tag(
            &a.sha,
            clock.now(),
            random_suffix().map_err(|e| e.to_string())?,
        ))
    };
    let runtime_tag = match &a.tag {
        Some(t) => t.clone(),
        None => tag()?,
    };
    let mut upstream_tags = Vec::new();
    for _ in &stacks.stacks {
        upstream_tags.push(tag()?);
    }
    let req = OracleRequest {
        tier: a.family.clone(),
        sha: a.sha.clone(),
        up_sha,
        image_tag: a.upstream_image_tag.clone(),
        cells: a.cells.iter().flat_map(|c| split_list(c)).collect(),
        extra_env: a.extra_env.clone(),
        runtime_tag,
        upstream_tags,
        runtime_cap_s: a.wall_cap_s,
        upstream_cap_s: a.upstream_wall_cap_s,
        stock_wait_s: a.stock_wait_s,
        capacity_wait_s: a.capacity_wait_s,
        via: fastvideo_lab::oracle::Via::parse(&a.via)?,
        refresh_reference: a.refresh_reference,
        refs_wait_s: a.refs_wait_s,
        hold: a.hold_upstream.is_some(),
        oracle_bucket: env_nonempty(fastvideo_lab::weights::ORACLE_R2_BUCKET_ENV),
    };
    if req.via == fastvideo_lab::oracle::Via::R2 && a.url_file.is_some() {
        return Err(
            "--url-file: with --via r2 no upstream pod serves a URL (the references are R2 trees)"
                .into(),
        );
    }
    let mut plan = plan_oracle(&lab, &stacks, &req)?;
    // The runtime side's tree fetch, checked here (its skip pattern parses)
    // and passed to `pod up` as given.
    a.tree.tree()?;
    if a.tree.fetch_tree {
        plan.runtime_fetch.push("--fetch-tree".into());
        if let Some(s) = &a.tree.fetch_skip {
            plan.runtime_fetch
                .extend(["--fetch-skip".into(), s.clone()]);
        }
        if let Some(m) = a.tree.fetch_max_mb {
            plan.runtime_fetch
                .extend(["--fetch-max-mb".into(), m.to_string()]);
        }
    }
    // A reused tag would read another run's pod.json as this run's pod.
    let rdir = run_dir(&root, &plan.tier, &plan.runtime_tag);
    if a.yes && rdir.exists() {
        return Err(format!(
            "{} exists: the tag {} was used before (pick another --tag)",
            rdir.display(),
            plan.runtime_tag
        ));
    }
    // The runtime side's own refusals (`pod up`'s), before anything exists.
    let t = tier(&lab, &plan.tier)?;
    let mut so = StartOptions::for_tier(t, &plan.runtime_tag);
    so.cells = plan.cells.clone();
    so.cap_s = plan.runtime_cap_s;
    let placeholders: Vec<String> = plan
        .upstream
        .iter()
        .map(|u| reference_base("https://upstream-pod-8000.proxy.runpod.net", &u.start.tag))
        .collect();
    so.extra_env = vec![match plan.via {
        fastvideo_lab::oracle::Via::Live => {
            format!("FV_ORACLE_URL={}", placeholders.join(","))
        }
        fastvideo_lab::oracle::Via::R2 => format!("FV_ORACLE_R2={}", plan.up7),
    }];
    so.extra_env.extend(plan.extra_env.iter().cloned());
    let runtime_launch = launch(t, &plan.sha, &so).map_err(|e| e.to_string())?;
    guard::check_guards(&runtime_launch.guards).map_err(|e| e.to_string())?;
    guard::check_region(&runtime_launch).map_err(|e| e.to_string())?;
    if !a.yes {
        eprintln!("[fv-lab] dry run (add --yes to create): the plan follows");
        let api = RunpodApi::new(
            &NoHttp,
            &clock,
            "",
            RunpodUrls::from_env(&BootEnv::from_process()),
        );
        let p = LabPod {
            inner: Pod::new(api),
            family: UPSTREAM_FAMILY.into(),
        };
        let mut ups = Vec::new();
        for u in &plan.upstream {
            ups.push(json!({
                "stack": u.stack,
                "targets": u.targets,
                "launch": u.launch,
                "requests": p.payload(&u.launch).map_err(|e| e.to_string())?,
            }));
        }
        let rt_requests = p.payload(&runtime_launch).map_err(|e| e.to_string())?;
        print_json(&json!({
            "upstream": ups,
            "runtime": {
                "tier": plan.tier,
                "tag": plan.runtime_tag,
                "cells": plan.cells,
                "command": std::iter::once("fv-lab".to_owned())
                    .chain(runtime_args(&plan, &placeholders, &plan.cells))
                    .collect::<Vec<_>>(),
                "launch": runtime_launch,
                "requests": rt_requests,
            },
            "via": plan.via.as_str(),
            "stock_wait_s": plan.stock_wait_s,
            "refs_wait_s": plan.refs_wait_s,
            "hold_upstream": a.hold_upstream,
            "url_file": a.url_file,
            "projection_usd": plan.projection_usd,
            "note": "`--yes` pins every image to its digest; FV_ORACLE_URL's `upstream-pod` is each upstream pod's id once it is up; the upstream pods are fetched and deleted on the runtime pod's ORACLE_REFS_DONE, after --stock-wait-s without a runtime pod, or on any failure",
        }));
        return Ok(ExitCode::SUCCESS);
    }
    let env = BootEnv::from_process();
    let http = ReqwestHttp::new().map_err(|e| e.to_string())?;
    let api = RunpodApi::from_env(&http, &clock, &env).map_err(|e| e.to_string())?;
    let provider = LabPod {
        inner: Pod::new(api),
        family: UPSTREAM_FAMILY.into(),
    };
    // Every pod of the run at its caps, against the balance, before the first create.
    let account = provider.account().map_err(|e| e.to_string())?;
    check_balance(&account, &plan)?;
    let state = state_dir(a.state_dir.as_ref(), &root);
    std::fs::create_dir_all(&state).map_err(|e| format!("{}: {e}", state.display()))?;
    let api_key = env.get(API_KEY_VAR).unwrap_or("").to_owned();
    let leaks = |s: &str| !api_key.is_empty() && s.contains(api_key.as_str());
    let flag = interrupt_flag();
    let interrupted = || flag.load(Ordering::SeqCst);
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let backstop = DetachedBackstop::new(
        exe.clone(),
        Some(state.join(format!("backstop-{}-oracle.log", utc_stamp(clock.now())))),
        state.join("armed"),
    );
    let pod_url = |id: &str| provider.inner.api.urls.pod_url(id);
    let list = || provider.inner.list().map_err(|e| e.to_string());
    let resolve = |image: &str| ghcr_resolve(&http, image).map_err(|e| e.to_string());
    let log = StderrLog;
    let mut ops = LiveOps {
        root: root.clone(),
        state,
        plan: &plan,
        http: &http,
        provider: &provider,
        pod_url: &pod_url,
        list: &list,
        resolve: &resolve,
        backstop: &backstop,
        clock: &clock,
        log: &log,
        interrupted: &interrupted,
        leaks: &leaks,
        exe,
        url_file: a.url_file.clone(),
        hold: a.hold_upstream.clone(),
        poll: Duration::from_secs(5),
        child: None,
        exit: None,
        code: None,
    };
    let report = drive(&mut ops, &plan);
    print_json(&report);
    for p in &report.problems {
        eprintln!("[fv-lab oracle] {p}");
    }
    eprintln!(
        "[fv-lab oracle] results: {} and artifacts/runpod/{UPSTREAM_FAMILY}/<tag> ({})",
        run_dir(&root, &plan.tier, &plan.runtime_tag).display(),
        report
            .upstream
            .iter()
            .map(|u| u.tag.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    );
    // The runtime side's own exit code when it failed with one, else 1.
    Ok(match (report.ok(), report.runtime_exit_code) {
        (true, _) => ExitCode::SUCCESS,
        (false, Some(c)) if c > 0 && c < 256 => ExitCode::from(c as u8),
        _ => ExitCode::FAILURE,
    })
}

fn cmd_backstop(
    kind: &str,
    id: &str,
    deadline: f64,
    armed: Option<&PathBuf>,
) -> Result<bool, String> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| e.to_string())?;
    let (hup, int) = rt.block_on(async {
        use tokio::signal::unix::{signal, SignalKind};
        (
            signal(SignalKind::hangup()),
            signal(SignalKind::interrupt()),
        )
    });
    let _guards = (
        hup.map_err(|e| format!("SIGHUP handler: {e}"))?,
        int.map_err(|e| format!("SIGINT handler: {e}"))?,
    );
    if ProviderKind::parse(kind) != Some(ProviderKind::RunpodPod) {
        return Err(format!("fv-lab backstops Runpod pods only, not {kind}"));
    }
    let env = BootEnv::from_process();
    let http = ReqwestHttp::new().map_err(|e| e.to_string())?;
    let clock = RealClock;
    let api = RunpodApi::from_env(&http, &clock, &env).map_err(|e| e.to_string())?;
    let p = Pod::new(api);
    if let Some(f) = armed {
        guard::report_armed(f).map_err(|e| format!("{}: {e}", f.display()))?;
    }
    eprintln!("[backstop] armed (pid {})", std::process::id());
    run_backstop(&p, &InstanceId::new(id), deadline, &clock, &StderrLog)
        .map(|_| true)
        .map_err(|e| e.to_string())
}

fn run() -> Result<ExitCode, String> {
    let cli = Cli::parse();
    let b = |ok: bool| {
        if ok {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        }
    };
    match cli.cmd {
        Cmd::Run(a) => cmd_run(&a),
        Cmd::Gate(a) => cmd_gate(&a),
        Cmd::Check { root } => {
            let root = find_root(root.as_ref())?;
            let lab = Lab::load(&root).map_err(|e| e.to_string())?;
            let stacks = Stacks::load(&root).map_err(|e| e.to_string())?;
            stacks.check_against(&lab).map_err(|e| e.to_string())?;
            for t in &lab.tiers.tiers {
                let arms: usize = t
                    .cells
                    .iter()
                    .filter_map(|c| lab.cells.get(c))
                    .map(|c| c.arms.len())
                    .sum();
                // A tier's extra cells (ADR-0019 §20.3), run on request only.
                let extra = if t.extra_cells.is_empty() {
                    String::new()
                } else {
                    let n: usize = t
                        .extra_cells
                        .iter()
                        .filter_map(|c| lab.cells.get(c))
                        .map(|c| c.arms.len())
                        .sum();
                    format!(
                        " (+{} extra cell(s), {n} arm(s), on request)",
                        t.extra_cells.len()
                    )
                };
                println!(
                    "{}: {} cell(s), {arms} arm(s){extra}, {} at <= ${}/hr, cap {} s",
                    t.name,
                    t.cells.len(),
                    t.gpu,
                    t.max_usd_per_hr,
                    t.wall_cap_s
                );
            }
            for s in &stacks.stacks {
                println!(
                    "upstream {}: {} target(s), {} at <= ${}/hr, cap {} s",
                    s.name,
                    s.targets.len(),
                    s.gpu,
                    s.max_usd_per_hr,
                    s.wall_cap_s
                );
            }
            Ok(ExitCode::SUCCESS)
        }
        Cmd::Schema { name } => {
            let s = schema::by_name(&name)
                .ok_or_else(|| format!("no schema {name} (tiers, cell, upstream)"))?;
            print!("{}", schema::schema_text(&s));
            Ok(ExitCode::SUCCESS)
        }
        Cmd::Pod(c) => cmd_pod(&c).map(b),
        Cmd::Oracle(a) => cmd_oracle(&a),
        Cmd::Gold(c) => cmd_gold(&c),
        Cmd::Report(c) => cmd_report(&c),
        Cmd::Backstop {
            kind,
            id,
            deadline,
            armed_file,
        } => cmd_backstop(&kind, &id, deadline, armed_file.as_ref()).map(b),
    }
}

// ------------------------------------------------------------------ gold, report

fn load_golds(root: &Path) -> Result<Vec<fastvideo_lab::Gold>, String> {
    fastvideo_lab::load_dir(&root.join("lab/gold")).map_err(|e| e.to_string())
}

fn load_families(root: &Path) -> Result<fastvideo_manifest::FamilySet, String> {
    fastvideo_manifest::family::load_dir(&root.join("families")).map_err(|e| e.to_string())
}

fn cmd_gold(c: &GoldCmd) -> Result<ExitCode, String> {
    match c {
        GoldCmd::Check {
            max_age_days,
            today,
            root,
        } => {
            let root = find_root(root.as_ref())?;
            let golds = load_golds(&root)?;
            let families = load_families(&root)?;
            let today = match today {
                Some(t) => t.clone(),
                None => fastvideo_deploy::launch::utc_iso(RealClock.now())
                    .get(..10)
                    .unwrap_or_default()
                    .to_owned(),
            };
            let git = goldcheck::GitCli::detect(&root);
            let git_ref: Result<&dyn goldcheck::Git, String> = match &git {
                Ok(g) => Ok(g),
                Err(e) => Err(e.clone()),
            };
            let rep = goldcheck::check(&golds, &families, git_ref, &today, *max_age_days)?;
            print!("{}", rep.markdown());
            for w in &rep.warnings {
                eprintln!("[fv-lab] warning: {w}");
            }
            for e in &rep.errors {
                eprintln!("[fv-lab] error: {e}");
            }
            Ok(if rep.ok() {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            })
        }
        GoldCmd::Cells { write, check, root } => {
            let root = find_root(root.as_ref())?;
            let cells = goldcell::gold_cells(&load_golds(&root)?, &load_families(&root)?)?;
            let dir = root.join("lab/cells");
            let committed = committed_gold_cells(&dir)?;
            let tiers_path = root.join(fastvideo_lab::plan::TIERS_PATH);
            let tiers_text = std::fs::read_to_string(&tiers_path)
                .map_err(|e| format!("{}: {e}", tiers_path.display()))?;
            let tiers = fastvideo_lab::Tiers::parse(&tiers_text, fastvideo_lab::plan::TIERS_PATH)
                .map_err(|e| e.to_string())?;
            let tier_cells = tiers
                .tiers
                .iter()
                .find(|t| t.name == goldcell::GOLD_TIER)
                .map(|t| t.cells.as_slice());
            if *write {
                for (name, text) in &cells {
                    let p = dir.join(format!("{name}.toml"));
                    std::fs::write(&p, text).map_err(|e| format!("{}: {e}", p.display()))?;
                    println!("wrote lab/cells/{name}.toml");
                }
                for name in committed.keys() {
                    if !cells.iter().any(|(n, _)| n == name) {
                        let p = dir.join(format!("{name}.toml"));
                        std::fs::remove_file(&p).map_err(|e| format!("{}: {e}", p.display()))?;
                        println!("removed lab/cells/{name}.toml (no gold file generates it)");
                    }
                }
                let now = committed_gold_cells(&dir)?;
                let rest = goldcell::drift(&now, tier_cells, &cells);
                for d in &rest {
                    eprintln!("[fv-lab] {d}");
                }
                return Ok(if rest.is_empty() {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::FAILURE
                });
            }
            if *check {
                let d = goldcell::drift(&committed, tier_cells, &cells);
                for x in &d {
                    eprintln!("[fv-lab] {x} (fv-lab gold cells --write)");
                }
                if d.is_empty() {
                    println!("{} gold cells current", cells.len());
                }
                return Ok(if d.is_empty() {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::FAILURE
                });
            }
            for (name, text) in &cells {
                println!("# ---- lab/cells/{name}.toml\n{text}");
            }
            Ok(ExitCode::SUCCESS)
        }
    }
}

/// Every committed `lab/cells/gold-*.toml`, by stem.
fn committed_gold_cells(dir: &Path) -> Result<std::collections::BTreeMap<String, String>, String> {
    let mut out = std::collections::BTreeMap::new();
    let rd = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for e in rd {
        let p = e.map_err(|e| format!("{}: {e}", dir.display()))?.path();
        let Some(stem) = p.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        if stem.starts_with("gold-") && p.extension().is_some_and(|x| x == "toml") {
            let text = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
            out.insert(stem.to_owned(), text);
        }
    }
    Ok(out)
}

fn cmd_report(c: &ReportCmd) -> Result<ExitCode, String> {
    match c {
        ReportCmd::Tiers {
            runs,
            check,
            out,
            stdout,
            gold,
            root,
        } => {
            let root = find_root(root.as_ref())?;
            let golds = match gold {
                Some(d) => fastvideo_lab::load_dir(d).map_err(|e| e.to_string())?,
                None => load_golds(&root)?,
            };
            let out = out.clone().unwrap_or_else(|| root.join(report::TIERS_MD));
            let committed = if *check {
                Some(std::fs::read_to_string(&out).map_err(|e| format!("{}: {e}", out.display()))?)
            } else {
                None
            };
            let labels: Vec<String> = match (runs, &committed) {
                (None, Some(text)) => {
                    report::run_set_of(text).map_err(|e| format!("{}: {e}", out.display()))?
                }
                (None, None) => Vec::new(),
                (Some(r), _) => {
                    let l: Vec<String> = r
                        .iter()
                        .map(|l| l.trim())
                        .filter(|l| !l.is_empty())
                        .map(str::to_owned)
                        .collect();
                    if l.is_empty() {
                        return Err(format!(
                            "--runs {:?} names no run directory (without --runs the table is rendered with no run set)",
                            r.join(",")
                        ));
                    }
                    l
                }
            };
            let set = if labels.is_empty() {
                None
            } else {
                let sets = labels
                    .iter()
                    .map(|l| report::RunSet::load(&root, l))
                    .collect::<Result<Vec<_>, _>>()?;
                Some(report::Runs::new(sets)?)
            };
            let text = report::render(&golds, set.as_ref());
            if let Some(committed) = committed {
                return Ok(match report::first_difference(&committed, &text) {
                    None => {
                        println!("{} is current ({} gold files)", out.display(), golds.len());
                        ExitCode::SUCCESS
                    }
                    Some((line, ours, theirs)) => {
                        eprintln!(
                            "[fv-lab] {} differs from `fv-lab report tiers` at line {line}:\n  committed: {ours}\n  rendered:  {theirs}\nrerun `fv-lab report tiers{}` and commit it",
                            out.display(),
                            if labels.is_empty() {
                                String::new()
                            } else {
                                format!(" --runs {}", labels.join(","))
                            }
                        );
                        ExitCode::FAILURE
                    }
                });
            }
            if *stdout {
                print!("{text}");
            } else {
                std::fs::write(&out, &text).map_err(|e| format!("{}: {e}", out.display()))?;
                println!("wrote {}", out.display());
            }
            Ok(ExitCode::SUCCESS)
        }
        ReportCmd::Summary {
            run_dir,
            kind,
            family,
            json,
            root,
        } => cmd_summary(
            run_dir,
            *kind,
            family.as_deref(),
            json.as_deref(),
            root.as_ref(),
        ),
        ReportCmd::Table {
            kind,
            runs,
            json,
            out,
            stdout,
        } => cmd_table(*kind, runs, json.as_deref(), out.as_deref(), *stdout),
    }
}

fn write_text(path: &Path, text: &str) -> Result<(), String> {
    std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
}

/// `fv-lab report summary`.
fn cmd_summary(
    run_dir: &Path,
    kind: SummaryKind,
    family: Option<&str>,
    json: Option<&Path>,
    root: Option<&PathBuf>,
) -> Result<ExitCode, String> {
    use std::io::Write as _;
    if !run_dir.is_dir() {
        return Err(format!("{}: not a directory", run_dir.display()));
    }
    let takes_json = matches!(
        kind,
        SummaryKind::H3TierOptions | SummaryKind::H3TrimNvfp4 | SummaryKind::Fasth3Nvfp4
    );
    if json.is_some() && !takes_json {
        return Err("--json: only the h3-tier-options, h3-trim-nvfp4 and fasth3-nvfp4 summaries write a record".into());
    }
    if family.is_some() && kind != SummaryKind::Tier {
        return Err("--family: only the tier summary".into());
    }
    let s = match kind {
        SummaryKind::Tier => {
            let tname = match family {
                Some(f) => f.to_owned(),
                None => run_dir
                    .canonicalize()
                    .ok()
                    .and_then(|p| {
                        p.parent()
                            .and_then(|p| p.file_name())
                            .map(|n| n.to_string_lossy().into_owned())
                    })
                    .ok_or("the tier: --family (the run directory has no parent)")?,
            };
            let root = find_root(root)?;
            let lab = Lab::load(&root).map_err(|e| e.to_string())?;
            tier(&lab, &tname)?;
            let bytes = summary::tier_summary(run_dir, &tname);
            if !summary::SUMMARY_TIERS.contains(&tname.as_str()) {
                eprintln!("[fv-lab] {tname}: its runpod-matrix.sh branch printed no summary lines");
            }
            std::io::stdout()
                .write_all(&bytes)
                .map_err(|e| e.to_string())?;
            return Ok(ExitCode::SUCCESS);
        }
        SummaryKind::Hd => experiments::Summary {
            text: summary::hd_summary(run_dir, std::ffi::OsStr::new("ffprobe"))?,
            json: None,
        },
        SummaryKind::H3Graphs => experiments::h3_graphs(run_dir)?,
        SummaryKind::H3TierOptions => experiments::h3_tier_options(run_dir)?,
        SummaryKind::H3TrimNvfp4 => experiments::h3_trim_nvfp4(run_dir)?,
        SummaryKind::Fasth3Nvfp4 => experiments::fasth3_nvfp4(run_dir)?,
    };
    print!("{}", s.text);
    if let (Some(path), Some(j)) = (json, s.json_text()) {
        write_text(path, &j)?;
    }
    Ok(ExitCode::SUCCESS)
}

/// `fv-lab report table`.
fn cmd_table(
    kind: TableKind,
    runs: &[PathBuf],
    json: Option<&Path>,
    out: Option<&Path>,
    stdout: bool,
) -> Result<ExitCode, String> {
    match kind {
        TableKind::SolBench => {
            if out.is_some() {
                return Err(
                    "--out: only the timings table (sol-bench writes results.json: --json)".into(),
                );
            }
            let t = table::sol_bench(runs)?;
            print!("{}", t.table);
            if !stdout {
                write_text(json.unwrap_or(&t.results_path), &t.results_json)?;
            }
        }
        TableKind::Timings => {
            if json.is_some() {
                return Err("--json: only the sol-bench table".into());
            }
            let [run] = runs else {
                return Err("timings: one run directory".into());
            };
            let text = table::timings(run)?;
            if !stdout {
                let path = out.map_or_else(|| run.join("timings.md"), Path::to_path_buf);
                write_text(&path, &text)?;
            }
            print!("{text}");
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn main() -> ExitCode {
    match run() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("[fv-lab] FAILED: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::after_delete;

    #[test]
    fn the_delete_is_reported_with_the_runs_own_result() {
        assert_eq!(after_delete(Ok(true), Ok(())), Ok(true));
        assert_eq!(after_delete(Ok(false), Ok(())), Ok(false));
        assert_eq!(
            after_delete(Err("fetch".into()), Ok(())),
            Err("fetch".into())
        );
        assert_eq!(after_delete(Ok(true), Err("del".into())), Err("del".into()));
        assert_eq!(
            after_delete(Err("fetch".into()), Err("del".into())),
            Err("fetch; and del".into())
        );
    }
}
