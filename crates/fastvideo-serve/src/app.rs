//! Assembly: engine, stores, `ServeCtx`, routers; serving and draining.

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, Context};
use axum::Router;
use fastvideo_engine_service::{
    EngineBackend, EngineConfig, EngineService, FakeBackend, FakeConfig, FakeTiming, Mp4Mode,
    Readiness,
};
use fastvideo_media::video::FfmpegH264;
use fastvideo_protocol::{JobStore, ModelId, ProtocolId};
use fastvideo_serve_kit::store::spawn_sweeper;
use fastvideo_serve_kit::{
    Auth, CallbackSender, KeyRing, KeyStore, ServeConfig, ServeCtx, UrlKey, WebhookSigner,
};
use tokio::net::TcpListener;
use tower_http::trace::TraceLayer;
use url::Url;

use crate::adapters::{self, MountCfg};
use crate::config::{ArtifactBackend, Config, EngineBackendKind, JobBackend, Mode};
use crate::gate::{OutputPolicy, ServiceGate};
use crate::health::{self, Health};
use crate::{console, metrics, native, storage};

/// Parts tests (or other front ends) substitute.
#[derive(Default)]
pub struct Overrides {
    /// Use this job store instead of the configured one.
    pub jobs: Option<Arc<dyn JobStore>>,
    /// Use this engine instead of building one from `[engine]`.
    pub engine: Option<EngineService>,
    /// Use this D1 connection for the D1 job store instead of the HTTP API
    /// from `[jobs.d1]` (tests: the mock).
    pub d1: Option<fastvideo_serve_kit::D1Client>,
    /// Use this artifact store instead of the configured one (tests: a
    /// store with R2-like latency).
    pub artifacts: Option<Arc<dyn fastvideo_serve_kit::ArtifactStore>>,
}

/// A built server.
pub struct App {
    pub config: Config,
    pub ctx: ServeCtx,
    pub gate: Arc<ServiceGate>,
    pub router: Router,
    pub d1: Option<Arc<fastvideo_serve_kit::D1JobStore>>,
    /// Minted API keys (`/fv/v1/admin/keys`).
    pub keys: Arc<KeyStore>,
    /// Whether the admin token is the server's own (`<state_dir>/admin_token`
    /// or, on a worker, random) rather than `FV_ADMIN_TOKEN`.
    pub admin_token_generated: bool,
    /// Where the admin token came from.
    pub admin_token_source: crate::admin_token::Source,
    /// The Reactor local runtime, when mounted (feature `reactor`).
    #[cfg(feature = "reactor")]
    pub reactor: Option<fastvideo_reactor::Reactor>,
    /// This process's worker id (D1 `worker` column).
    pub worker_id: String,
    /// Experimental feature flags (`/fv/v1/admin/flags`, crate::flags).
    pub flags: Arc<crate::flags::FeatureFlags>,
    #[cfg(feature = "http-client")]
    registration: Option<crate::worker::Registration>,
    sweeper: tokio::task::JoinHandle<()>,
    key_maintenance: tokio::task::JoinHandle<()>,
    background: Vec<tokio::task::JoinHandle<()>>,
}

impl std::fmt::Debug for App {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("App")
            .field("ctx", &self.ctx)
            .finish_non_exhaustive()
    }
}

impl Drop for App {
    fn drop(&mut self) {
        self.sweeper.abort();
        self.key_maintenance.abort();
        for h in &self.background {
            h.abort();
        }
    }
}

/// The prompt upsampler from `[upsampler]` (docs/serve/prompt-upsampling.md):
/// `None` when the section is absent, or (logged) when the build has no
/// HTTP client or the client cannot be made. Never logs the key.
pub fn upsampler_service(
    c: &Config,
    models: &[fastvideo_engine_service::cuda::CudaModel],
) -> Option<Arc<fastvideo_upsampler::Service>> {
    let u = c.upsampler.as_ref()?;
    #[cfg(feature = "http-client")]
    {
        let key = (!u.api_key.is_empty()).then(|| u.api_key.expose().to_owned());
        match fastvideo_upsampler::Service::http(&u.base_url, key, u.settings()) {
            Ok(s) => {
                let counters = crate::tokens::counters(c, models);
                let tok = |x: &Option<Arc<dyn fastvideo_upsampler::TokenCounter>>| {
                    x.as_ref()
                        .map_or_else(|| "chars".to_owned(), |t| t.describe())
                };
                tracing::info!(
                    backend = %s.describe(),
                    timeout_ms = u.timeout_ms(),
                    hedge = u.hedge(),
                    local = u.is_local(),
                    default_on = u.default_on,
                    context_tokens = u.context_tokens,
                    deck_size = u.deck_size(),
                    vision = u.vision,
                    tokenizer_h3 = %tok(&counters.h3),
                    tokenizer_wan = %tok(&counters.wan),
                    tokenizer_ltx = %tok(&counters.ltx),
                    api_key = if u.api_key.is_empty() { "unset" } else { "set" },
                    "prompt upsampler configured"
                );
                Some(Arc::new(s.with_counters(counters)))
            }
            Err(e) => {
                tracing::error!(error = %e, "[upsampler] is configured but unusable: prompt expansion stays off");
                None
            }
        }
    }
    #[cfg(not(feature = "http-client"))]
    {
        let _ = (u, models);
        tracing::warn!("[upsampler] is configured but this build has no `http-client` feature: prompt expansion stays off");
        None
    }
}

/// The engine from `[engine]`.
pub fn build_engine(c: &Config) -> anyhow::Result<EngineService> {
    build_engine_with_clock(c, None)
}

/// The `[[models]]` of a config resolved against one snapshot of the family
/// manifests ([`cuda_models`]); none when the config has no `[[models]]`.
pub fn resolve_models(
    c: &Config,
) -> anyhow::Result<Vec<fastvideo_engine_service::cuda::CudaModel>> {
    if c.models.is_empty() {
        Ok(Vec::new())
    } else {
        cuda_models(c)
    }
}

/// [`build_engine`], with the fake backend's load and step time on `clock`
/// (tests pass a `ManualClock` to decide when loading and steps end).
pub fn build_engine_with_clock(
    c: &Config,
    clock: Option<std::sync::Arc<dyn fastvideo_engine_service::Clock>>,
) -> anyhow::Result<EngineService> {
    build_engine_resolved(c, &resolve_models(c)?, clock)
}

/// [`build_engine_with_clock`] with the config's `[[models]]` already
/// resolved ([`resolve_models`]).
pub fn build_engine_resolved(
    c: &Config,
    models: &[fastvideo_engine_service::cuda::CudaModel],
    clock: Option<std::sync::Arc<dyn fastvideo_engine_service::Clock>>,
) -> anyhow::Result<EngineService> {
    let mut backends: Vec<Box<dyn EngineBackend>> = match c.engine.backend {
        EngineBackendKind::Fake => {
            let f = &c.engine.fake;
            // With `[[models]]`, the fake serves those variants of the family
            // manifests (their real caps, recipes, public names and the CUDA
            // pipelines' job checks): a GPU config runs on CPU unchanged
            // but for `engine.backend`. Without, the built-in fake set.
            let mut fc = if models.is_empty() {
                FakeConfig::default()
            } else {
                FakeConfig::cuda_catalog(models)
            };
            if !f.models.is_empty() {
                let ids: Vec<&str> = f.models.iter().map(String::as_str).collect();
                fc = fc.with_models(&ids);
                if fc.models.is_empty() {
                    return Err(anyhow!("engine.fake.models matches no fake model"));
                }
            }
            if f.all_resident {
                for m in &mut fc.models {
                    m.caps.resident = true;
                }
            }
            if f.h3_1080p {
                for m in &mut fc.models {
                    if m.caps.family == fastvideo_protocol::Family::H3
                        && matches!(
                            m.caps.tier,
                            Some(fastvideo_protocol::Tier::Max | fastvideo_protocol::Tier::Turbo)
                        )
                    {
                        m.caps.canvas = m.caps.canvas.clone().with_h3_1080p();
                    }
                }
            }
            if let Some(d) = &f.device {
                fc.device_profile = Some(
                    fastvideo_engine_service::device::DeviceProfile::parse(d)
                        .map_err(|e| anyhow!("engine.fake.device: {e}"))?,
                );
            }
            fc.timing = FakeTiming {
                load: Duration::from_millis(f.load_ms),
                step: Duration::from_millis(f.step_ms),
                rtf: f.rtf,
                ..FakeTiming::default()
            };
            fc.mp4 = if f.mp4 { Mp4Mode::Auto } else { Mp4Mode::Off };
            if let Some(clock) = clock {
                fc.clock = clock;
            }
            vec![Box::new(FakeBackend::new(fc))]
        }
        EngineBackendKind::Cuda => {
            // WP-11: the CudaBackend from `[[models]]` (one GPU).
            #[cfg(feature = "cuda-engine")]
            if !models.is_empty() {
                vec![cuda_backend(c, models.to_vec())?]
            } else {
                // Without `[[models]]`: the SF-Wan-only causal backend from
                // `FV_SFWAN_WEIGHTS` (WP-15).
                if let Some(b) =
                    fastvideo_engine_service::cuda::causal::CausalCudaBackend::from_env()
                {
                    let cfg = EngineConfig {
                        queue_max: c.limits.queue_max,
                        output_dir: c.server.state_dir.join("engine-out"),
                        job_deadline: c.engine.job_deadline(),
                        ..EngineConfig::default()
                    };
                    return EngineService::start(cfg, vec![Box::new(b)])
                        .map_err(|e| anyhow!("starting the engine: {e}"));
                }
                return Err(anyhow!(
                    "engine.backend = cuda needs [[models]] (or FV_SFWAN_WEIGHTS)"
                ));
            }
            #[cfg(not(feature = "cuda-engine"))]
            return Err(anyhow!(
                "engine.backend = cuda: this fv-serve was built without the `cuda` feature"
            ));
        }
        EngineBackendKind::Tpu => {
            #[cfg(feature = "tpu")]
            {
                vec![tpu_backend(c, models)?]
            }
            #[cfg(not(feature = "tpu"))]
            return Err(anyhow!(
                "engine.backend = tpu: this fv-serve was built without the `tpu` feature"
            ));
        }
    };
    if c.engine.echo_model {
        // The loopback duplex model on its own executor (design §5.11).
        backends.push(Box::new(fastvideo_engine_service::EchoBackend));
    }
    let cfg = EngineConfig {
        queue_max: c.limits.queue_max,
        swap: c.engine.swap,
        tier_overrides: c
            .engine
            .tier_overrides
            .iter()
            .map(|(k, v)| (k.clone(), ModelId::new(v)))
            .collect(),
        output_dir: c.server.state_dir.join("engine-out"),
        job_deadline: c.engine.job_deadline(),
        ..EngineConfig::default()
    };
    EngineService::start(cfg, backends).map_err(|e| anyhow!("starting the engine: {e}"))
}

/// The TPU engine (`engine.backend = "tpu"`): the one `[[models]]` entry on
/// the first TPU, its TAEHV from `[engine.tpu] taehv`, else `$FV_TAE_DIR`,
/// else `$FV_WEIGHTS/auxiliary/tae`.
#[cfg(feature = "tpu")]
fn tpu_backend(
    c: &Config,
    models: &[fastvideo_engine_service::cuda::CudaModel],
) -> anyhow::Result<Box<dyn EngineBackend>> {
    use fastvideo_engine_service::tpu::{TpuBackend, TpuConfig};
    let [model] = models else {
        return Err(anyhow!(
            "engine.backend = tpu serves exactly one [[models]] entry ({} given)",
            models.len()
        ));
    };
    let t = &c.engine.tpu;
    let taehv = match &t.taehv {
        Some(p) => std::path::PathBuf::from(p),
        None => {
            let dir = std::env::var("FV_TAE_DIR")
                .map(std::path::PathBuf::from)
                .unwrap_or_else(|_| {
                    std::path::PathBuf::from(
                        std::env::var("FV_WEIGHTS").unwrap_or_else(|_| "/workspace/weights".into()),
                    )
                    .join("auxiliary")
                    .join("tae")
                });
            dir.join("taew2_1.safetensors")
        }
    };
    let b = TpuBackend::new(TpuConfig {
        model: model.clone(),
        taehv,
        plugin: t.plugin.as_ref().map(std::path::PathBuf::from),
        width: t.width,
        height: t.height,
        frames: t.frames,
        ffmpeg: std::path::PathBuf::from(&t.ffmpeg),
    })
    .map_err(|e| anyhow!("the TPU engine: {}", e.message))?;
    Ok(Box::new(b))
}

/// The models of `[[models]]`: each entry names a variant of the family
/// manifests (`families/*.toml`: its id, a served name or a tier alias),
/// resolved under `FV_WEIGHTS` (`/workspace/weights`) with the tiny decoders
/// under `FV_TAE_DIR` (`$FV_WEIGHTS/auxiliary/tae`). Also checks that the set
/// can share one process (process-wide technique settings). Built without
/// `cuda` so the shipped configs are tested on CPU.
pub fn cuda_models(c: &Config) -> anyhow::Result<Vec<fastvideo_engine_service::cuda::CudaModel>> {
    use fastvideo_engine_service::cuda::ProcessPlan;
    let models = catalog_models(&c.models)?;
    if !models.iter().any(|m| m.resident) {
        return Err(anyhow!(
            "[[models]]: no model is `resident = true` (nothing would load before readiness)"
        ));
    }
    ProcessPlan::for_models(&models).map_err(|e| anyhow!("[[models]]: {e}"))?;
    Ok(models)
}

/// `[[models]]`-style entries resolved against the family manifests
/// (CPU-only: no weights are read).
pub fn catalog_models(
    entries: &[crate::config::ModelCfg],
) -> anyhow::Result<Vec<fastvideo_engine_service::cuda::CudaModel>> {
    use fastvideo_engine_service::cuda::{
        catalog, model_from_catalog, ModelEntryCfg, WeightLayout,
    };
    let root = std::env::var("FV_WEIGHTS").unwrap_or_else(|_| "/workspace/weights".into());
    let mut layout = WeightLayout::new(&root);
    if let Ok(t) = std::env::var("FV_TAE_DIR") {
        layout = layout.with_tae_dir(t);
    }
    // One snapshot of the family manifests for every entry.
    let cat = catalog(&layout).map_err(|e| anyhow!("families: {e}"))?;
    entries
        .iter()
        .map(|m| {
            let extra = m
                .extra
                .iter()
                // Strings, booleans (`warmup = true`) and numbers (`steps = 4`,
                // `lora_strength = 1.1`) reach the backend as text.
                .filter_map(|(k, v)| {
                    v.as_str()
                        .map(str::to_owned)
                        .or_else(|| v.as_bool().map(|b| b.to_string()))
                        .or_else(|| v.as_integer().map(|i| i.to_string()))
                        .or_else(|| v.as_float().map(|f| f.to_string()))
                        .map(|s| (k.clone(), s))
                })
                .collect();
            model_from_catalog(
                &cat,
                &ModelEntryCfg {
                    // Empty: the resolved variant's id (not the alias named).
                    id: m.id.clone().unwrap_or_default(),
                    variant: m.variant.clone(),
                    weights: m.weights.as_ref().map(Into::into),
                    resident: m.resident,
                    served_names: m.served_names.clone(),
                    extra,
                },
            )
            .map_err(|e| anyhow!("[[models]]: {e}"))
        })
        .collect::<anyhow::Result<Vec<_>>>()
}

/// The WP-11 `CudaBackend` (GPU 0) for `[[models]]` ([`cuda_models`]).
#[cfg(feature = "cuda-engine")]
fn cuda_backend(
    c: &Config,
    models: Vec<fastvideo_engine_service::cuda::CudaModel>,
) -> anyhow::Result<Box<dyn EngineBackend>> {
    use fastvideo_engine_service::cuda::{CudaBackend, CudaBackendConfig, Mp4Encoder};
    let mut cfg = CudaBackendConfig::new(0, models);
    cfg.work_dir = c.server.state_dir.join("engine-work");
    cfg.text_cache = Some(c.server.state_dir.join("text-cache"));
    // `auto` was resolved at startup (encoders::resolve) to nvenc or the
    // CPU test encoder.
    cfg.encoder = if c.engine.post_encoder == "cpu-test-x264" {
        Mp4Encoder::Libx264CpuTest
    } else {
        Mp4Encoder::Nvenc
    };
    cfg.mp4_fragmented = c.engine.mp4_fragmented;
    let b = CudaBackend::new(cfg).map_err(|e| anyhow!("cuda backend: {e}"))?;
    Ok(Box::new(b))
}

fn public_base(c: &Config) -> anyhow::Result<Url> {
    if let Some(u) = &c.server.public_base_url {
        return Url::parse(u).context("server.public_base_url");
    }
    let addr: SocketAddr = c.bind_addr()?;
    // Runpod pod proxy / LB URL, Vast public IP:port (WP-16 discovery).
    if c.server.mode == Mode::Http {
        if let Some(u) =
            fastvideo_deploy::env::Discovery::from_process().public_base_url(addr.port())
        {
            return Url::parse(&u).context("discovered public base URL");
        }
    }
    let host = if addr.ip().is_unspecified() {
        "127.0.0.1".to_owned()
    } else {
        addr.ip().to_string()
    };
    Url::parse(&format!("http://{host}:{}", addr.port())).context("public base")
}

fn worker_id(c: &Config) -> String {
    c.server
        .worker_id
        .clone()
        .unwrap_or_else(|| format!("fv-{}", fastvideo_serve_kit::random_token()))
}

impl App {
    /// Builds everything (starts the engine and background tasks; needs a
    /// tokio runtime).
    pub async fn build(mut config: Config, ov: Overrides) -> anyhow::Result<App> {
        // `auto` encoder settings → NVENC or OpenH264, probed once.
        crate::encoders::resolve(&mut config).await;
        tokio::fs::create_dir_all(&config.server.state_dir)
            .await
            .with_context(|| format!("creating {}", config.server.state_dir.display()))?;
        let base = public_base(&config)?;
        let worker = worker_id(&config);
        crate::trace_http::install(&worker);
        let key = if config.artifacts.signing_key.is_empty() {
            tracing::warn!("FV_URL_SIGNING_KEY is not set: /files URLs die with this process");
            UrlKey::random()
        } else {
            UrlKey::new(config.artifacts.signing_key.expose())
        };
        let artifacts = match ov.artifacts.clone() {
            Some(a) => a,
            None => storage::build_artifacts(&config, &base, &key).map_err(|e| anyhow!(e))?,
        };
        let worker_role = config.server.role == crate::config::Role::Worker;
        // Direct output uploads through the family objects' part URLs
        // (docs/serve/dispatch-do-family.md §7): in front of the store.
        #[cfg(feature = "http-client")]
        let direct_uploads = (worker_role
            && config.dispatch.direct_upload
            && !config.dispatch.families.is_empty())
        .then(|| crate::upload::Uploads::new(u64::from(config.dispatch.upload_part_mib) << 20));
        #[cfg(feature = "http-client")]
        let artifacts: Arc<dyn fastvideo_serve_kit::ArtifactStore> = match &direct_uploads {
            Some(u) => crate::upload::DirectStore::new(artifacts, u.clone()),
            None => artifacts,
        };
        // A direct worker (clients call it, `cluster.direct`) keeps its
        // own API auth; validate() refused trust-gateway for it.
        let direct = worker_role && config.cluster.direct;
        // A front behind the edge: the edge authenticates, this worker
        // applies each API's policy to its verdict (docs/serve/edge-control-plane.md).
        let front = worker_role && config.dispatch.front;
        if front && config.auth.mode != fastvideo_serve_kit::AuthMode::TrustEdge {
            tracing::info!("dispatch.front: API auth is the edge's (trust-edge); every route needs the internal token");
            config.auth.mode = fastvideo_serve_kit::AuthMode::TrustEdge;
        }
        if worker_role
            && !direct
            && !front
            && config.auth.mode != fastvideo_serve_kit::AuthMode::TrustGateway
        {
            tracing::info!("server.role = worker (an executor: neither a front nor direct): every route needs the internal token");
            config.auth.mode = fastvideo_serve_kit::AuthMode::TrustGateway;
        }
        let (jobs, d1, jobs_kind) = match ov.jobs {
            Some(j) => (j, None, "custom"),
            None => {
                let j = storage::build_jobs(&config, &worker, artifacts.clone(), ov.d1.clone())
                    .await
                    .map_err(|e| anyhow!(e))?;
                let kind = match j.kind {
                    JobBackend::D1 => "d1",
                    JobBackend::Memory => "memory",
                    _ => "file",
                };
                (j.store, j.d1, kind)
            }
        };
        // `[[models]]` resolved once: the engine and the prompt upsampler's
        // tokenizers read the same snapshot of the family manifests.
        let models = resolve_models(&config)?;
        let engine = match ov.engine {
            Some(e) => e,
            None => build_engine_resolved(&config, &models, None)?,
        };
        let encoder = match config.engine.post_encoder.as_str() {
            "cpu-test-x264" => FfmpegH264::Libx264CpuTest,
            "auto" if crate::encoders::auto_selection().1.post == "cpu-test-x264" => {
                FfmpegH264::Libx264CpuTest
            }
            _ => FfmpegH264::Nvenc,
        };
        let gate = ServiceGate::new(
            engine,
            OutputPolicy {
                placeholder: config.engine.backend == EngineBackendKind::Fake
                    && config.engine.fake.placeholder_output,
                encoder,
                scratch: config.server.state_dir.join("outputs"),
                fragmented: config.engine.mp4_fragmented,
            },
        );

        let mut sc = ServeConfig::new(base.clone(), &config.server.state_dir);
        sc.url_ttl = Duration::from_secs(config.artifacts.url_ttl_s);
        sc.body_max_bytes = config.limits.body_max_mb * 1024 * 1024;
        sc.sync_timeout = Duration::from_secs(config.server.sync_timeout_s);
        let mut retention = BTreeMap::new();
        for (name, secs) in &config.jobs.retention_s {
            if let Some(p) = ProtocolId::ALL.iter().find(|p| p.as_str() == name) {
                retention.insert(*p, Duration::from_secs(*secs));
            }
        }
        sc.retention = retention;
        let keys = if config.auth.keys.is_empty() {
            KeyRing::default()
        } else {
            KeyRing::from_hash_list(config.auth.keys.expose()).map_err(|e| anyhow!(e))?
        };
        let key_store = storage::build_key_store(&config, ov.d1.clone())
            .await
            .map_err(|e| anyhow!(e))?;
        if config.auth.mode == fastvideo_serve_kit::AuthMode::Keys
            && keys.is_empty()
            && key_store.list().is_empty()
        {
            tracing::warn!("auth.mode = keys with no FV_API_KEYS and no minted keys: keyed APIs answer 401 until a key is minted (/console/admin)");
        }
        let admin_resolved = crate::admin_token::resolve(&config, !worker_role)?;
        let admin_token_generated = admin_resolved.source != crate::admin_token::Source::Configured;
        let admin_token_source = admin_resolved.source.clone();
        let sealed_admin = admin_resolved.sealed;
        let admin = admin_resolved.token;
        // fal webhooks are Ed25519-signed with a key published at
        // /.well-known/jwks.json; without FV_WEBHOOK_ED25519_KEY the key is
        // per process (receivers must re-fetch the JWKS after restarts).
        let signer = if config.webhook_key.is_empty() {
            if config.protocols.fal {
                tracing::warn!(
                    "FV_WEBHOOK_ED25519_KEY is not set: fal webhooks use a per-process key"
                );
            }
            WebhookSigner::random("fv-serve")
        } else {
            WebhookSigner::from_seed_str(config.webhook_key.expose(), "fv-serve")
                .map_err(|e| anyhow!(e))?
        };
        let mut callbacks = CallbackSender::new(CallbackSender::default_transport(), Some(signer));
        if config.server.callbacks_allow_private {
            tracing::warn!("server.callbacks_allow_private: webhooks may target loopback/private hosts (tests only)");
            callbacks.target.allow_private = true;
        }
        // A worker's jobs came through the gateway, which ran the MiniMax
        // callback challenge when it took the request.
        // A front takes requests itself, so it runs the challenge.
        callbacks.challenge_done_elsewhere = worker_role && !direct && !front;
        callbacks.challenge_done_when_dispatched = front;
        let callbacks = Arc::new(callbacks);
        let mcfg = mount_cfg(&config);
        // A front: the read-through store over the worker's own D1 store,
        // rows inserted behind the enqueue, pollers woken by the family
        // object (crate::front).
        #[cfg(feature = "http-client")]
        let front_cfg = if front {
            crate::front::FrontCfg::from_config(&config)
        } else {
            None
        };
        #[cfg(feature = "http-client")]
        let front_gate = front_cfg
            .as_ref()
            .map(|fc| crate::front::FrontGate::new(gate.clone(), fc.clone()));
        #[cfg(feature = "http-client")]
        let jobs: Arc<dyn JobStore> = match (&front_cfg, &d1, &front_gate) {
            (Some(fc), Some(d1s), Some(fg)) => {
                let store = Arc::new(crate::front::store::FrontJobStore::new(
                    d1s.clone(),
                    Duration::from_millis(config.cluster.watch_poll_ms.max(50)),
                ));
                store.set_insert_behind(Arc::new(|_| true));
                store.set_waiter(crate::front::DoWaiter::new(fc, fg.families()));
                store
            }
            (Some(_), None, _) => {
                return Err(anyhow!(
                    "dispatch.front needs the D1 job store (jobs.backend = d1)"
                ))
            }
            _ => jobs,
        };
        #[cfg(not(feature = "http-client"))]
        if worker_role {
            return Err(anyhow!(
                "the worker role needs fv-serve built with `http-client`"
            ));
        }
        #[cfg(feature = "http-client")]
        let engine_gate: Arc<dyn fastvideo_serve_kit::EngineGate> = match &front_gate {
            Some(f) => f.clone(),
            None => gate.clone(),
        };
        #[cfg(not(feature = "http-client"))]
        let engine_gate: Arc<dyn fastvideo_serve_kit::EngineGate> = gate.clone();
        // Experimental feature flags: in D1 beside the jobs when there is
        // D1, else in the state dir; applied to the caps every API
        // negotiates against (crate::flags).
        let flags = match &d1 {
            Some(d) => crate::flags::FeatureFlags::d1(d.client().clone()).await,
            None => {
                crate::flags::FeatureFlags::file(config.server.state_dir.join("feature_flags.json"))
                    .await
            }
        };
        let flags_refresh = flags.spawn_refresh(Duration::from_secs(30));
        let engine_gate: Arc<dyn fastvideo_serve_kit::EngineGate> =
            Arc::new(crate::flags::FlaggedGate {
                inner: engine_gate,
                flags: flags.clone(),
            });
        let mut builder = ServeCtx::builder(sc, engine_gate)
            .auth(Auth::new(config.auth.mode, keys).with_key_store(key_store.clone()))
            .url_key(key)
            .jobs(jobs.clone())
            .artifacts(artifacts)
            .callbacks(callbacks);
        for (p, r) in adapters::renderers(&mcfg) {
            builder = builder.renderer(p, r);
        }
        if let Some(dir) = &config.artifacts.local_dir {
            builder = builder.artifacts_root(dir);
        }
        if let Some(u) = upsampler_service(&config, &models) {
            builder = builder.upsampler(u);
        }
        // `[moderation]`: the NCII prompt guard (CPU), loaded before any
        // request is admitted; a configured guard that cannot load stops the
        // start (fail closed).
        let moderation = config.moderation.clone();
        let moderator = tokio::task::spawn_blocking(move || {
            crate::moderation::from_config(&moderation, &crate::config::ProcessEnv)
        })
        .await
        .context("loading the NCII guard")??;
        if let Some(m) = moderator {
            builder = builder.moderator(m);
        }
        let ctx = builder
            .build()
            .await
            .context("building the serve context")?;
        gate.attach(ctx.clone());
        #[cfg(feature = "http-client")]
        if let (Some(f), Some(fc)) = (&front_gate, &front_cfg) {
            f.attach(ctx.clone());
            // Upload tokens carry this front's tag (the edge routes their
            // PUT and file reads here); other fronts' uploads come through
            // the edge.
            ctx.uploads()
                .set_token_prefix(&fastvideo_dispatch_proto::front::worker_tag(&worker));
            ctx.uploads().set_remote(crate::front::EdgeUploads::new(fc));
        }
        let admin = Arc::new(admin);
        // Streaming front-ends that own sockets answer offers on one shared
        // WebRTC host (the Reactor runtime, the fal director, native WHIP
        // ingest): they share the `[webrtc]` ports.
        #[cfg(feature = "webrtc")]
        let ingest_on = config.protocols.native
            && gate
                .engine()
                .caps()
                .models()
                .any(|m| m.stream.as_ref().is_some_and(|s| s.duplex().is_some()));
        #[cfg(feature = "webrtc")]
        let rtc_host = {
            let reactor_on = cfg!(feature = "reactor") && config.protocols.reactor;
            let director_on = cfg!(all(feature = "fal", feature = "webrtc"))
                && config.protocols.fal
                && config.protocols.fal_director;
            if reactor_on || director_on || ingest_on {
                match crate::rtc::bind(&config).await {
                    Ok(h) => Some(h),
                    Err(e) => {
                        tracing::error!(error = %format!("{e:#}"), "no WebRTC host: the Reactor runtime, the fal director and WHIP ingest are not mounted");
                        None
                    }
                }
            } else {
                None
            }
        };
        #[allow(unused_mut)]
        let mut streams = Router::new();
        #[cfg(feature = "reactor")]
        let reactor = match (&rtc_host, config.protocols.reactor) {
            (Some(host), true) => match crate::reactor::build_on_moderated(
                &config,
                gate.engine(),
                host.clone(),
                Some(crate::reactor::ingest_auth(ctx.clone())),
                ctx.moderator().cloned(),
            ) {
                Ok(r) => {
                    streams = streams.merge(fastvideo_reactor::router(r.clone()));
                    Some(r)
                }
                Err(e) => {
                    tracing::error!(error = %format!("{e:#}"), "the Reactor runtime is not mounted");
                    None
                }
            },
            _ => None,
        };
        // Native WHIP ingest into duplex models (design §5.11).
        #[cfg(feature = "webrtc")]
        if let (Some(host), true) = (&rtc_host, ingest_on) {
            let settings = crate::ingest::IngestSettings::from_config(&config);
            streams = streams.merge(
                crate::ingest::routes(gate.clone(), host.clone(), settings).with_state(ctx.clone()),
            );
        }
        // Minted API keys: /fv/v1/admin/keys behind the admin token.
        streams = streams
            .merge(fastvideo_serve_kit::admin_routes(
                key_store.clone(),
                admin.clone(),
            ))
            .merge(crate::flags::routes(flags.clone(), admin.clone()))
            .merge(crate::admin_token::routes(sealed_admin));
        // Edge sessions taken by the family links, bound to the director
        // and Reactor sessions they stand for: a session that ends here gives
        // its lease back at once (crate::edge_sessions).
        #[allow(unused_variables)]
        let edge_sessions = crate::edge_sessions::EdgeSessions::new();
        #[cfg(feature = "reactor")]
        if let Some(r) = &reactor {
            crate::reactor::bind_edge_sessions(r, edge_sessions.clone());
        }
        #[allow(unused_mut)]
        let mut fal_extra: Router<ServeCtx> = Router::new();
        #[cfg(all(feature = "fal", feature = "webrtc"))]
        if let (Some(host), true) = (
            &rtc_host,
            config.protocols.fal && config.protocols.fal_director,
        ) {
            let svc = crate::director::build(
                &config,
                &mcfg,
                gate.engine().clone(),
                host.clone(),
                Some(edge_sessions.clone()),
            );
            streams = streams
                .merge(crate::director_sessions::routes(svc.clone()).with_state(ctx.clone()));
            fal_extra = fastvideo_fal::director::routes(svc);
        }
        #[allow(unused_mut)]
        let mut background = vec![flags_refresh];
        #[cfg(feature = "http-client")]
        let mut registration = None;
        // Worker role: the gateway's internal routes (before the route
        // layers, so metrics and the multi-worker filter see them).
        #[cfg(feature = "http-client")]
        if worker_role {
            let drained = Arc::new(std::sync::atomic::AtomicBool::new(false));
            if let (Some(pool), Some(d), Some(url), true, Mode::Http) = (
                &config.cluster.pool,
                &d1,
                &config.server.public_base_url,
                config.cluster.register,
                config.server.mode,
            ) {
                let reg = crate::worker::Registration {
                    db: d.client().clone(),
                    pool: pool.clone(),
                    worker_id: worker.clone(),
                    url: url.trim_end_matches('/').to_owned(),
                    gate: gate.clone(),
                    drained: drained.clone(),
                };
                background.push(crate::worker::spawn_registration(reg.clone()));
                registration = Some(reg);
            }
            let st = crate::worker::WorkerState::new(
                ctx.clone(),
                gate.clone(),
                d1.clone(),
                worker.clone(),
                config.cluster.pool.clone(),
                config.limits.queue_max,
            )
            .with_drain(drained, registration.clone());
            let st = Arc::new(st);
            // Push dispatch: a socket to the pool's Durable Object
            // (docs/serve/gateway-cloudflare.md), or one per model family
            // with the GPU's arbiter (docs/serve/dispatch-do-family.md); the
            // internal routes stay.
            // This pod's own URL (signalling, the edge's forwards); the
            // public base stays the URL clients see (the edge, behind one).
            let endpoint = config
                .dispatch
                .endpoint
                .clone()
                .unwrap_or_else(|| base.as_str().to_owned())
                .trim_end_matches('/')
                .to_owned();
            let front_source = config.dispatch.front.then(|| {
                let (cfg, gate, url, id) = (
                    Arc::new(config.clone()),
                    gate.clone(),
                    endpoint.clone(),
                    worker.clone(),
                );
                crate::edge_link::FrontSource(Arc::new(move || {
                    crate::front::front_info(&cfg, &gate, &url, &id)
                }))
            });
            if let Some(do_url) = &config.dispatch.do_url {
                use fastvideo_dispatch_proto::Scope;
                let link = |scope: Scope| crate::edge_link::LinkCfg {
                    do_url: do_url.clone(),
                    scope,
                    token: config.cluster.internal_token.expose().to_owned(),
                    capacity: config.dispatch.capacity,
                    status_every: std::time::Duration::from_secs(config.dispatch.status_s.max(1)),
                    endpoint: endpoint.clone(),
                    engine_out: config.server.state_dir.join("engine-out"),
                    model_families: config.dispatch.model_families.clone(),
                    front: front_source.clone(),
                };
                if !config.dispatch.families.is_empty() {
                    let fam = crate::edge_link::Family {
                        arbiter: Arc::new(crate::arbiter::Arbiter::new(
                            config.dispatch.capacity,
                            config.dispatch.sessions,
                            config.dispatch.session_exclusive,
                        )),
                        uploads: direct_uploads.clone(),
                        sessions: edge_sessions.clone(),
                    };
                    for f in &config.dispatch.families {
                        background.push(crate::edge_link::spawn(
                            st.clone(),
                            link(Scope::Family(f.clone())),
                            Some(fam.clone()),
                        ));
                    }
                } else if let Some(pool) = &config.cluster.pool {
                    background.push(crate::edge_link::spawn(
                        st.clone(),
                        link(Scope::Pool(pool.clone())),
                        None,
                    ));
                }
            }
            streams = streams.merge(crate::worker::routes_shared(st));
        }
        let mut router = assemble(&config, &ctx, &gate, jobs_kind, streams, fal_extra);
        #[cfg(feature = "http-client")]
        if worker_role {
            router = crate::worker::token_layer(
                router,
                Arc::from(config.cluster.internal_token.expose()),
                direct,
                front,
            );
        }
        if config.server.forward {
            let ready = Arc::new(std::sync::OnceLock::new());
            let h = fastvideo_deploy::dispatch::RouterHandler::new(router.clone()).with_info(
                crate::deploy::info_fn(&config, gate.clone(), crate::deploy::Boot::now(), ready),
            );
            router = crate::deploy::with_forward(router, h);
        }
        let sweeper = spawn_sweeper(
            jobs,
            Duration::from_secs(config.jobs.sweep_interval_s.max(1)),
        );
        // D1 is shared between workers: reload it so keys minted or revoked
        // elsewhere apply here within 30 s.
        let refresh = (key_store.backend_kind() == "d1").then_some(Duration::from_secs(30));
        let key_maintenance = key_store.spawn_maintenance(refresh, Duration::from_secs(30));
        Ok(App {
            config,
            ctx,
            gate,
            router,
            d1,
            keys: key_store,
            admin_token_generated,
            admin_token_source,
            #[cfg(feature = "reactor")]
            reactor,
            worker_id: worker,
            flags,
            #[cfg(feature = "http-client")]
            registration,
            sweeper,
            key_maintenance,
            background,
        })
    }

    /// Serves on `listener` until `stop` resolves, then drains (§6.3):
    /// admission stops (503), queued jobs are cancelled, the running one
    /// gets `shutdown_grace`, pending D1 writes are flushed, HTTP closes.
    pub async fn serve(
        self,
        listener: TcpListener,
        stop: impl std::future::Future<Output = ()> + Send + 'static,
    ) -> anyhow::Result<()> {
        self.announce();
        let drained = self.drain_after(stop);
        axum::serve(listener, self.router.clone())
            .with_graceful_shutdown(drained)
            .await
            .context("HTTP server")?;
        Ok(())
    }

    /// `FV-SERVE READY …` on stdout once the engine's models are ready
    /// ([`announce_ready`]).
    fn announce(&self) {
        announce_ready(self.gate.clone());
    }

    /// Waits for `stop`, then drains (see [`App::serve`]).
    fn drain_after(
        &self,
        stop: impl std::future::Future<Output = ()> + Send + 'static,
    ) -> impl std::future::Future<Output = ()> + Send + 'static {
        let gate = self.gate.clone();
        let grace = self.config.shutdown_grace();
        let d1 = self.d1.clone();
        let keys = self.keys.clone();
        #[cfg(feature = "reactor")]
        let reactor = self.reactor.clone();
        #[cfg(feature = "http-client")]
        let registration = self.registration.clone();
        async move {
            stop.await;
            tracing::info!("shutdown requested: draining");
            #[cfg(feature = "http-client")]
            if let Some(r) = &registration {
                gate.stop_admission();
                r.write(true).await;
            }
            // Reactor: `session_ended` with RT's drain reason, then close.
            #[cfg(feature = "reactor")]
            if let Some(r) = &reactor {
                r.drain().await;
            }
            drain(&gate, grace, d1.as_deref()).await;
            if let Err(e) = keys.flush().await {
                tracing::warn!(error = %e, "api keys: writing last_used_at failed");
            }
            tracing::info!("drained");
        }
    }
}

/// Serves on `listener` from the start while `build` runs (the encoder
/// probe, stores, D1, the engine), then hands every request to the built
/// app, which serves and drains as [`App::serve`]. Until the app exists
/// the probes answer without blocking: `/ping` **204** (Runpod load
/// balancer: initializing), `/health` and `/healthz` 503 `loading`, every
/// other route 503 with `Retry-After`. Model loading itself runs in the
/// background after `build` (`/ping` stays 204 until ready), so no probe
/// waits for weights. A failed `build` stops the listener and returns
/// the error; `stop` during `build` exits without draining.
pub async fn serve_while_building(
    listener: TcpListener,
    build: impl std::future::Future<Output = anyhow::Result<App>> + Send,
    stop: impl std::future::Future<Output = ()> + Send + 'static,
) -> anyhow::Result<()> {
    let slot: Arc<std::sync::OnceLock<Router>> = Arc::default();
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
    let boot = booting_router(slot.clone());
    let server = tokio::spawn(async move {
        axum::serve(listener, boot)
            .with_graceful_shutdown(async {
                let _ = rx.await;
            })
            .await
    });
    // `stop` fires once; a watch lets both the build race and the drain
    // wait on it.
    let (stop_tx, stop_rx) = tokio::sync::watch::channel(false);
    let stop_task = tokio::spawn(async move {
        stop.await;
        let _ = stop_tx.send(true);
    });
    let stopped = |mut rx: tokio::sync::watch::Receiver<bool>| async move {
        let _ = rx.wait_for(|s| *s).await;
    };
    let built = tokio::select! {
        r = build => r,
        _ = stopped(stop_rx.clone()) => {
            let _ = tx.send(());
            let _ = server.await;
            return Ok(());
        }
    };
    let app = match built {
        Ok(a) => a,
        Err(e) => {
            stop_task.abort();
            let _ = tx.send(());
            let _ = server.await;
            return Err(e);
        }
    };
    let _ = slot.set(app.router.clone());
    app.announce();
    tracing::info!("app built: serving every route");
    app.drain_after(stopped(stop_rx)).await;
    let _ = tx.send(());
    server
        .await
        .context("HTTP server task")?
        .context("HTTP server")?;
    Ok(())
}

/// The router while the app builds: [`booting_reply`] until `slot` holds
/// the built router, then that router.
fn booting_router(slot: Arc<std::sync::OnceLock<Router>>) -> Router {
    Router::new().fallback(move |req: axum::extract::Request| {
        let slot = slot.clone();
        async move {
            use tower::ServiceExt;
            match slot.get() {
                Some(r) => r.clone().oneshot(req).await.unwrap_or_else(|e| match e {}),
                None => booting_reply(req.uri().path()),
            }
        }
    })
}

/// A probe's answer before the app is built (see [`serve_while_building`]).
fn booting_reply(path: &str) -> axum::response::Response {
    use axum::http::{header, StatusCode};
    use axum::response::IntoResponse;
    use axum::Json;
    use serde_json::json;
    match path {
        "/ping" => StatusCode::NO_CONTENT.into_response(),
        "/health" => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status": "loading", "model_loaded": false, "state": "LOADING"})),
        )
            .into_response(),
        "/healthz" => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"state": "starting"})),
        )
            .into_response(),
        _ => (
            StatusCode::SERVICE_UNAVAILABLE,
            [(header::RETRY_AFTER, "5")],
            Json(json!({"error": {"kind": "loading", "message": "fv-serve is starting"}})),
        )
            .into_response(),
    }
}

/// Stops admission, drains the engine, waits for the job pumps, flushes D1.
pub async fn drain(
    gate: &ServiceGate,
    grace: Duration,
    d1: Option<&fastvideo_serve_kit::D1JobStore>,
) {
    gate.stop_admission();
    gate.engine().drain(grace).await;
    // Let the per-job pumps record the terminal events (and fire callbacks).
    tokio::time::sleep(Duration::from_millis(200)).await;
    if let Some(d) = d1 {
        d.flush_all().await;
    }
}

/// Prints `FV-SERVE READY models=<ids>` once the engine is ready (the Vast
/// PyWorker tails stdout for it, design §6.1).
fn announce_ready(gate: Arc<ServiceGate>) {
    tokio::spawn(async move {
        match gate.engine().wait_ready().await {
            Readiness::Ready => {
                let ids: Vec<String> = gate
                    .engine()
                    .caps()
                    .models()
                    .map(|m| m.id.0.clone())
                    .collect();
                println!("FV-SERVE READY models={}", ids.join(","));
                tracing::info!(models = ids.len(), "ready");
            }
            Readiness::Failed(e) => tracing::error!(error = %e, "model loading failed"),
            Readiness::Loading { .. } => {}
        }
    });
}

/// The adapters' view of the config.
pub fn mount_cfg(config: &Config) -> MountCfg {
    MountCfg {
        protocols: config.protocols.clone(),
        body_max: config.limits.body_max_mb * 1024 * 1024,
        sync_timeout: Duration::from_secs(config.server.sync_timeout_s),
        url_ttl: Duration::from_secs(config.artifacts.url_ttl_s),
        ltx: config.ltx.clone(),
    }
}

/// The APIs this build and config mount (`protocols` of
/// `/fv/v1/capabilities`): the console shows snippets and pages for these
/// only. `reactor` and `fal_director` also need the WebRTC host, which a
/// failed bind leaves out (logged at startup).
pub fn mounted_protocols(config: &Config) -> serde_json::Value {
    let p = &config.protocols;
    serde_json::json!({
        "native": p.native,
        "fal": cfg!(feature = "fal") && p.fal,
        "fal_director": cfg!(all(feature = "fal", feature = "webrtc")) && p.fal && p.fal_director,
        "openai_videos": cfg!(feature = "openai-videos") && p.openai_videos,
        "fastwan": cfg!(feature = "openai-videos") && p.fastwan,
        "minimax": cfg!(feature = "minimax") && p.minimax,
        "ltx": cfg!(feature = "ltxapi") && p.ltx,
        "reactor": cfg!(feature = "reactor") && p.reactor,
        // `POST /fv/v1/streams` (publishing to a WHIP endpoint) needs `webrtc` + `http-client`.
        "streams": p.native && crate::streams::PUBLISHER,
        // `/v1/segments` (docs/serve/segments.md).
        "segments": p.native && config.segments.enabled,
    })
}

/// The full router: health + serve-kit files/uploads + native + adapters,
/// with request metrics and tracing, and the `/console` pages.
/// `streams` carries the streaming front-ends that are built with their own
/// state (the Reactor runtime) and the admin key routes; `fal_extra` goes
/// into the fal router (the
/// director's routes, so `/fal/proxy` reaches them).
pub fn assemble(
    config: &Config,
    ctx: &ServeCtx,
    gate: &Arc<ServiceGate>,
    jobs_kind: &'static str,
    streams: Router,
    fal_extra: Router<ServeCtx>,
) -> Router {
    let mcfg = mount_cfg(config);
    let mut kit: Router<ServeCtx> = ctx.routes();
    if config.protocols.native {
        // `GET /fv/v1/params`: every mounted endpoint's ParamSpec (plan E2),
        // with native auth: mounted with the native API, like
        // `/fv/v1/capabilities`.
        kit = kit.merge(crate::params::routes(mcfg.clone()));
        // The gold lab records the console shows per model (src/gold.rs).
        kit = kit.merge(crate::gold::routes());
        kit = kit.merge(native::routes(
            gate.clone(),
            mcfg.body_max,
            mcfg.sync_timeout,
            config.streams.causal_limits(),
            mounted_protocols(config),
        ));
        kit = kit.merge(crate::streams::routes(
            gate.clone(),
            crate::streams::StreamsConfig::from_config(config),
        ));
        if config.segments.enabled {
            kit = kit.merge(crate::segments::routes(
                gate.clone(),
                crate::segments::SegmentsConfig::from_config(config),
                config.server.state_dir.join("segments"),
            ));
        }
    }
    let (adapters, stateful) = adapters::mount(&mcfg, ctx, fal_extra);
    kit = kit.merge(adapters);
    let artifacts_kind = match config.artifact_backend() {
        ArtifactBackend::S3 => "s3",
        _ => "local",
    };
    let h = Health {
        gate: gate.clone(),
        metrics: metrics::install(),
        jobs_backend: jobs_kind,
        artifacts_backend: artifacts_kind,
        root_model: adapters::root_model(&mcfg, ctx),
    };
    let mut r = kit
        .with_state(ctx.clone())
        .merge(stateful)
        .merge(streams)
        .merge(health::routes(h));
    if config.server.console {
        r = r.merge(console::routes());
    }
    // docs/serve/tracing.md: what this process recorded under a trace, and
    // events posted in by the edge and the browser.
    r = r.merge(crate::trace_http::routes());
    let r = r.route_layer(axum::middleware::from_fn(metrics::track));
    // Behind a load balancer with several workers: only the routes every
    // worker can answer (design §6.2).
    let policy = crate::multiworker::Policy::from_config(config, jobs_kind);
    if policy.multi() {
        tracing::warn!(
            policy = %crate::multiworker::summary(&policy),
            "server.workers_max > 1: serving only routes any worker can answer"
        );
    }
    let r = crate::multiworker::layer(r, policy, &config.protocols.fal_apps)
        .layer(axum::middleware::from_fn(crate::trace_http::layer))
        .layer(TraceLayer::new_for_http());
    match cors_layer(&config.server.cors_origins) {
        Some(cors) => r.layer(cors),
        None => r,
    }
}

/// Response headers a cross-origin page may read: the FastVideo metric
/// headers, our tier/recipe metadata and the fal request id.
const CORS_EXPOSE: [&str; 14] = [
    "x-request-id",
    "x-model",
    "x-inference-time-s",
    "x-stage-durations",
    "x-peak-memory-mb",
    "x-fv-tier",
    "x-fv-recipe",
    "x-fv-quality",
    "x-fal-request-id",
    "content-disposition",
    "content-length",
    // Request tracing (docs/serve/tracing.md).
    "traceparent",
    "x-fv-trace-t",
    "server-timing",
];

/// CORS for every route (`server.cors_origins`, config validated): answers
/// preflights (so `PUT /uploads/{token}` and `POST /storage/upload/initiate`
/// work from a page on another origin, as fal's storage does) with the
/// request's method and headers mirrored (`Authorization` is never covered
/// by a `*` allow-list, so it must be echoed), and exposes the metric
/// headers. `["*"]` allows any origin; `[]` is `None` (no CORS). Never with
/// credentials.
pub fn cors_layer(origins: &[String]) -> Option<tower_http::cors::CorsLayer> {
    use axum::http::{HeaderName, HeaderValue};
    use tower_http::cors::{AllowHeaders, AllowMethods, AllowOrigin, CorsLayer};
    if origins.is_empty() {
        return None;
    }
    let allow = if origins.iter().any(|o| o == "*") {
        AllowOrigin::any()
    } else {
        AllowOrigin::list(origins.iter().filter_map(|o| HeaderValue::from_str(o).ok()))
    };
    Some(
        CorsLayer::new()
            .allow_origin(allow)
            .allow_methods(AllowMethods::mirror_request())
            .allow_headers(AllowHeaders::mirror_request())
            .expose_headers(CORS_EXPOSE.map(HeaderName::from_static))
            .max_age(Duration::from_secs(3600)),
    )
}
