//! A safe wrapper over the PJRT C API: load a plugin (`libtpu.so`), create a
//! client, compile StableHLO text, move buffers and execute.
//!
//! The plugin is opened with `dlopen` at run time, so the binary links
//! nothing of XLA or libtpu (the TPU twin of ADR-0024's driver-only rule):
//! a host without the plugin gets an error from [`Plugin::load`], never a
//! link failure.

pub mod ffi;

use ffi::*;
use sha2::{Digest, Sha256};
use std::ffi::{c_char, c_void};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::Arc;

/// An error from the plugin (`PJRT_Error`, with its `PJRT_Error_Code`) or
/// from loading it.
#[derive(Debug, thiserror::Error)]
pub enum PjrtError {
    #[error("cannot load PJRT plugin {path}: {msg}")]
    Load { path: String, msg: String },
    #[error("PJRT plugin {path}: {msg}")]
    Plugin { path: String, msg: String },
    #[error("PJRT {call} failed (code {code}): {msg}")]
    Call {
        call: &'static str,
        code: i32,
        msg: String,
    },
    #[error("PJRT: {0}")]
    Usage(String),
}

pub type Result<T> = std::result::Result<T, PjrtError>;

/// Where to find the TPU plugin, in order: `FASTVIDEO_PJRT_PLUGIN` (any
/// PJRT plugin, the TPU one or another), `TPU_LIBRARY_PATH` (the variable
/// jax and torch_xla read), then `libtpu/libtpu.so` inside the Python
/// site-packages directories of the usual installs (`pip install libtpu`).
pub fn default_plugin_path() -> Option<PathBuf> {
    for var in ["FASTVIDEO_PJRT_PLUGIN", "TPU_LIBRARY_PATH"] {
        if let Some(p) = std::env::var_os(var).filter(|v| !v.is_empty()) {
            return Some(PathBuf::from(p));
        }
    }
    let mut roots: Vec<PathBuf> = vec![
        PathBuf::from("/usr/local/lib"),
        PathBuf::from("/usr/lib"),
        PathBuf::from("/opt/conda/lib"),
    ];
    if let Some(home) = std::env::var_os("HOME") {
        roots.push(Path::new(&home).join(".local/lib"));
    }
    if let Some(venv) = std::env::var_os("VIRTUAL_ENV") {
        roots.insert(0, Path::new(&venv).join("lib"));
    }
    for root in roots {
        let Ok(entries) = std::fs::read_dir(&root) else {
            continue;
        };
        let mut pythons: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("python3"))
            })
            .collect();
        pythons.sort();
        for py in pythons.iter().rev() {
            for sub in ["site-packages", "dist-packages"] {
                let cand = py.join(sub).join("libtpu").join("libtpu.so");
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
    }
    let lib = PathBuf::from("/lib/libtpu.so");
    lib.is_file().then_some(lib)
}

struct PluginInner {
    path: String,
    api: *const PJRT_Api,
    // Keeps the shared object mapped for as long as `api` is used.
    _lib: libloading::Library,
}

// SAFETY: the PJRT API table is immutable after `GetPjrtApi` returns, and the
// C API is documented thread-safe for clients, buffers and executables.
unsafe impl Send for PluginInner {}
unsafe impl Sync for PluginInner {}

/// A loaded PJRT plugin.
#[derive(Clone)]
pub struct Plugin {
    inner: Arc<PluginInner>,
}

/// The table must reach `PJRT_Buffer_ToHostBuffer`, the last entry we call.
const NEEDED_API_BYTES: usize =
    std::mem::offset_of!(PJRT_Api, PJRT_Buffer_ToHostBuffer) + std::mem::size_of::<ApiFn>();

impl Plugin {
    /// `dlopen` the plugin, read its API table through `GetPjrtApi`, check
    /// the major version and table size, and run `PJRT_Plugin_Initialize`.
    pub fn load(path: &Path) -> Result<Self> {
        let path_s = path.display().to_string();
        // SAFETY: loading a shared object runs its initialisers; the PJRT
        // plugins are built to be dlopened this way (jax, torch_xla).
        let lib = unsafe { libloading::Library::new(path) }.map_err(|e| PjrtError::Load {
            path: path_s.clone(),
            msg: e.to_string(),
        })?;
        // SAFETY: `GetPjrtApi` is the plugin entry point the PJRT C API
        // defines: `const PJRT_Api* GetPjrtApi(void)`.
        let api = unsafe {
            let get: libloading::Symbol<unsafe extern "C" fn() -> *const PJRT_Api> =
                lib.get(b"GetPjrtApi\0").map_err(|e| PjrtError::Load {
                    path: path_s.clone(),
                    msg: format!("no GetPjrtApi symbol: {e}"),
                })?;
            get()
        };
        if api.is_null() {
            return Err(PjrtError::Plugin {
                path: path_s,
                msg: "GetPjrtApi returned null".into(),
            });
        }
        // SAFETY: non-null pointer to the plugin's static table.
        let (size, ver) = unsafe { ((*api).struct_size, (*api).pjrt_api_version) };
        if ver.major_version != PJRT_API_MAJOR {
            return Err(PjrtError::Plugin {
                path: path_s,
                msg: format!(
                    "PJRT C API {}.{}, this build speaks {}.{}",
                    ver.major_version, ver.minor_version, PJRT_API_MAJOR, PJRT_API_MINOR
                ),
            });
        }
        if size < NEEDED_API_BYTES {
            return Err(PjrtError::Plugin {
                path: path_s,
                msg: format!("API table of {size} bytes, need {NEEDED_API_BYTES}"),
            });
        }
        let plugin = Self {
            inner: Arc::new(PluginInner {
                path: path_s,
                api,
                _lib: lib,
            }),
        };
        if plugin.api().PJRT_Plugin_Initialize.is_some() {
            let mut a: PJRT_Plugin_Initialize_Args = args();
            plugin.call(
                "PJRT_Plugin_Initialize",
                plugin.api().PJRT_Plugin_Initialize,
                &mut a,
            )?;
        }
        Ok(plugin)
    }

    pub fn path(&self) -> &str {
        &self.inner.path
    }

    /// `(major, minor)` of the C API the plugin was built with.
    pub fn api_version(&self) -> (i32, i32) {
        let v = self.api().pjrt_api_version;
        (v.major_version, v.minor_version)
    }

    fn api(&self) -> &PJRT_Api {
        // SAFETY: checked non-null and large enough in `load`; static in the
        // loaded library, which `inner` keeps mapped.
        unsafe { &*self.inner.api }
    }

    /// Call one API entry with its argument struct; turn a returned
    /// `PJRT_Error` into [`PjrtError::Call`] (and free it).
    fn call<T>(&self, name: &'static str, f: ApiFn, a: &mut T) -> Result<()> {
        let f = f.ok_or_else(|| PjrtError::Usage(format!("plugin has no {name}")))?;
        // SAFETY: `f` is the plugin's implementation of `name`, and `a` is
        // the `#[repr(C)]` argument struct of that entry (ffi.rs, checked
        // against the header's layout).
        let err = unsafe { f(a as *mut T as *mut c_void) };
        if err.is_null() {
            Ok(())
        } else {
            Err(self.take_error(name, err))
        }
    }

    fn take_error(&self, call: &'static str, err: *mut PJRT_Error) -> PjrtError {
        let api = self.api();
        let mut m: PJRT_Error_Message_Args = args();
        m.error = err;
        let mut msg = String::from("(no message)");
        if let Some(f) = api.PJRT_Error_Message {
            // SAFETY: valid error from the plugin; the message stays owned by
            // the error until it is destroyed below.
            unsafe {
                f(&mut m as *mut _ as *mut c_void);
                if !m.message.is_null() {
                    let bytes = std::slice::from_raw_parts(m.message as *const u8, m.message_size);
                    msg = String::from_utf8_lossy(bytes).into_owned();
                }
            }
        }
        let mut code = -1;
        if let Some(f) = api.PJRT_Error_GetCode {
            let mut g: PJRT_Error_GetCode_Args = args();
            g.error = err;
            // SAFETY: as above. A failure to read the code leaves -1 (the
            // returned nested error, if any, is leaked rather than recursing).
            if unsafe { f(&mut g as *mut _ as *mut c_void) }.is_null() {
                code = g.code;
            }
        }
        if let Some(f) = api.PJRT_Error_Destroy {
            let mut d: PJRT_Error_Destroy_Args = args();
            d.error = err;
            // SAFETY: frees the error the plugin allocated; not used after.
            unsafe { f(&mut d as *mut _ as *mut c_void) };
        }
        PjrtError::Call { call, code, msg }
    }

    fn await_event(&self, event: *mut PJRT_Event) -> Result<()> {
        if event.is_null() {
            return Ok(());
        }
        let mut a: PJRT_Event_Await_Args = args();
        a.event = event;
        let r = self.call("PJRT_Event_Await", self.api().PJRT_Event_Await, &mut a);
        let mut d: PJRT_Event_Destroy_Args = args();
        d.event = event;
        let r2 = self.call("PJRT_Event_Destroy", self.api().PJRT_Event_Destroy, &mut d);
        r.and(r2)
    }

    /// Create a client with no options (one host, every local chip).
    pub fn client(&self) -> Result<Client> {
        let mut a: PJRT_Client_Create_Args = args();
        self.call("PJRT_Client_Create", self.api().PJRT_Client_Create, &mut a)?;
        if a.client.is_null() {
            return Err(PjrtError::Usage("PJRT_Client_Create gave no client".into()));
        }
        Ok(Client {
            inner: Arc::new(ClientInner {
                plugin: self.clone(),
                raw: a.client,
            }),
        })
    }
}

struct ClientInner {
    plugin: Plugin,
    raw: *mut PJRT_Client,
}

// SAFETY: PJRT clients are thread-safe (the C++ PjRtClient contract).
unsafe impl Send for ClientInner {}
unsafe impl Sync for ClientInner {}

impl Drop for ClientInner {
    fn drop(&mut self) {
        let mut a: PJRT_Client_Destroy_Args = args();
        a.client = self.raw;
        let _ = self.plugin.call(
            "PJRT_Client_Destroy",
            self.plugin.api().PJRT_Client_Destroy,
            &mut a,
        );
    }
}

/// A PJRT client: one process's view of its chips.
#[derive(Clone)]
pub struct Client {
    inner: Arc<ClientInner>,
}

/// One addressable chip (TPU core / device).
#[derive(Debug, Clone)]
pub struct Device {
    raw: *mut PJRT_Device,
    pub id: i32,
    pub kind: String,
    pub debug: String,
}

// SAFETY: a device handle is owned by its client and valid for its lifetime;
// it is only passed back into the thread-safe C API.
unsafe impl Send for Device {}
unsafe impl Sync for Device {}

fn c_str(p: *const c_char, n: usize) -> String {
    if p.is_null() {
        return String::new();
    }
    // SAFETY: the plugin returned `p` with length `n`, owned by the object it
    // describes, which outlives this copy.
    let b = unsafe { std::slice::from_raw_parts(p as *const u8, n) };
    String::from_utf8_lossy(b).into_owned()
}

fn write_cached_executable(path: &Path, executable: &LoadedExecutable) -> Option<()> {
    let dir = path.parent()?;
    std::fs::create_dir_all(dir).ok()?;
    let bytes = executable.serialize().ok()?;
    let mut file = tempfile::NamedTempFile::new_in(dir).ok()?;
    file.write_all(&bytes).ok()?;
    // Atomic publication lets several workers compile the same shape safely.
    file.persist(path).ok()?;
    Some(())
}

impl Client {
    fn plugin(&self) -> &Plugin {
        &self.inner.plugin
    }

    /// e.g. `tpu` (or `cpu` for the CPU plugin).
    pub fn platform_name(&self) -> Result<String> {
        let mut a: PJRT_Client_String_Args = args();
        a.client = self.inner.raw;
        let p = self.plugin();
        p.call(
            "PJRT_Client_PlatformName",
            p.api().PJRT_Client_PlatformName,
            &mut a,
        )?;
        Ok(c_str(a.value, a.value_size))
    }

    pub fn platform_version(&self) -> Result<String> {
        let mut a: PJRT_Client_String_Args = args();
        a.client = self.inner.raw;
        let p = self.plugin();
        p.call(
            "PJRT_Client_PlatformVersion",
            p.api().PJRT_Client_PlatformVersion,
            &mut a,
        )?;
        Ok(c_str(a.value, a.value_size))
    }

    pub fn devices(&self) -> Result<Vec<Device>> {
        let p = self.plugin();
        let mut a: PJRT_Client_AddressableDevices_Args = args();
        a.client = self.inner.raw;
        p.call(
            "PJRT_Client_AddressableDevices",
            p.api().PJRT_Client_AddressableDevices,
            &mut a,
        )?;
        let raws: Vec<*mut PJRT_Device> = if a.addressable_devices.is_null() {
            Vec::new()
        } else {
            // SAFETY: array of `num_addressable_devices` handles owned by the
            // client.
            unsafe { std::slice::from_raw_parts(a.addressable_devices, a.num_addressable_devices) }
                .to_vec()
        };
        let mut out = Vec::with_capacity(raws.len());
        for raw in raws {
            let mut g: PJRT_Device_GetDescription_Args = args();
            g.device = raw;
            p.call(
                "PJRT_Device_GetDescription",
                p.api().PJRT_Device_GetDescription,
                &mut g,
            )?;
            let mut id: PJRT_DeviceDescription_Id_Args = args();
            id.device_description = g.device_description;
            p.call(
                "PJRT_DeviceDescription_Id",
                p.api().PJRT_DeviceDescription_Id,
                &mut id,
            )?;
            let mut k: PJRT_DeviceDescription_String_Args = args();
            k.device_description = g.device_description;
            p.call(
                "PJRT_DeviceDescription_Kind",
                p.api().PJRT_DeviceDescription_Kind,
                &mut k,
            )?;
            let mut d: PJRT_DeviceDescription_String_Args = args();
            d.device_description = g.device_description;
            p.call(
                "PJRT_DeviceDescription_DebugString",
                p.api().PJRT_DeviceDescription_DebugString,
                &mut d,
            )?;
            out.push(Device {
                raw,
                id: id.id,
                kind: c_str(k.value, k.value_size),
                debug: c_str(d.value, d.value_size),
            });
        }
        Ok(out)
    }

    /// Compile a StableHLO module (MLIR text) for one device with
    /// `compile_options` (a serialized `xla.CompileOptionsProto`; see
    /// [`crate::compile_options`]).
    pub fn compile(&self, mlir: &str, compile_options: &[u8]) -> Result<Executable> {
        let cache_path = self.compile_cache_path(mlir, compile_options);
        if let Some(executable) = cache_path
            .as_ref()
            .and_then(|path| std::fs::read(path).ok())
            .and_then(|bytes| self.deserialize(&bytes).ok())
        {
            return Ok(executable);
        }
        let p = self.plugin();
        // NUL-terminated for plugins that read the code as a C string;
        // `code_size` excludes the terminator.
        let mut code = Vec::with_capacity(mlir.len() + 1);
        code.extend_from_slice(mlir.as_bytes());
        code.push(0);
        let format = b"mlir";
        let mut prog: PJRT_Program = args();
        prog.code = code.as_mut_ptr() as *mut c_char;
        prog.code_size = mlir.len();
        prog.format = format.as_ptr() as *const c_char;
        prog.format_size = format.len();
        let mut a: PJRT_Client_Compile_Args = args();
        a.client = self.inner.raw;
        a.program = &prog;
        a.compile_options = compile_options.as_ptr() as *const c_char;
        a.compile_options_size = compile_options.len();
        p.call("PJRT_Client_Compile", p.api().PJRT_Client_Compile, &mut a)?;
        let executable = self.adopt_executable(a.executable)?;
        if let Some(path) = cache_path {
            let _ = write_cached_executable(&path, &executable.loaded);
        }
        Ok(executable)
    }

    fn compile_cache_path(&self, mlir: &str, options: &[u8]) -> Option<PathBuf> {
        let dir = std::env::var_os("FASTVIDEO_PJRT_CACHE_DIR").filter(|s| !s.is_empty())?;
        // Callers namespace the directory by the deployed plugin build and slice
        // configuration. Platform metadata and compiler flags add compatibility checks.
        let mut key = Sha256::new();
        let mut add = |part: &[u8]| {
            key.update((part.len() as u64).to_le_bytes());
            key.update(part);
        };
        add(b"fastvideo-pjrt-cache-v1");
        let (major, minor) = self.plugin().api_version();
        add(&major.to_le_bytes());
        add(&minor.to_le_bytes());
        add(self.platform_name().ok()?.as_bytes());
        add(self.platform_version().ok()?.as_bytes());
        for device in self.devices().ok()? {
            add(device.kind.as_bytes());
        }
        for var in ["LIBTPU_INIT_ARGS", "XLA_FLAGS"] {
            add(std::env::var_os(var).unwrap_or_default().as_encoded_bytes());
        }
        add(options);
        add(mlir.as_bytes());
        Some(PathBuf::from(dir).join(format!("{:x}.pjrt", key.finalize())))
    }

    fn deserialize(&self, bytes: &[u8]) -> Result<Executable> {
        let p = self.plugin();
        let mut a: PJRT_Executable_DeserializeAndLoad_Args = args();
        a.client = self.inner.raw;
        a.serialized_executable = bytes.as_ptr().cast();
        a.serialized_executable_size = bytes.len();
        p.call(
            "PJRT_Executable_DeserializeAndLoad",
            p.api().PJRT_Executable_DeserializeAndLoad,
            &mut a,
        )?;
        self.adopt_executable(a.loaded_executable)
    }

    fn adopt_executable(&self, raw: *mut PJRT_LoadedExecutable) -> Result<Executable> {
        if raw.is_null() {
            return Err(PjrtError::Usage("plugin returned no executable".into()));
        }
        let loaded = LoadedExecutable {
            client: self.clone(),
            raw,
        };
        let num_outputs = loaded.num_outputs()?;
        Ok(Executable {
            loaded,
            num_outputs,
        })
    }

    fn buffer_from_host(
        &self,
        data: *const c_void,
        type_: i32,
        dims: &[i64],
        device: &Device,
    ) -> Result<Buffer> {
        let p = self.plugin();
        let mut a: PJRT_Client_BufferFromHostBuffer_Args = args();
        a.client = self.inner.raw;
        a.data = data;
        a.type_ = type_;
        a.dims = dims.as_ptr();
        a.num_dims = dims.len();
        a.host_buffer_semantics = PJRT_HostBufferSemantics_kImmutableOnlyDuringCall;
        a.device = device.raw;
        p.call(
            "PJRT_Client_BufferFromHostBuffer",
            p.api().PJRT_Client_BufferFromHostBuffer,
            &mut a,
        )?;
        let buf = Buffer {
            client: self.clone(),
            raw: a.buffer,
        };
        p.await_event(a.done_with_host_buffer)?;
        if buf.raw.is_null() {
            return Err(PjrtError::Usage(
                "BufferFromHostBuffer gave no buffer".into(),
            ));
        }
        Ok(buf)
    }

    /// Upload f32 data of shape `dims` to `device`.
    pub fn upload_f32(&self, data: &[f32], dims: &[i64], device: &Device) -> Result<Buffer> {
        check_len(data.len(), dims)?;
        self.buffer_from_host(
            data.as_ptr() as *const c_void,
            PJRT_Buffer_Type_F32,
            dims,
            device,
        )
    }

    /// Upload bf16 bit patterns of shape `dims` to `device`.
    pub fn upload_bf16(&self, data: &[u16], dims: &[i64], device: &Device) -> Result<Buffer> {
        check_len(data.len(), dims)?;
        self.buffer_from_host(
            data.as_ptr() as *const c_void,
            PJRT_Buffer_Type_BF16,
            dims,
            device,
        )
    }

    /// Upload i32 data of shape `dims` to `device`.
    pub fn upload_i32(&self, data: &[i32], dims: &[i64], device: &Device) -> Result<Buffer> {
        check_len(data.len(), dims)?;
        self.buffer_from_host(
            data.as_ptr() as *const c_void,
            PJRT_Buffer_Type_S32,
            dims,
            device,
        )
    }
}

fn check_len(n: usize, dims: &[i64]) -> Result<()> {
    let want: i64 = dims.iter().product();
    if dims.iter().any(|&d| d < 0) || want as usize != n {
        return Err(PjrtError::Usage(format!(
            "host buffer of {n} elements for dims {dims:?}"
        )));
    }
    Ok(())
}

struct LoadedExecutable {
    client: Client,
    raw: *mut PJRT_LoadedExecutable,
}

// SAFETY: PJRT executables are thread-safe to execute.
unsafe impl Send for LoadedExecutable {}
unsafe impl Sync for LoadedExecutable {}

impl LoadedExecutable {
    fn serialize(&self) -> Result<Vec<u8>> {
        let p = self.client.plugin();
        let mut get: PJRT_LoadedExecutable_GetExecutable_Args = args();
        get.loaded_executable = self.raw;
        p.call(
            "PJRT_LoadedExecutable_GetExecutable",
            p.api().PJRT_LoadedExecutable_GetExecutable,
            &mut get,
        )?;
        let mut a: PJRT_Executable_Serialize_Args = args();
        a.executable = get.executable;
        let result = p.call(
            "PJRT_Executable_Serialize",
            p.api().PJRT_Executable_Serialize,
            &mut a,
        );
        let bytes = result.and_then(|()| {
            let free = a.serialized_executable_deleter.ok_or_else(|| {
                PjrtError::Usage("plugin returned no serialized executable deleter".into())
            })?;
            // SAFETY: the plugin owns this byte slice until its deleter runs.
            let bytes = unsafe {
                let bytes = if a.serialized_bytes.is_null() || a.serialized_bytes_size == 0 {
                    None
                } else {
                    Some(
                        std::slice::from_raw_parts(
                            a.serialized_bytes.cast::<u8>(),
                            a.serialized_bytes_size,
                        )
                        .to_vec(),
                    )
                };
                free(a.serialized_executable);
                bytes
            };
            bytes.ok_or_else(|| PjrtError::Usage("plugin returned no serialized executable".into()))
        });
        let mut destroy: PJRT_Executable_Destroy_Args = args();
        destroy.executable = get.executable;
        let destroyed = p.call(
            "PJRT_Executable_Destroy",
            p.api().PJRT_Executable_Destroy,
            &mut destroy,
        );
        bytes.and_then(|bytes| destroyed.map(|()| bytes))
    }

    fn num_outputs(&self) -> Result<usize> {
        let p = self.client.plugin();
        let mut g: PJRT_LoadedExecutable_GetExecutable_Args = args();
        g.loaded_executable = self.raw;
        p.call(
            "PJRT_LoadedExecutable_GetExecutable",
            p.api().PJRT_LoadedExecutable_GetExecutable,
            &mut g,
        )?;
        let mut n: PJRT_Executable_NumOutputs_Args = args();
        n.executable = g.executable;
        let r = p.call(
            "PJRT_Executable_NumOutputs",
            p.api().PJRT_Executable_NumOutputs,
            &mut n,
        );
        // GetExecutable hands out a reference the caller must destroy.
        let mut d: PJRT_Executable_Destroy_Args = args();
        d.executable = g.executable;
        let r2 = p.call(
            "PJRT_Executable_Destroy",
            p.api().PJRT_Executable_Destroy,
            &mut d,
        );
        r.and(r2)?;
        Ok(n.num_outputs)
    }
}

impl Drop for LoadedExecutable {
    fn drop(&mut self) {
        let p = self.client.plugin();
        let mut a: PJRT_LoadedExecutable_Destroy_Args = args();
        a.executable = self.raw;
        let _ = p.call(
            "PJRT_LoadedExecutable_Destroy",
            p.api().PJRT_LoadedExecutable_Destroy,
            &mut a,
        );
    }
}

/// A compiled program.
pub struct Executable {
    loaded: LoadedExecutable,
    num_outputs: usize,
}

impl Executable {
    pub fn num_outputs(&self) -> usize {
        self.num_outputs
    }

    /// Run with `inputs` in parameter order on the device chosen at compile
    /// time (the default assignment: the first addressable device, where the
    /// inputs must live); waits for the device and returns the outputs (still
    /// on the device). The inputs are not donated. `execute_device` stays
    /// null: the header says setting it "may not be supported on all
    /// platforms or executables".
    pub fn execute(&self, inputs: &[&Buffer]) -> Result<Vec<Buffer>> {
        let client = &self.loaded.client;
        let p = client.plugin();
        let arg_list: Vec<*mut PJRT_Buffer> = inputs.iter().map(|b| b.raw).collect();
        let arg_lists: [*const *mut PJRT_Buffer; 1] = [arg_list.as_ptr()];
        let mut out_list: Vec<*mut PJRT_Buffer> = vec![ptr::null_mut(); self.num_outputs];
        let out_lists: [*mut *mut PJRT_Buffer; 1] = [out_list.as_mut_ptr()];
        let mut done: [*mut PJRT_Event; 1] = [ptr::null_mut()];
        let mut opts: PJRT_ExecuteOptions = args();
        let mut a: PJRT_LoadedExecutable_Execute_Args = args();
        a.executable = self.loaded.raw;
        a.options = &mut opts;
        a.argument_lists = arg_lists.as_ptr();
        a.num_devices = 1;
        a.num_args = arg_list.len();
        a.output_lists = out_lists.as_ptr();
        a.device_complete_events = done.as_mut_ptr();
        p.call(
            "PJRT_LoadedExecutable_Execute",
            p.api().PJRT_LoadedExecutable_Execute,
            &mut a,
        )?;
        let outs: Vec<Buffer> = out_list
            .into_iter()
            .map(|raw| Buffer {
                client: client.clone(),
                raw,
            })
            .collect();
        p.await_event(done[0])?;
        if outs.iter().any(|b| b.raw.is_null()) {
            return Err(PjrtError::Usage("execute returned a null output".into()));
        }
        Ok(outs)
    }
}

/// A device buffer.
pub struct Buffer {
    client: Client,
    raw: *mut PJRT_Buffer,
}

// SAFETY: PJRT buffers are thread-safe handles.
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Drop for Buffer {
    fn drop(&mut self) {
        if self.raw.is_null() {
            return;
        }
        let p = self.client.plugin();
        let mut a: PJRT_Buffer_Destroy_Args = args();
        a.buffer = self.raw;
        let _ = p.call("PJRT_Buffer_Destroy", p.api().PJRT_Buffer_Destroy, &mut a);
    }
}

impl Buffer {
    pub fn dims(&self) -> Result<Vec<i64>> {
        let p = self.client.plugin();
        let mut a: PJRT_Buffer_Dimensions_Args = args();
        a.buffer = self.raw;
        p.call(
            "PJRT_Buffer_Dimensions",
            p.api().PJRT_Buffer_Dimensions,
            &mut a,
        )?;
        if a.dims.is_null() {
            return Ok(Vec::new());
        }
        // SAFETY: `num_dims` values owned by the buffer.
        Ok(unsafe { std::slice::from_raw_parts(a.dims, a.num_dims) }.to_vec())
    }

    fn element_type(&self) -> Result<i32> {
        let p = self.client.plugin();
        let mut a: PJRT_Buffer_ElementType_Args = args();
        a.buffer = self.raw;
        p.call(
            "PJRT_Buffer_ElementType",
            p.api().PJRT_Buffer_ElementType,
            &mut a,
        )?;
        Ok(a.type_)
    }

    /// Copy an f32 buffer to the host (row-major).
    pub fn to_host_f32(&self) -> Result<Vec<f32>> {
        let n = self.host_len(PJRT_Buffer_Type_F32, "to_host_f32")?;
        let mut out = vec![0f32; n];
        self.to_host_raw(out.as_mut_ptr() as *mut c_void, n * 4)?;
        Ok(out)
    }

    /// Copy a u8 buffer to the host (row-major).
    pub fn to_host_u8(&self) -> Result<Vec<u8>> {
        let n = self.host_len(PJRT_Buffer_Type_U8, "to_host_u8")?;
        let mut out = vec![0u8; n];
        self.to_host_raw(out.as_mut_ptr() as *mut c_void, n)?;
        Ok(out)
    }

    fn host_len(&self, want: i32, what: &str) -> Result<usize> {
        let t = self.element_type()?;
        if t != want {
            return Err(PjrtError::Usage(format!(
                "{what} on a buffer of PJRT type {t}"
            )));
        }
        Ok(self.dims()?.iter().product::<i64>() as usize)
    }

    /// `PJRT_Buffer_ToHostBuffer` into `dst` (`size` bytes), dense row-major
    /// on the host whatever the device layout.
    fn to_host_raw(&self, dst: *mut c_void, size: usize) -> Result<()> {
        let dims = self.dims()?;
        let p = self.client.plugin();
        let minor_to_major: Vec<i64> = (0..dims.len() as i64).rev().collect();
        let mut tiled: PJRT_Buffer_MemoryLayout_Tiled = args();
        tiled.minor_to_major = minor_to_major.as_ptr();
        tiled.minor_to_major_size = minor_to_major.len();
        let mut layout: PJRT_Buffer_MemoryLayout = args();
        layout.u = PJRT_Buffer_MemoryLayout_Union { tiled };
        layout.type_ = PJRT_Buffer_MemoryLayout_Type_Tiled;
        let mut a: PJRT_Buffer_ToHostBuffer_Args = args();
        a.src = self.raw;
        a.host_layout = &mut layout;
        a.dst = dst;
        a.dst_size = size;
        p.call(
            "PJRT_Buffer_ToHostBuffer",
            p.api().PJRT_Buffer_ToHostBuffer,
            &mut a,
        )?;
        p.await_event(a.event)?;
        Ok(())
    }
}
