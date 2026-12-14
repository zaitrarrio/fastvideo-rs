//! The part of the PJRT C API (`xla/pjrt/c/pjrt_c_api.h`) this crate calls.
//!
//! Transcribed from openxla/xla `main` at `PJRT_API_MAJOR 0`,
//! `PJRT_API_MINOR 120` (fetched 2026-12-12). The C API is versioned by
//! `struct_size`: every argument struct starts with its size and an extension
//! chain, new fields are only appended, and a plugin built against an older
//! header reads the prefix it knows. We pass the sizes of the structs as
//! declared here (the current header), which a plugin accepts when they are at
//! least what it expects.
//!
//! `PJRT_Api` is a table of function pointers; only the prefix up to the
//! buffer functions is declared (every field is one pointer wide, so the
//! offsets of the prefix do not depend on the rest). The layout tests at the
//! end hold every offset and size to the numbers `gcc` printed for the real
//! header (`offsetof` / `sizeof` on x86_64 Linux).

#![allow(
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    dead_code
)]

use std::ffi::{c_char, c_int, c_void};

pub const PJRT_API_MAJOR: c_int = 0;
pub const PJRT_API_MINOR: c_int = 120;

/// Opaque handles.
#[repr(C)]
pub struct PJRT_Error {
    _p: [u8; 0],
}
#[repr(C)]
pub struct PJRT_Client {
    _p: [u8; 0],
}
#[repr(C)]
pub struct PJRT_Device {
    _p: [u8; 0],
}
#[repr(C)]
pub struct PJRT_DeviceDescription {
    _p: [u8; 0],
}
#[repr(C)]
pub struct PJRT_Event {
    _p: [u8; 0],
}
#[repr(C)]
pub struct PJRT_Executable {
    _p: [u8; 0],
}
#[repr(C)]
pub struct PJRT_LoadedExecutable {
    _p: [u8; 0],
}
#[repr(C)]
pub struct PJRT_Buffer {
    _p: [u8; 0],
}

/// `PJRT_Extension_Base*`: always null here (no extensions are used).
pub type ExtPtr = *mut c_void;

/// Every API entry takes one argument struct and returns a `PJRT_Error*`
/// (null on success), except `PJRT_Error_Destroy` / `PJRT_Error_Message`.
pub type ApiFn = Option<unsafe extern "C" fn(args: *mut c_void) -> *mut PJRT_Error>;
pub type VoidFn = Option<unsafe extern "C" fn(args: *mut c_void)>;

// PJRT_Buffer_Type (enum order of the header).
pub const PJRT_Buffer_Type_S32: c_int = 4;
pub const PJRT_Buffer_Type_U8: c_int = 6;
pub const PJRT_Buffer_Type_F32: c_int = 11;
pub const PJRT_Buffer_Type_BF16: c_int = 13;

// PJRT_HostBufferSemantics.
pub const PJRT_HostBufferSemantics_kImmutableOnlyDuringCall: c_int = 0;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Api_Version {
    pub struct_size: usize,
    pub extension_start: ExtPtr,
    pub major_version: c_int,
    pub minor_version: c_int,
}

/// The prefix of `PJRT_Api` up to `PJRT_Buffer_ToHostBuffer`.
#[repr(C)]
pub struct PJRT_Api {
    pub struct_size: usize,
    pub extension_start: ExtPtr,
    pub pjrt_api_version: PJRT_Api_Version,

    pub PJRT_Error_Destroy: VoidFn,
    pub PJRT_Error_Message: VoidFn,
    pub PJRT_Error_GetCode: ApiFn,

    pub PJRT_Plugin_Initialize: ApiFn,
    pub PJRT_Plugin_Attributes: ApiFn,

    pub PJRT_Event_Destroy: ApiFn,
    pub PJRT_Event_IsReady: ApiFn,
    pub PJRT_Event_Error: ApiFn,
    pub PJRT_Event_Await: ApiFn,
    pub PJRT_Event_OnReady: ApiFn,

    pub PJRT_Client_Create: ApiFn,
    pub PJRT_Client_Destroy: ApiFn,
    pub PJRT_Client_PlatformName: ApiFn,
    pub PJRT_Client_ProcessIndex: ApiFn,
    pub PJRT_Client_PlatformVersion: ApiFn,
    pub PJRT_Client_Devices: ApiFn,
    pub PJRT_Client_AddressableDevices: ApiFn,
    pub PJRT_Client_LookupDevice: ApiFn,
    pub PJRT_Client_LookupAddressableDevice: ApiFn,
    pub PJRT_Client_AddressableMemories: ApiFn,
    pub PJRT_Client_Compile: ApiFn,
    pub PJRT_Client_DefaultDeviceAssignment: ApiFn,
    pub PJRT_Client_BufferFromHostBuffer: ApiFn,

    pub PJRT_DeviceDescription_Id: ApiFn,
    pub PJRT_DeviceDescription_ProcessIndex: ApiFn,
    pub PJRT_DeviceDescription_Attributes: ApiFn,
    pub PJRT_DeviceDescription_Kind: ApiFn,
    pub PJRT_DeviceDescription_DebugString: ApiFn,
    pub PJRT_DeviceDescription_ToString: ApiFn,

    pub PJRT_Device_GetDescription: ApiFn,
    pub PJRT_Device_IsAddressable: ApiFn,
    pub PJRT_Device_LocalHardwareId: ApiFn,
    pub PJRT_Device_AddressableMemories: ApiFn,
    pub PJRT_Device_DefaultMemory: ApiFn,
    pub PJRT_Device_MemoryStats: ApiFn,

    pub PJRT_Memory_Id: ApiFn,
    pub PJRT_Memory_Kind: ApiFn,
    pub PJRT_Memory_DebugString: ApiFn,
    pub PJRT_Memory_ToString: ApiFn,
    pub PJRT_Memory_AddressableByDevices: ApiFn,

    pub PJRT_Executable_Destroy: ApiFn,
    pub PJRT_Executable_Name: ApiFn,
    pub PJRT_Executable_NumReplicas: ApiFn,
    pub PJRT_Executable_NumPartitions: ApiFn,
    pub PJRT_Executable_NumOutputs: ApiFn,
    pub PJRT_Executable_SizeOfGeneratedCodeInBytes: ApiFn,
    pub PJRT_Executable_GetCostAnalysis: ApiFn,
    pub PJRT_Executable_OutputMemoryKinds: ApiFn,
    pub PJRT_Executable_OptimizedProgram: ApiFn,
    pub PJRT_Executable_Serialize: ApiFn,

    pub PJRT_LoadedExecutable_Destroy: ApiFn,
    pub PJRT_LoadedExecutable_GetExecutable: ApiFn,
    pub PJRT_LoadedExecutable_AddressableDevices: ApiFn,
    pub PJRT_LoadedExecutable_Delete: ApiFn,
    pub PJRT_LoadedExecutable_IsDeleted: ApiFn,
    pub PJRT_LoadedExecutable_Execute: ApiFn,
    pub PJRT_Executable_DeserializeAndLoad: ApiFn,
    pub PJRT_LoadedExecutable_Fingerprint: ApiFn,

    pub PJRT_Buffer_Destroy: ApiFn,
    pub PJRT_Buffer_ElementType: ApiFn,
    pub PJRT_Buffer_Dimensions: ApiFn,
    pub PJRT_Buffer_UnpaddedDimensions: ApiFn,
    pub PJRT_Buffer_DynamicDimensionIndices: ApiFn,
    pub PJRT_Buffer_GetMemoryLayout: ApiFn,
    pub PJRT_Buffer_OnDeviceSizeInBytes: ApiFn,
    pub PJRT_Buffer_Device: ApiFn,
    pub PJRT_Buffer_Memory: ApiFn,
    pub PJRT_Buffer_Delete: ApiFn,
    pub PJRT_Buffer_IsDeleted: ApiFn,
    pub PJRT_Buffer_CopyToDevice: ApiFn,
    pub PJRT_Buffer_ToHostBuffer: ApiFn,
}

#[repr(C)]
pub struct PJRT_Error_Destroy_Args {
    pub struct_size: usize,
    pub extension_start: ExtPtr,
    pub error: *mut PJRT_Error,
}

#[repr(C)]
pub struct PJRT_Error_Message_Args {
    pub struct_size: usize,
    pub extension_start: ExtPtr,
    pub error: *const PJRT_Error,
    pub message: *const c_char,
    pub message_size: usize,
}

#[repr(C)]
pub struct PJRT_Error_GetCode_Args {
    pub struct_size: usize,
    pub extension_start: ExtPtr,
    pub error: *const PJRT_Error,
    pub code: c_int,
}

#[repr(C)]
pub struct PJRT_Plugin_Initialize_Args {
    pub struct_size: usize,
    pub extension_start: ExtPtr,
}

#[repr(C)]
pub struct PJRT_Event_Destroy_Args {
    pub struct_size: usize,
    pub extension_start: ExtPtr,
    pub event: *mut PJRT_Event,
}

#[repr(C)]
pub struct PJRT_Event_Await_Args {
    pub struct_size: usize,
    pub extension_start: ExtPtr,
    pub event: *mut PJRT_Event,
}

/// `PJRT_NamedValue` (the value union is 8 bytes: a pointer, an `int64_t`, a
/// `float` or a `bool`).
#[repr(C)]
pub struct PJRT_NamedValue {
    pub struct_size: usize,
    pub extension_start: ExtPtr,
    pub name: *const c_char,
    pub name_size: usize,
    pub type_: c_int,
    pub value: u64,
    pub value_size: usize,
}

#[repr(C)]
pub struct PJRT_Client_Create_Args {
    pub struct_size: usize,
    pub extension_start: ExtPtr,
    pub create_options: *const PJRT_NamedValue,
    pub num_options: usize,
    pub kv_get_callback: *mut c_void,
    pub kv_get_user_arg: *mut c_void,
    pub kv_put_callback: *mut c_void,
    pub kv_put_user_arg: *mut c_void,
    pub client: *mut PJRT_Client,
    pub kv_try_get_callback: *mut c_void,
    pub kv_try_get_user_arg: *mut c_void,
}

#[repr(C)]
pub struct PJRT_Client_Destroy_Args {
    pub struct_size: usize,
    pub extension_start: ExtPtr,
    pub client: *mut PJRT_Client,
}

/// `PJRT_Client_PlatformName_Args` and `PJRT_Client_PlatformVersion_Args`
/// share this layout.
#[repr(C)]
pub struct PJRT_Client_String_Args {
    pub struct_size: usize,
    pub extension_start: ExtPtr,
    pub client: *mut PJRT_Client,
    pub value: *const c_char,
    pub value_size: usize,
}

#[repr(C)]
pub struct PJRT_Client_AddressableDevices_Args {
    pub struct_size: usize,
    pub extension_start: ExtPtr,
    pub client: *mut PJRT_Client,
    pub addressable_devices: *const *mut PJRT_Device,
    pub num_addressable_devices: usize,
}

#[repr(C)]
pub struct PJRT_Program {
    pub struct_size: usize,
    pub extension_start: ExtPtr,
    pub code: *mut c_char,
    pub code_size: usize,
    pub format: *const c_char,
    pub format_size: usize,
}

#[repr(C)]
pub struct PJRT_Client_Compile_Args {
    pub struct_size: usize,
    pub extension_start: ExtPtr,
    pub client: *mut PJRT_Client,
    pub program: *const PJRT_Program,
    pub compile_options: *const c_char,
    pub compile_options_size: usize,
    pub executable: *mut PJRT_LoadedExecutable,
}

#[repr(C)]
pub struct PJRT_Client_BufferFromHostBuffer_Args {
    pub struct_size: usize,
    pub extension_start: ExtPtr,
    pub client: *mut PJRT_Client,
    pub data: *const c_void,
    pub type_: c_int,
    pub dims: *const i64,
    pub num_dims: usize,
    pub byte_strides: *const i64,
    pub num_byte_strides: usize,
    pub host_buffer_semantics: c_int,
    pub device: *mut PJRT_Device,
    pub memory: *mut c_void,
    pub device_layout: *mut c_void,
    pub done_with_host_buffer: *mut PJRT_Event,
    pub buffer: *mut PJRT_Buffer,
}

#[repr(C)]
pub struct PJRT_DeviceDescription_Id_Args {
    pub struct_size: usize,
    pub extension_start: ExtPtr,
    pub device_description: *mut PJRT_DeviceDescription,
    pub id: c_int,
}

/// `PJRT_DeviceDescription_Kind_Args` and `…_DebugString_Args`.
#[repr(C)]
pub struct PJRT_DeviceDescription_String_Args {
    pub struct_size: usize,
    pub extension_start: ExtPtr,
    pub device_description: *mut PJRT_DeviceDescription,
    pub value: *const c_char,
    pub value_size: usize,
}

#[repr(C)]
pub struct PJRT_Device_GetDescription_Args {
    pub struct_size: usize,
    pub extension_start: ExtPtr,
    pub device: *mut PJRT_Device,
    pub device_description: *mut PJRT_DeviceDescription,
}

#[repr(C)]
pub struct PJRT_Executable_Serialize_Args {
    pub struct_size: usize,
    pub extension_start: ExtPtr,
    pub executable: *const PJRT_Executable,
    pub serialized_bytes: *const c_char,
    pub serialized_bytes_size: usize,
    pub serialized_executable: *mut c_void,
    pub serialized_executable_deleter: Option<unsafe extern "C" fn(*mut c_void)>,
}

#[repr(C)]
pub struct PJRT_Executable_DeserializeAndLoad_Args {
    pub struct_size: usize,
    pub extension_start: ExtPtr,
    pub client: *mut PJRT_Client,
    pub serialized_executable: *const c_char,
    pub serialized_executable_size: usize,
    pub loaded_executable: *mut PJRT_LoadedExecutable,
    pub overridden_serialized_compile_options: *const c_char,
    pub overridden_serialized_compile_options_size: usize,
    pub load_options: *mut c_void,
}

#[repr(C)]
pub struct PJRT_Executable_Destroy_Args {
    pub struct_size: usize,
    pub extension_start: ExtPtr,
    pub executable: *mut PJRT_Executable,
}

#[repr(C)]
pub struct PJRT_Executable_NumOutputs_Args {
    pub struct_size: usize,
    pub extension_start: ExtPtr,
    pub executable: *mut PJRT_Executable,
    pub num_outputs: usize,
}

#[repr(C)]
pub struct PJRT_LoadedExecutable_Destroy_Args {
    pub struct_size: usize,
    pub extension_start: ExtPtr,
    pub executable: *mut PJRT_LoadedExecutable,
}

#[repr(C)]
pub struct PJRT_LoadedExecutable_GetExecutable_Args {
    pub struct_size: usize,
    pub extension_start: ExtPtr,
    pub loaded_executable: *mut PJRT_LoadedExecutable,
    pub executable: *mut PJRT_Executable,
}

#[repr(C)]
pub struct PJRT_ExecuteOptions {
    pub struct_size: usize,
    pub extension_start: ExtPtr,
    pub send_callbacks: *mut c_void,
    pub recv_callbacks: *mut c_void,
    pub num_send_ops: usize,
    pub num_recv_ops: usize,
    pub launch_id: c_int,
    pub non_donatable_input_indices: *const i64,
    pub num_non_donatable_input_indices: usize,
    pub context: *mut c_void,
    pub call_location: *const c_char,
    pub num_tasks: usize,
    pub task_ids: *mut c_int,
    pub incarnation_ids: *mut i64,
    pub multi_slice_config: *mut c_void,
    pub use_major_to_minor_data_layout_for_callbacks: bool,
    pub hlo_output_callbacks: *mut c_void,
    pub num_hlo_output_callbacks: usize,
    pub custom_options: *const PJRT_NamedValue,
    pub num_custom_options: usize,
}

#[repr(C)]
pub struct PJRT_LoadedExecutable_Execute_Args {
    pub struct_size: usize,
    pub extension_start: ExtPtr,
    pub executable: *mut PJRT_LoadedExecutable,
    pub options: *mut PJRT_ExecuteOptions,
    pub argument_lists: *const *const *mut PJRT_Buffer,
    pub num_devices: usize,
    pub num_args: usize,
    pub output_lists: *const *mut *mut PJRT_Buffer,
    pub device_complete_events: *mut *mut PJRT_Event,
    pub execute_device: *mut PJRT_Device,
}

#[repr(C)]
pub struct PJRT_Buffer_Destroy_Args {
    pub struct_size: usize,
    pub extension_start: ExtPtr,
    pub buffer: *mut PJRT_Buffer,
}

#[repr(C)]
pub struct PJRT_Buffer_ElementType_Args {
    pub struct_size: usize,
    pub extension_start: ExtPtr,
    pub buffer: *mut PJRT_Buffer,
    pub type_: c_int,
}

#[repr(C)]
pub struct PJRT_Buffer_Dimensions_Args {
    pub struct_size: usize,
    pub extension_start: ExtPtr,
    pub buffer: *mut PJRT_Buffer,
    pub dims: *const i64,
    pub num_dims: usize,
}

#[repr(C)]
pub struct PJRT_Buffer_ToHostBuffer_Args {
    pub struct_size: usize,
    pub extension_start: ExtPtr,
    pub src: *mut PJRT_Buffer,
    /// Null means the source buffer's own (device) layout, which a TPU may
    /// pick column-major for a transposed result: always pass one.
    pub host_layout: *mut PJRT_Buffer_MemoryLayout,
    pub dst: *mut c_void,
    pub dst_size: usize,
    pub event: *mut PJRT_Event,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PJRT_Buffer_MemoryLayout_Tiled {
    pub struct_size: usize,
    pub extension_start: ExtPtr,
    pub minor_to_major: *const i64,
    pub minor_to_major_size: usize,
    pub tile_dims: *const i64,
    pub tile_dim_sizes: *const usize,
    pub num_tiles: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PJRT_Buffer_MemoryLayout_Strides {
    pub struct_size: usize,
    pub extension_start: ExtPtr,
    pub byte_strides: *const i64,
    pub num_byte_strides: usize,
}

#[repr(C)]
pub union PJRT_Buffer_MemoryLayout_Union {
    pub tiled: PJRT_Buffer_MemoryLayout_Tiled,
    pub strides: PJRT_Buffer_MemoryLayout_Strides,
}

pub const PJRT_Buffer_MemoryLayout_Type_Tiled: i32 = 0;

#[repr(C)]
pub struct PJRT_Buffer_MemoryLayout {
    pub struct_size: usize,
    pub extension_start: ExtPtr,
    pub u: PJRT_Buffer_MemoryLayout_Union,
    pub type_: i32,
}

/// A zeroed argument struct with its `struct_size` set. Every argument struct
/// here is plain data whose all-zero bit pattern is valid (null pointers,
/// zero counts, `None` function pointers, `false`).
pub fn args<T>() -> T {
    // SAFETY: only used with the `#[repr(C)]` structs above, all of whose
    // fields are integers, raw pointers, `bool` or `Option<fn>`, for which
    // zero is a valid value.
    let mut v: T = unsafe { std::mem::zeroed() };
    // SAFETY: every struct above starts with `size_t struct_size`.
    unsafe { *(&mut v as *mut T as *mut usize) = std::mem::size_of::<T>() };
    v
}

#[cfg(all(test, target_arch = "x86_64", target_os = "linux"))]
mod layout {
    use super::*;
    use std::mem::{offset_of, size_of};

    /// From gcc on the real header (minor 120).
    #[test]
    fn memory_layout_matches_the_header() {
        assert_eq!(offset_of!(PJRT_Buffer_MemoryLayout, u), 16);
        assert_eq!(offset_of!(PJRT_Buffer_MemoryLayout, type_), 72);
        assert_eq!(size_of::<PJRT_Buffer_MemoryLayout_Tiled>(), 56);
        assert_eq!(offset_of!(PJRT_Buffer_ToHostBuffer_Args, host_layout), 24);
    }

    /// `offsetof(PJRT_Api, f)` from gcc on the real header (minor 120).
    #[test]
    fn api_table_offsets_match_the_header() {
        let cases = [
            (offset_of!(PJRT_Api, PJRT_Error_Destroy), 40),
            (offset_of!(PJRT_Api, PJRT_Error_Message), 48),
            (offset_of!(PJRT_Api, PJRT_Error_GetCode), 56),
            (offset_of!(PJRT_Api, PJRT_Plugin_Initialize), 64),
            (offset_of!(PJRT_Api, PJRT_Event_Destroy), 80),
            (offset_of!(PJRT_Api, PJRT_Event_Await), 104),
            (offset_of!(PJRT_Api, PJRT_Client_Create), 120),
            (offset_of!(PJRT_Api, PJRT_Client_Destroy), 128),
            (offset_of!(PJRT_Api, PJRT_Client_PlatformName), 136),
            (offset_of!(PJRT_Api, PJRT_Client_PlatformVersion), 152),
            (offset_of!(PJRT_Api, PJRT_Client_AddressableDevices), 168),
            (offset_of!(PJRT_Api, PJRT_Client_Compile), 200),
            (offset_of!(PJRT_Api, PJRT_Client_BufferFromHostBuffer), 216),
            (offset_of!(PJRT_Api, PJRT_DeviceDescription_Id), 224),
            (offset_of!(PJRT_Api, PJRT_DeviceDescription_Kind), 248),
            (
                offset_of!(PJRT_Api, PJRT_DeviceDescription_DebugString),
                256,
            ),
            (offset_of!(PJRT_Api, PJRT_Device_GetDescription), 272),
            (offset_of!(PJRT_Api, PJRT_Executable_Destroy), 360),
            (offset_of!(PJRT_Api, PJRT_Executable_NumOutputs), 392),
            (offset_of!(PJRT_Api, PJRT_Executable_Serialize), 432),
            (offset_of!(PJRT_Api, PJRT_LoadedExecutable_Destroy), 440),
            (
                offset_of!(PJRT_Api, PJRT_LoadedExecutable_GetExecutable),
                448,
            ),
            (offset_of!(PJRT_Api, PJRT_LoadedExecutable_Execute), 480),
            (
                offset_of!(PJRT_Api, PJRT_Executable_DeserializeAndLoad),
                488,
            ),
            (offset_of!(PJRT_Api, PJRT_Buffer_Destroy), 504),
            (offset_of!(PJRT_Api, PJRT_Buffer_ElementType), 512),
            (offset_of!(PJRT_Api, PJRT_Buffer_Dimensions), 520),
            (offset_of!(PJRT_Api, PJRT_Buffer_ToHostBuffer), 600),
        ];
        for (i, (got, want)) in cases.iter().enumerate() {
            assert_eq!(got, want, "case {i}");
        }
    }

    /// `sizeof(...)` from gcc on the real header (minor 120).
    #[test]
    fn argument_struct_sizes_match_the_header() {
        let cases = [
            (size_of::<PJRT_Api_Version>(), 24),
            (size_of::<PJRT_Error_Destroy_Args>(), 24),
            (size_of::<PJRT_Error_Message_Args>(), 40),
            (size_of::<PJRT_Error_GetCode_Args>(), 32),
            (size_of::<PJRT_Plugin_Initialize_Args>(), 16),
            (size_of::<PJRT_Event_Destroy_Args>(), 24),
            (size_of::<PJRT_Event_Await_Args>(), 24),
            (size_of::<PJRT_NamedValue>(), 56),
            (size_of::<PJRT_Client_Create_Args>(), 88),
            (size_of::<PJRT_Client_Destroy_Args>(), 24),
            (size_of::<PJRT_Client_String_Args>(), 40),
            (size_of::<PJRT_Client_AddressableDevices_Args>(), 40),
            (size_of::<PJRT_Program>(), 48),
            (size_of::<PJRT_Client_Compile_Args>(), 56),
            (size_of::<PJRT_Client_BufferFromHostBuffer_Args>(), 120),
            (size_of::<PJRT_DeviceDescription_Id_Args>(), 32),
            (size_of::<PJRT_DeviceDescription_String_Args>(), 40),
            (size_of::<PJRT_Device_GetDescription_Args>(), 32),
            (size_of::<PJRT_Executable_Destroy_Args>(), 24),
            (size_of::<PJRT_Executable_Serialize_Args>(), 56),
            (size_of::<PJRT_Executable_DeserializeAndLoad_Args>(), 72),
            (size_of::<PJRT_Executable_NumOutputs_Args>(), 32),
            (size_of::<PJRT_LoadedExecutable_Destroy_Args>(), 24),
            (size_of::<PJRT_LoadedExecutable_GetExecutable_Args>(), 32),
            (size_of::<PJRT_ExecuteOptions>(), 160),
            (size_of::<PJRT_LoadedExecutable_Execute_Args>(), 80),
            (size_of::<PJRT_Buffer_Destroy_Args>(), 24),
            (size_of::<PJRT_Buffer_ElementType_Args>(), 32),
            (size_of::<PJRT_Buffer_Dimensions_Args>(), 40),
            (size_of::<PJRT_Buffer_ToHostBuffer_Args>(), 56),
        ];
        for (i, (got, want)) in cases.iter().enumerate() {
            assert_eq!(got, want, "case {i}");
        }
    }

    #[test]
    fn args_sets_struct_size() {
        let a: PJRT_Client_Compile_Args = args();
        assert_eq!(a.struct_size, 56);
        assert!(a.client.is_null());
    }
}
