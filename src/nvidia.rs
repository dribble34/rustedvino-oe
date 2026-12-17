// ============================================================
// src/nvidia.rs — NVIDIA GPUs through OpenVINO's NVIDIA plugin
// ============================================================
//! `OpenVINO`'s own GPU plugin builds kernels for Intel GPUs only. An NVIDIA
//! card runs models through the community **NVIDIA plugin**
//! (`openvino_contrib/modules/nvidia_plugin`, a CUDA/cuDNN backend), which
//! registers the devices `NVIDIA` (one card) or `NVIDIA.0`, `NVIDIA.1`, ...
//! It is not part of the Intel distribution: it is built from source against
//! the same `OpenVINO` release and registered in `plugins.xml` next to the
//! `OpenVINO` runtime library (see `NVIDIA.md`).
//!
//! What that plugin can and cannot do decides how this server drives it:
//!
//! - **No `PagedAttention`.** `GenAI`'s continuous-batching pipeline (what text
//!   generation runs on everywhere else) needs it, so on an NVIDIA device a
//!   text model runs on the single-stream stateful `LLMPipeline` with
//!   `ATTENTION_BACKEND=SDPA` — the same engine thread the NPU uses
//!   (`npu_engine`), without the NPU's static shape. Consequences: one
//!   generation at a time per model (requests queue), no prefix caching, no
//!   speculative decoding, no pre-sized KV pool (the KV cache grows with the
//!   context). Vision models likewise run `GenAI`'s SDPA `VLMPipeline`.
//! - **It rejects properties it does not know** (`KV_CACHE_PRECISION`, the
//!   NPU's `MAX_PROMPT_LEN`, `DYNAMIC_QUANTIZATION_GROUP_SIZE`, ...), so the
//!   bridge never passes Intel-only ones to an NVIDIA device. `CACHE_DIR`
//!   works: the core handles it and the plugin supports export/import.
//! - **It reports no memory size.** Total and used device memory come from
//!   NVML (the driver's management library, loaded at run time from
//!   `libnvidia-ml.so.1` / `nvml.dll` — nothing links against it), matched to
//!   the `OpenVINO` device by its CUDA UUID (`DEVICE_UUID`).

/// Whether an `OpenVINO` device spec targets the NVIDIA plugin: `NVIDIA`, `NVIDIA.1`, or a
/// `HETERO:` / `MULTI:` / `AUTO:` list that names one.
#[must_use]
pub fn is_nvidia_device(spec: &str) -> bool {
    spec.split([':', ','])
        .any(|part| part.trim().to_ascii_uppercase().starts_with("NVIDIA"))
}

/// Whether text generation on `spec` runs on the single-stream stateful `LLMPipeline` instead
/// of continuous batching: the NPU (static shape) and NVIDIA devices (no `PagedAttention`).
#[must_use]
pub fn uses_stateful_llm(spec: &str) -> bool {
    spec.starts_with("NPU") || is_nvidia_device(spec)
}

/// The NPU or NVIDIA reason continuous-batching-only features are unavailable on `device`,
/// for error messages (`None` on a device that runs continuous batching).
#[must_use]
pub fn no_batching_reason(device: &str) -> Option<&'static str> {
    if device.starts_with("NPU") {
        Some("the NPU runs the static LLMPipeline, not continuous batching")
    } else if is_nvidia_device(device) {
        Some(
            "the OpenVINO NVIDIA plugin has no PagedAttention, so NVIDIA devices run the \
             single-stream stateful LLMPipeline, not continuous batching",
        )
    } else {
        None
    }
}

/// `OpenVINO`'s `DEVICE_UUID` (32 hex digits) or NVML's `GPU-xxxxxxxx-xxxx-...` as 32 lower-case
/// hex digits, the form both are compared in. `None` when it is not a 16-byte UUID.
#[must_use]
pub fn normalize_uuid(raw: &str) -> Option<String> {
    let hex: String = raw
        .trim()
        .trim_start_matches("GPU-")
        .trim_start_matches("MIG-")
        .chars()
        .filter(|c| *c != '-')
        .collect::<String>()
        .to_ascii_lowercase();
    (hex.len() == 32 && hex.chars().all(|c| c.is_ascii_hexdigit())).then_some(hex)
}

/// NVML's PCI bus id (`"00000000:01:00.0"`) in the `"0000:01:00.0"` form the rest of the server
/// keys device memory by (`DeviceInfo::pdev`). `None` when it does not parse.
#[must_use]
pub fn pdev_from_bus_id(bus_id: &str) -> Option<String> {
    let bus_id = bus_id.trim().trim_end_matches('\0');
    let mut parts = bus_id.split(':');
    let (domain, bus, dev_fn) = (parts.next()?, parts.next()?, parts.next()?);
    if parts.next().is_some() {
        return None;
    }
    let (dev, func) = dev_fn.split_once('.')?;
    Some(format!(
        "{:04x}:{:02x}:{:02x}.{:x}",
        u32::from_str_radix(domain, 16).ok()?,
        u32::from_str_radix(bus, 16).ok()?,
        u32::from_str_radix(dev, 16).ok()?,
        u32::from_str_radix(func, 16).ok()?
    ))
}

/// NVML, loaded at run time. Every function degrades to `None` / empty when the library is
/// missing (no NVIDIA driver), fails to initialise, or a call fails.
pub mod nvml {
    use std::ffi::{CStr, c_char, c_int, c_uint, c_ulonglong, c_void};
    use std::sync::OnceLock;

    /// `nvmlReturn_t` success.
    const NVML_SUCCESS: c_int = 0;
    /// `nvmlReturn_t` "buffer too small" (the count is written back).
    const NVML_ERROR_INSUFFICIENT_SIZE: c_int = 7;
    /// `usedGpuMemory` when the driver cannot tell (Windows WDDM).
    const NVML_VALUE_NOT_AVAILABLE: c_ulonglong = c_ulonglong::MAX;

    type Device = *mut c_void;

    #[repr(C)]
    #[derive(Default)]
    struct Memory {
        total: c_ulonglong,
        free: c_ulonglong,
        used: c_ulonglong,
    }

    /// `nvmlPciInfo_t` (the `_v3` layout).
    #[repr(C)]
    struct PciInfo {
        bus_id_legacy: [c_char; 16],
        domain: c_uint,
        bus: c_uint,
        device: c_uint,
        pci_device_id: c_uint,
        pci_sub_system_id: c_uint,
        bus_id: [c_char; 32],
    }

    /// `nvmlProcessInfo_v1_t`: the oldest layout, which the unversioned
    /// `nvmlDeviceGetComputeRunningProcesses` keeps on every driver (the `_v2`/`_v3` entry points
    /// changed their struct across driver releases).
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct ProcessInfoV1 {
        pid: c_uint,
        used_gpu_memory: c_ulonglong,
    }

    #[allow(clippy::struct_field_names)] // NVML's own names: nvmlDeviceGet*
    struct Api {
        device_get_count: unsafe extern "C" fn(*mut c_uint) -> c_int,
        device_get_handle_by_index: unsafe extern "C" fn(c_uint, *mut Device) -> c_int,
        device_get_handle_by_pci_bus_id: unsafe extern "C" fn(*const c_char, *mut Device) -> c_int,
        device_get_uuid: unsafe extern "C" fn(Device, *mut c_char, c_uint) -> c_int,
        device_get_name: unsafe extern "C" fn(Device, *mut c_char, c_uint) -> c_int,
        device_get_memory_info: unsafe extern "C" fn(Device, *mut Memory) -> c_int,
        device_get_pci_info: unsafe extern "C" fn(Device, *mut PciInfo) -> c_int,
        device_get_compute_running_processes:
            unsafe extern "C" fn(Device, *mut c_uint, *mut ProcessInfoV1) -> c_int,
    }

    // SAFETY: the function pointers are plain code addresses into a library that is never
    // unloaded; NVML is documented thread-safe.
    unsafe impl Send for Api {}
    // SAFETY: as above.
    unsafe impl Sync for Api {}

    /// One NVIDIA GPU as NVML sees it.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct GpuInfo {
        /// NVML's index (PCI order — not necessarily CUDA's device order).
        pub index: u32,
        /// Marketing name, e.g. `"NVIDIA GeForce RTX 4090"`.
        pub name: String,
        /// The CUDA UUID, [`super::normalize_uuid`] form.
        pub uuid: Option<String>,
        /// PCI address, `"0000:01:00.0"`.
        pub pdev: Option<String>,
        /// Total device memory, bytes.
        pub total_bytes: u64,
        /// Device memory in use by every process, bytes.
        pub used_bytes: u64,
    }

    fn api() -> Option<&'static Api> {
        static API: OnceLock<Option<Api>> = OnceLock::new();
        API.get_or_init(load).as_ref()
    }

    /// Whether NVML loaded and initialised (an NVIDIA driver is installed).
    #[must_use]
    pub fn available() -> bool {
        api().is_some()
    }

    /// Every GPU NVML reports; empty without NVML.
    #[must_use]
    pub fn gpus() -> Vec<GpuInfo> {
        let Some(api) = api() else {
            return Vec::new();
        };
        let mut count: c_uint = 0;
        // SAFETY: `count` is a valid out-pointer.
        if unsafe { (api.device_get_count)(&raw mut count) } != NVML_SUCCESS {
            return Vec::new();
        }
        (0..count)
            .filter_map(|index| {
                let mut dev: Device = std::ptr::null_mut();
                // SAFETY: valid out-pointer; `index` < count.
                (unsafe { (api.device_get_handle_by_index)(index, &raw mut dev) } == NVML_SUCCESS)
                    .then(|| describe(api, index, dev))
            })
            .collect()
    }

    /// Whether `pdev` (`"0000:01:00.0"`) is a GPU NVML manages. False without NVML.
    #[must_use]
    pub fn is_nvidia_pdev(pdev: &str) -> bool {
        api().is_some_and(|api| by_pdev(api, pdev).is_some())
    }

    /// `(total, used)` bytes of the GPU at `pdev`, or `None`.
    #[must_use]
    pub fn memory(pdev: &str) -> Option<(u64, u64)> {
        let api = api()?;
        let dev = by_pdev(api, pdev)?;
        let mut m = Memory::default();
        // SAFETY: `dev` is a live handle, `m` a valid out-pointer.
        (unsafe { (api.device_get_memory_info)(dev, &raw mut m) } == NVML_SUCCESS)
            .then_some((m.total, m.used))
    }

    /// Device memory process `pid` holds on the GPU at `pdev`, bytes. `None` when NVML cannot
    /// tell — always on Windows with WDDM drivers, which do not account memory per process.
    #[must_use]
    pub fn process_used_bytes(pdev: &str, pid: u32) -> Option<u64> {
        let api = api()?;
        let dev = by_pdev(api, pdev)?;
        let mut infos = vec![ProcessInfoV1::default(); 64];
        for _ in 0..3 {
            let mut count = c_uint::try_from(infos.len()).unwrap_or(c_uint::MAX);
            // SAFETY: `infos` holds `count` entries of the v1 layout the unversioned call writes.
            let rc = unsafe {
                (api.device_get_compute_running_processes)(dev, &raw mut count, infos.as_mut_ptr())
            };
            match rc {
                NVML_SUCCESS => {
                    let n = (count as usize).min(infos.len());
                    return infos[..n]
                        .iter()
                        .filter(|p| p.pid == pid)
                        .map(|p| p.used_gpu_memory)
                        .try_fold(0_u64, |acc, used| {
                            (used != NVML_VALUE_NOT_AVAILABLE).then(|| acc.saturating_add(used))
                        });
                }
                NVML_ERROR_INSUFFICIENT_SIZE => {
                    infos.resize(
                        (count as usize).max(infos.len() * 2),
                        ProcessInfoV1::default(),
                    );
                }
                _ => return None,
            }
        }
        None
    }

    fn by_pdev(api: &Api, pdev: &str) -> Option<Device> {
        let id = std::ffi::CString::new(pdev).ok()?;
        let mut dev: Device = std::ptr::null_mut();
        // SAFETY: `id` is NUL-terminated; `dev` a valid out-pointer.
        (unsafe { (api.device_get_handle_by_pci_bus_id)(id.as_ptr(), &raw mut dev) }
            == NVML_SUCCESS)
            .then_some(dev)
    }

    fn describe(api: &Api, index: u32, dev: Device) -> GpuInfo {
        let text = |f: unsafe extern "C" fn(Device, *mut c_char, c_uint) -> c_int| {
            let mut buf = [0 as c_char; 96];
            // SAFETY: `buf` has the length passed; NVML NUL-terminates on success.
            (unsafe { f(dev, buf.as_mut_ptr(), 96) } == NVML_SUCCESS).then(|| {
                // SAFETY: NUL-terminated within `buf` on success (and `buf` ends in 0 anyway).
                unsafe { CStr::from_ptr(buf.as_ptr()) }
                    .to_string_lossy()
                    .into_owned()
            })
        };
        let mut m = Memory::default();
        // SAFETY: live handle, valid out-pointer.
        let mem_ok = unsafe { (api.device_get_memory_info)(dev, &raw mut m) } == NVML_SUCCESS;
        // SAFETY: all-zero is a valid PciInfo (integers and char arrays).
        let mut pci: PciInfo = unsafe { std::mem::zeroed() };
        // SAFETY: live handle, valid out-pointer.
        let pdev = (unsafe { (api.device_get_pci_info)(dev, &raw mut pci) } == NVML_SUCCESS)
            .then(|| {
                // SAFETY: NVML NUL-terminates `bus_id`; the zeroed tail guarantees a terminator.
                unsafe { CStr::from_ptr(pci.bus_id.as_ptr()) }
                    .to_string_lossy()
                    .into_owned()
            })
            .and_then(|b| super::pdev_from_bus_id(&b));
        GpuInfo {
            index,
            name: text(api.device_get_name).unwrap_or_else(|| format!("NVIDIA GPU {index}")),
            uuid: text(api.device_get_uuid).and_then(|u| super::normalize_uuid(&u)),
            pdev,
            total_bytes: if mem_ok { m.total } else { 0 },
            used_bytes: if mem_ok { m.used } else { 0 },
        }
    }

    /// Loads the library, resolves every symbol and calls `nvmlInit_v2`. Never unloaded.
    #[allow(clippy::missing_transmute_annotations)] // `sym!` infers each pointer's type
    fn load() -> Option<Api> {
        let lib = open_library()?;
        // The target type of each transmute is the field or binding the call is assigned to.
        macro_rules! sym {
            ($name:literal) => {{
                let p = symbol(lib, concat!($name, "\0"))?;
                // SAFETY: NVML exports `$name` with exactly the C signature of the field it is
                // assigned to (nvml.h); `p` is non-null.
                unsafe { std::mem::transmute::<*mut c_void, _>(p) }
            }};
        }
        let init: unsafe extern "C" fn() -> c_int = sym!("nvmlInit_v2");
        // SAFETY: no arguments; safe to call more than once (reference counted).
        if unsafe { init() } != NVML_SUCCESS {
            tracing::debug!("NVML present but nvmlInit_v2 failed — no NVIDIA memory readings");
            return None;
        }
        Some(Api {
            device_get_count: sym!("nvmlDeviceGetCount_v2"),
            device_get_handle_by_index: sym!("nvmlDeviceGetHandleByIndex_v2"),
            device_get_handle_by_pci_bus_id: sym!("nvmlDeviceGetHandleByPciBusId_v2"),
            device_get_uuid: sym!("nvmlDeviceGetUUID"),
            device_get_name: sym!("nvmlDeviceGetName"),
            device_get_memory_info: sym!("nvmlDeviceGetMemoryInfo"),
            device_get_pci_info: sym!("nvmlDeviceGetPciInfo_v3"),
            device_get_compute_running_processes: sym!("nvmlDeviceGetComputeRunningProcesses"),
        })
    }

    #[cfg(unix)]
    fn open_library() -> Option<*mut c_void> {
        ["libnvidia-ml.so.1", "libnvidia-ml.so"]
            .iter()
            .find_map(|name| {
                let c = std::ffi::CString::new(*name).ok()?;
                // SAFETY: `c` is NUL-terminated; the handle is kept for the process lifetime.
                let h = unsafe { libc::dlopen(c.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
                (!h.is_null()).then_some(h)
            })
    }

    #[cfg(unix)]
    fn symbol(lib: *mut c_void, name: &str) -> Option<*mut c_void> {
        // SAFETY: `lib` is a live dlopen handle; `name` is NUL-terminated (the macro appends it).
        let p = unsafe { libc::dlsym(lib, name.as_ptr().cast()) };
        (!p.is_null()).then_some(p)
    }

    #[cfg(windows)]
    fn open_library() -> Option<*mut c_void> {
        use windows_sys::Win32::System::LibraryLoader::{
            LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LoadLibraryExW,
        };
        // `nvml.dll` sits in System32 with current drivers; older ones kept it under NVSMI.
        let candidates = [
            "nvml.dll".to_owned(),
            format!(
                "{}\\NVIDIA Corporation\\NVSMI\\nvml.dll",
                std::env::var("ProgramW6432")
                    .or_else(|_| std::env::var("ProgramFiles"))
                    .unwrap_or_else(|_| "C:\\Program Files".to_owned())
            ),
        ];
        candidates.iter().find_map(|path| {
            let wide: Vec<u16> = path.encode_utf16().chain(std::iter::once(0)).collect();
            // SAFETY: `wide` is NUL-terminated UTF-16; the module is kept for the process lifetime.
            // DEFAULT_DIRS: the application directory, System32 and added directories — never the
            // current directory (DLL planting).
            let flags = if path.contains('\\') {
                0
            } else {
                LOAD_LIBRARY_SEARCH_DEFAULT_DIRS
            };
            let h = unsafe { LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), flags) };
            (!h.is_null()).then_some(h.cast::<c_void>())
        })
    }

    #[cfg(windows)]
    fn symbol(lib: *mut c_void, name: &str) -> Option<*mut c_void> {
        use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
        // SAFETY: `lib` is a live module handle; `name` is NUL-terminated (the macro appends it).
        unsafe { GetProcAddress(lib.cast(), name.as_ptr()) }.map(|f| f as *mut c_void)
    }

    #[cfg(not(any(unix, windows)))]
    fn open_library() -> Option<*mut c_void> {
        None
    }

    #[cfg(not(any(unix, windows)))]
    fn symbol(_lib: *mut c_void, _name: &str) -> Option<*mut c_void> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvidia_specs_are_recognised_and_others_are_not() {
        for spec in [
            "NVIDIA",
            "NVIDIA.0",
            "NVIDIA.1",
            "HETERO:NVIDIA,CPU",
            "nvidia",
        ] {
            assert!(is_nvidia_device(spec), "{spec}");
            assert!(uses_stateful_llm(spec), "{spec}");
        }
        for spec in ["GPU", "GPU.1", "CPU", "HETERO:GPU.1,CPU", "AUTO"] {
            assert!(!is_nvidia_device(spec), "{spec}");
            assert!(!uses_stateful_llm(spec), "{spec}");
        }
        assert!(uses_stateful_llm("NPU"));
        assert!(no_batching_reason("GPU.0").is_none());
        assert!(no_batching_reason("NVIDIA").is_some_and(|r| r.contains("PagedAttention")));
    }

    #[test]
    fn uuids_compare_in_one_form() {
        let ov = "6b4ff3a1c8e2d4f0a1b2c3d4e5f60718";
        let nvml = "GPU-6B4FF3A1-C8E2-D4F0-A1B2-C3D4E5F60718";
        assert_eq!(normalize_uuid(ov).as_deref(), Some(ov));
        assert_eq!(normalize_uuid(nvml).as_deref(), Some(ov));
        assert_eq!(normalize_uuid("GPU-123"), None);
    }

    #[test]
    fn nvml_bus_ids_become_pdevs() {
        assert_eq!(
            pdev_from_bus_id("00000000:01:00.0").as_deref(),
            Some("0000:01:00.0")
        );
        assert_eq!(
            pdev_from_bus_id("00000000:0A:1F.3").as_deref(),
            Some("0000:0a:1f.3")
        );
        assert_eq!(pdev_from_bus_id("garbage"), None);
    }

    /// Without an NVIDIA driver (CI, this container) NVML is simply absent: no panic, no devices.
    #[test]
    fn nvml_degrades_to_nothing_without_a_driver() {
        if !nvml::available() {
            assert!(nvml::gpus().is_empty());
            assert_eq!(nvml::memory("0000:01:00.0"), None);
            assert_eq!(nvml::process_used_bytes("0000:01:00.0", 1), None);
        }
    }
}
