// build/win_runtime.rs — Windows-only helpers for build.rs (pulled in with `#[path]`).
//
// Two jobs the Linux build gets for free from the dynamic linker and the pip wheels:
//
//   1. An import library for `openvino_genai.dll`. The `openvino` wheel ships `openvino.lib`,
//      but the `openvino-genai` wheel ships the DLL alone (checked on 2026.4.1: no .lib, no
//      headers). MSVC cannot link against a bare DLL, so we read the DLL's export table and
//      write a module-definition (.def) file, then let the toolchain's librarian (`lib.exe`,
//      or `llvm-lib` / `llvm-dlltool` in a clang-cl cross build) turn it into an import
//      library. That is exactly what `lib /def` is for; the GenAI archive's own
//      `openvino_genai.lib` is the same short-import library.
//
//   2. A place to find the runtime DLLs. Windows has no rpath: a process finds DLLs next to
//      the executable or on `PATH`. Cargo puts every `rustc-link-search` directory that lies
//      inside the target directory on `PATH` for `cargo run` and `cargo test`, so the build
//      stages (hard-links, else copies) the OpenVINO, GenAI and tokenizers DLLs into one
//      directory under OUT_DIR and adds it as a search path. One directory also lets GenAI
//      find `openvino_tokenizers.dll` beside `openvino_genai.dll` (its default lookup) and
//      OpenVINO find its plugins beside `openvino.dll`.
//
// Kept free of crate dependencies on purpose: this file is also compiled by a scratch test
// harness against real DLLs, and build-dependencies are paid for by every Linux build too.

use std::path::{Path, PathBuf};

/// One named export of a DLL: its name, and whether it points at data rather than code.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Export {
    pub name: String,
    pub data: bool,
}

fn u16_at(b: &[u8], off: usize) -> Result<u16, String> {
    b.get(off..off + 2)
        .map(|s| u16::from_le_bytes([s[0], s[1]]))
        .ok_or_else(|| format!("truncated PE file (u16 at {off:#x})"))
}

fn u32_at(b: &[u8], off: usize) -> Result<u32, String> {
    b.get(off..off + 4)
        .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        .ok_or_else(|| format!("truncated PE file (u32 at {off:#x})"))
}

struct Section {
    va: u32,
    vsize: u32,
    raw_off: u32,
    raw_size: u32,
    characteristics: u32,
}

impl Section {
    fn contains(&self, rva: u32) -> bool {
        let span = self.vsize.max(self.raw_size);
        rva >= self.va && rva - self.va < span
    }
}

/// `IMAGE_SCN_CNT_CODE | IMAGE_SCN_MEM_EXECUTE`: an export into such a section is a function.
const SCN_CODE: u32 = 0x0000_0020 | 0x2000_0000;

/// Reads the named exports of a PE image (32- or 64-bit). Ordinal-only exports have no name
/// to import by and are skipped. A forwarder (an export whose address points back into the
/// export directory) counts as code.
pub fn dll_exports(image: &[u8]) -> Result<Vec<Export>, String> {
    if image.get(0..2) != Some(b"MZ") {
        return Err("not a PE image (no MZ header)".into());
    }
    let pe = u32_at(image, 0x3c)? as usize;
    if image.get(pe..pe + 4) != Some(b"PE\0\0") {
        return Err("not a PE image (no PE signature)".into());
    }
    let coff = pe + 4;
    let n_sections = usize::from(u16_at(image, coff + 2)?);
    let opt_size = usize::from(u16_at(image, coff + 16)?);
    let opt = coff + 20;
    let (n_dirs_off, dirs_off) = match u16_at(image, opt)? {
        0x20b => (opt + 108, opt + 112), // PE32+
        0x10b => (opt + 92, opt + 96),   // PE32
        m => return Err(format!("unknown optional-header magic {m:#x}")),
    };
    if u32_at(image, n_dirs_off)? == 0 {
        return Ok(Vec::new());
    }
    let exp_rva = u32_at(image, dirs_off)?;
    let exp_size = u32_at(image, dirs_off + 4)?;
    if exp_rva == 0 {
        return Ok(Vec::new());
    }

    let sec_table = opt + opt_size;
    let mut sections = Vec::with_capacity(n_sections);
    for i in 0..n_sections {
        let s = sec_table + i * 40;
        sections.push(Section {
            vsize: u32_at(image, s + 8)?,
            va: u32_at(image, s + 12)?,
            raw_size: u32_at(image, s + 16)?,
            raw_off: u32_at(image, s + 20)?,
            characteristics: u32_at(image, s + 36)?,
        });
    }
    let to_off = |rva: u32| -> Result<usize, String> {
        sections
            .iter()
            .find(|s| s.contains(rva))
            .map(|s| (s.raw_off + (rva - s.va)) as usize)
            .ok_or_else(|| format!("RVA {rva:#x} is in no section"))
    };

    let dir = to_off(exp_rva)?;
    let n_funcs = u32_at(image, dir + 20)? as usize;
    let n_names = u32_at(image, dir + 24)? as usize;
    let funcs = to_off(u32_at(image, dir + 28)?)?;
    let names = to_off(u32_at(image, dir + 32)?)?;
    let ords = to_off(u32_at(image, dir + 36)?)?;

    let mut out = Vec::with_capacity(n_names);
    for i in 0..n_names {
        let name_off = to_off(u32_at(image, names + i * 4)?)?;
        let len = image
            .get(name_off..)
            .and_then(|t| t.iter().position(|&c| c == 0))
            .ok_or("unterminated export name")?;
        let name = std::str::from_utf8(&image[name_off..name_off + len])
            .map_err(|_| "export name is not UTF-8".to_owned())?
            .to_owned();
        let ord = usize::from(u16_at(image, ords + i * 2)?);
        if ord >= n_funcs {
            return Err(format!("export {name}: ordinal index {ord} out of range"));
        }
        let func_rva = u32_at(image, funcs + ord * 4)?;
        let forwarder = func_rva >= exp_rva && func_rva - exp_rva < exp_size;
        let data = !forwarder
            && sections
                .iter()
                .find(|s| s.contains(func_rva))
                .is_some_and(|s| s.characteristics & SCN_CODE == 0);
        out.push(Export { name, data });
    }
    Ok(out)
}

/// The module-definition text for `dll_name` exporting `exports`: one line per export, data
/// exports marked `DATA` (the librarian then emits only their `__imp_` pointer, as MSVC's own
/// import libraries do).
pub fn def_file(dll_name: &str, exports: &[Export]) -> String {
    let mut s = format!("LIBRARY \"{dll_name}\"\nEXPORTS\n");
    for e in exports {
        s.push_str("    ");
        s.push_str(&e.name);
        if e.data {
            s.push_str(" DATA");
        }
        s.push('\n');
    }
    s
}

/// Writes `<out_dir>/<stem>.def` for `dll` and turns it into `<out_dir>/<stem>.lib` with the
/// first librarian that works: `lib.exe` found the way `cc` finds the MSVC tools, then
/// `llvm-lib`, `llvm-dlltool` and a `lib.exe` on `PATH`. Panics with the reason otherwise:
/// a missing import library only surfaces later as a wall of unresolved symbols.
pub fn make_import_lib(dll: &Path, out_dir: &Path, target: &str) -> PathBuf {
    let image = std::fs::read(dll).unwrap_or_else(|e| panic!("cannot read {}: {e}", dll.display()));
    let exports = dll_exports(&image)
        .unwrap_or_else(|e| panic!("cannot read the exports of {}: {e}", dll.display()));
    assert!(
        !exports.is_empty(),
        "{} exports no names — not an OpenVINO GenAI DLL?",
        dll.display()
    );
    let dll_name = dll.file_name().map_or_else(
        || "openvino_genai.dll".into(),
        |n| n.to_string_lossy().into_owned(),
    );
    let stem = dll_name.trim_end_matches(".dll").to_owned();
    let def = out_dir.join(format!("{stem}.def"));
    let lib = out_dir.join(format!("{stem}.lib"));
    std::fs::write(&def, def_file(&dll_name, &exports))
        .unwrap_or_else(|e| panic!("cannot write {}: {e}", def.display()));
    let _ = std::fs::remove_file(&lib);

    let machine = if target.starts_with("aarch64") {
        "ARM64"
    } else {
        "X64"
    };
    let def_arg = format!("/DEF:{}", def.display());
    let out_arg = format!("/OUT:{}", lib.display());
    let machine_arg = format!("/MACHINE:{machine}");

    let mut tried = Vec::new();
    let mut attempts: Vec<std::process::Command> = Vec::new();
    if let Some(tool) = cc::windows_registry::find_tool(target, "lib.exe") {
        let mut c = tool.to_command();
        c.args(["/NOLOGO", &def_arg, &out_arg, &machine_arg]);
        attempts.push(c);
    }
    for exe in ["llvm-lib", "lib.exe", "lib"] {
        let mut c = std::process::Command::new(exe);
        c.args(["/NOLOGO", &def_arg, &out_arg, &machine_arg]);
        attempts.push(c);
    }
    {
        let mut c = std::process::Command::new("llvm-dlltool");
        let m = if machine == "ARM64" {
            "arm64"
        } else {
            "i386:x86-64"
        };
        c.args(["-m", m, "-d"]).arg(&def).arg("-l").arg(&lib);
        attempts.push(c);
    }
    for mut c in attempts {
        let shown = format!("{c:?}");
        match c.output() {
            Ok(o) if o.status.success() && lib.is_file() => return lib,
            Ok(o) => tried.push(format!(
                "{shown}: {} {}",
                o.status,
                String::from_utf8_lossy(&o.stderr).trim()
            )),
            Err(e) => tried.push(format!("{shown}: {e}")),
        }
    }
    panic!(
        "could not create an import library for {} from {}.\n\
         The pip wheel of openvino-genai ships the DLL without openvino_genai.lib, so the build\n\
         makes one with the MSVC librarian (lib.exe, part of the Visual Studio C++ build tools)\n\
         or LLVM's llvm-lib / llvm-dlltool. None of them ran:\n  {}\n\
         Build from a \"x64 Native Tools\" prompt, or install LLVM, or use the OpenVINO GenAI\n\
         Windows archive instead (set OV_WIN_DIR; it ships openvino_genai.lib).",
        dll.display(),
        def.display(),
        tried.join("\n  ")
    )
}

/// Hard-links (same volume, no extra disk) or else copies every `*.dll` (and the GPU/NPU
/// plugin cache description files `OpenVINO` keeps beside them) from `dirs` into `stage`,
/// replacing stale copies. Returns how many files were staged.
pub fn stage_runtime(dirs: &[PathBuf], stage: &Path) -> usize {
    std::fs::create_dir_all(stage)
        .unwrap_or_else(|e| panic!("cannot create {}: {e}", stage.display()));
    let mut n = 0;
    for dir in dirs {
        let Ok(entries) = std::fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.filter_map(Result::ok) {
            let path = entry.path();
            let name = entry.file_name();
            let lower = name.to_string_lossy().to_ascii_lowercase();
            let is_dll = Path::new(&lower)
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("dll"));
            let wanted = is_dll || lower == "cache.json" || lower == "plugins.xml";
            if !wanted || !path.is_file() {
                continue;
            }
            let dest = stage.join(&name);
            if same_file_contents(&path, &dest) {
                n += 1;
                continue;
            }
            let _ = std::fs::remove_file(&dest);
            let ok =
                std::fs::hard_link(&path, &dest).is_ok() || std::fs::copy(&path, &dest).is_ok();
            if ok {
                n += 1;
            } else {
                println!(
                    "cargo:warning=could not stage {} into {} (cargo run/test may not find it)",
                    path.display(),
                    stage.display()
                );
            }
        }
    }
    n
}

/// Cheap staleness check: same length and the destination not older than the source.
fn same_file_contents(src: &Path, dest: &Path) -> bool {
    match (std::fs::metadata(src), std::fs::metadata(dest)) {
        (Ok(s), Ok(d)) => {
            s.len() == d.len()
                && match (s.modified(), d.modified()) {
                    (Ok(sm), Ok(dm)) => dm >= sm,
                    _ => false,
                }
        }
        _ => false,
    }
}
