#!/usr/bin/env python3
"""register-nvidia-plugin.py — make OpenVINO (and so RustedVINO) see NVIDIA GPUs.

OpenVINO's own GPU plugin runs on Intel GPUs only. NVIDIA cards run through the
community NVIDIA plugin (openvino_contrib/modules/nvidia_plugin, a CUDA/cuDNN
backend), which is not part of the pip wheels: you build it against the SAME
OpenVINO release RustedVINO links (2026.4.x), then register it here. See
NVIDIA.md for the build.

OpenVINO discovers extra plugins from a `plugins.xml` in the directory of its own
runtime library (`openvino.dll` / `libopenvino.so.*`): every `ov::Core` in the
process reads it, including the one GenAI keeps internally — which is why a file,
not an API call, is the way in. This script adds (or replaces) the `NVIDIA`
entry in that file, keeping any other entries, with the plugin's absolute path.

    python3 scripts/register-nvidia-plugin.py --plugin /path/to/libopenvino_nvidia_gpu_plugin.so
    py -3 scripts\\register-nvidia-plugin.py --plugin C:\\ov-nvidia\\openvino_nvidia_gpu_plugin.dll
    python3 scripts/register-nvidia-plugin.py --remove

Then check:  python3 -c "import openvino as ov; print(ov.Core().available_devices)"
(expect 'NVIDIA' in the list). On Windows, rebuild RustedVINO afterwards: the build
stages plugins.xml next to the DLLs it copies (it notices the change by itself).

Stdlib only.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

PLUGIN_NAME = "NVIDIA"


def default_ov_libs() -> Path | None:
    """The `openvino/libs` directory of the importable `openvino` package, if any."""
    try:
        import openvino  # noqa: PLC0415 — optional, only to find the install
    except ImportError:
        return None
    libs = Path(openvino.__file__).resolve().parent / "libs"
    return libs if libs.is_dir() else None


def runtime_library_present(libs: Path) -> bool:
    names = [p.name for p in libs.iterdir()]
    return any(n == "openvino.dll" or n.startswith("libopenvino.so") for n in names)


def load_tree(xml_path: Path) -> ET.ElementTree:
    if xml_path.is_file():
        tree = ET.parse(xml_path)
        if tree.getroot().find("plugins") is None:
            ET.SubElement(tree.getroot(), "plugins")
        return tree
    root = ET.Element("ie")
    ET.SubElement(root, "plugins")
    return ET.ElementTree(root)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--plugin", type=Path, help="the built NVIDIA plugin library")
    ap.add_argument(
        "--ov-libs",
        type=Path,
        help="directory holding openvino.dll / libopenvino.so.* "
        "(default: the installed openvino package's libs/)",
    )
    ap.add_argument(
        "--copy",
        action="store_true",
        help="copy the plugin library into --ov-libs and register it by file name",
    )
    ap.add_argument("--remove", action="store_true", help="remove the NVIDIA entry")
    args = ap.parse_args()

    libs = args.ov_libs or default_ov_libs()
    if libs is None or not libs.is_dir():
        print(
            "error: cannot find OpenVINO's runtime directory: pass --ov-libs, or run this with "
            "the Python that has the openvino package RustedVINO builds against",
            file=sys.stderr,
        )
        return 1
    libs = libs.resolve()
    if not runtime_library_present(libs):
        print(f"error: {libs} holds no openvino.dll / libopenvino.so.*", file=sys.stderr)
        return 1
    xml_path = libs / "plugins.xml"
    tree = load_tree(xml_path)
    plugins = tree.getroot().find("plugins")
    assert plugins is not None
    for old in [p for p in plugins.findall("plugin") if p.get("name") == PLUGIN_NAME]:
        plugins.remove(old)

    if args.remove:
        if len(plugins) == 0 and xml_path.is_file():
            xml_path.unlink()
            print(f"removed {xml_path} (it held only the NVIDIA entry)")
        else:
            ET.indent(tree)
            tree.write(xml_path, encoding="utf-8", xml_declaration=False)
            print(f"removed the NVIDIA entry from {xml_path}")
        return 0

    if args.plugin is None:
        ap.error("--plugin is required (or --remove)")
    plugin = args.plugin.resolve()
    if not plugin.is_file():
        print(f"error: no such file: {plugin}", file=sys.stderr)
        return 1
    if args.copy:
        dest = libs / plugin.name
        if dest != plugin:
            shutil.copy2(plugin, dest)
        location = plugin.name
    else:
        location = str(plugin)

    entry = ET.SubElement(plugins, "plugin", {"name": PLUGIN_NAME, "location": location})
    entry.text = None
    ET.indent(tree)
    tree.write(xml_path, encoding="utf-8", xml_declaration=False)
    print(f"registered {PLUGIN_NAME} -> {location}\n  in {xml_path}")
    if os.name == "nt":
        print(
            "  The plugin's own DLLs (CUDA runtime, cuBLAS, cuDNN, cuTENSOR) must be on PATH or "
            "next to the plugin. Rebuild RustedVINO so the staged runtime picks plugins.xml up."
        )
    else:
        print(
            "  The plugin's own libraries (CUDA runtime, cuBLAS, cuDNN, cuTENSOR) must be "
            "findable by the dynamic loader (ldconfig or LD_LIBRARY_PATH)."
        )
    print(
        '  Check: python3 -c "import openvino as ov; print(ov.Core().available_devices)"'
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
