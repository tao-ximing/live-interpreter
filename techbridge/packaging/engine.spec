# PyInstaller spec for the TechBridge engine (one-folder build -> dist/engine/engine.exe).
# Build with packaging/build.ps1; the Tauri bundle ships the folder as the "engine" resource.
# Weights are never bundled: they are first-run downloads (techbridge/data/downloads.json).
import os

from PyInstaller.utils.hooks import collect_dynamic_libs, collect_submodules

REPO = os.path.abspath(os.path.join(SPECPATH, "..", ".."))  # noqa: F821 - SPECPATH is set by PyInstaller
TB = os.path.join(REPO, "techbridge")

a = Analysis(  # noqa: F821
    [os.path.join(SPECPATH, "engine_main.py")],  # noqa: F821
    pathex=[REPO],
    binaries=collect_dynamic_libs("sherpa_onnx"),
    datas=[
        (os.path.join(TB, "data", "cards.jsonl"), "techbridge/data"),
        (os.path.join(TB, "data", "downloads.json"), "techbridge/data"),
        (os.path.join(TB, "CLI.md"), "techbridge"),          # `engine.exe cli docs`
    ],
    hiddenimports=(
        collect_submodules("techbridge", filter=lambda m: not any(
            part in m for part in (".tests", ".app", ".eval", ".packaging", ".tools", "build_kb")))
        + ["interpreter.asr_semi", "interpreter.asr_confucius", "keyring.backends.Windows",
           "websockets.asyncio.server", "websockets.sync.client", "pyaudiowpatch"]
    ),
    excludes=["ekb", "faster_whisper", "librosa", "torch", "tkinter", "matplotlib", "pandas", "openpyxl",
              "PIL", "IPython", "pytest", "techbridge.tests", "techbridge.eval"],
    noarchive=False,
)
pyz = PYZ(a.pure)  # noqa: F821
exe = EXE(  # noqa: F821
    pyz, a.scripts, [], exclude_binaries=True, name="engine", console=True,
    icon=os.path.join(TB, "app", "src-tauri", "icons", "icon.ico"),
)
coll = COLLECT(exe, a.binaries, a.datas, name="engine")  # noqa: F821
