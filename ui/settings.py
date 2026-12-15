"""What the user picked, kept between runs, and the window to change it.

Saved to config/gui-settings.json. A saved value that is no longer offered (a
model removed, a device unplugged) falls back to the default instead of
failing the start.
"""
import dataclasses
import json
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import ttk
from typing import Callable

from . import theme
from .widgets import FlatButton

SETTINGS_PATH = Path(__file__).resolve().parent.parent / "config" / "gui-settings.json"
FAST_OFF = "关闭"


@dataclass(frozen=True)
class Settings:
    capture_device: str = ""     # label in Options.capture_devices; "" = default speakers
    mic_device: str = ""
    asr_model: str = ""
    fast_model: str = FAST_OFF
    mic_asr_model: str = ""
    llm_model: str = ""
    interview_model: str = ""
    session: str = ""            # label in Options.sessions
    user_name: str = ""
    tts: bool = True
    mic: bool = True
    assistant: bool = False
    interview: bool = False


@dataclass(frozen=True)
class Options:
    """Every value a setting may take; the first entry of each is its default."""

    capture_devices: tuple[str, ...]
    mic_devices: tuple[str, ...]
    asr_models: tuple[str, ...]
    llm_models: tuple[str, ...]
    interview_models: tuple[str, ...]
    sessions: tuple[str, ...]


def load(defaults: Settings, options: Options, path: Path = SETTINGS_PATH) -> Settings:
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = {}
    if not isinstance(saved, dict):
        saved = {}
    merged = dataclasses.replace(defaults, **{
        f.name: saved[f.name] for f in dataclasses.fields(Settings)
        if f.name in saved and isinstance(saved[f.name], type(getattr(defaults, f.name)))
    })
    return validate(merged, defaults, options)


def validate(s: Settings, defaults: Settings, options: Options) -> Settings:
    """Replace values that are not on offer any more with the defaults."""
    allowed = {
        "capture_device": options.capture_devices, "mic_device": options.mic_devices,
        "asr_model": options.asr_models, "mic_asr_model": options.asr_models,
        "fast_model": (FAST_OFF, *options.asr_models), "llm_model": options.llm_models,
        "interview_model": options.interview_models, "session": options.sessions,
    }
    fixed = {}
    for name, values in allowed.items():
        if getattr(s, name) not in values:
            fallback = getattr(defaults, name)
            fixed[name] = fallback if fallback in values else (values[0] if values else "")
    return dataclasses.replace(s, **fixed)


def save(s: Settings, path: Path = SETTINGS_PATH) -> str | None:
    """None on success, else why it could not be written (the session still uses it)."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dataclasses.asdict(s), ensure_ascii=False, indent=2), encoding="utf-8")
        return None
    except OSError as e:
        return str(e)


class SettingsDialog(tk.Toplevel):
    """Modal settings window. `on_save(settings)` runs on 保存; 取消 or closing discards."""

    def __init__(self, root: tk.Tk, current: Settings, options: Options,
                 on_save: Callable[[Settings], None], actions: dict[str, Callable[[], None]]):
        super().__init__(root, bg=theme.BG)
        self.title("设置")
        self.resizable(False, False)
        self.transient(root)
        self._current, self._on_save = current, on_save
        self._vars: dict[str, tk.Variable] = {}
        body = tk.Frame(self, bg=theme.BG)
        body.pack(fill="both", padx=28, pady=(22, 8))
        row = 0

        def section(title: str) -> None:
            nonlocal row
            tk.Label(body, text=title, bg=theme.BG, fg=theme.TEXT, font=theme.font(11, "bold")).grid(
                row=row, column=0, columnspan=3, sticky="w", pady=(14 if row else 0, 6))
            row += 1

        def combo(label: str, name: str, values: tuple[str, ...], hint: str = "") -> None:
            nonlocal row
            tk.Label(body, text=label, bg=theme.BG, fg=theme.DIM, font=theme.font(10)).grid(
                row=row, column=0, sticky="w", padx=(0, 16), pady=3)
            var = tk.StringVar(value=getattr(current, name))
            self._vars[name] = var
            ttk.Combobox(body, textvariable=var, values=values, state="readonly", width=44).grid(
                row=row, column=1, sticky="we", pady=3)
            if hint:
                tk.Label(body, text=hint, bg=theme.BG, fg=theme.FAINT, font=theme.font(9)).grid(
                    row=row, column=2, sticky="w", padx=(12, 0))
            row += 1

        section("声音")
        combo("对方的声音来自", "capture_device", options.capture_devices)
        combo("我的麦克风", "mic_device", options.mic_devices, "建议戴耳机")
        section("识别与翻译")
        combo("识别对方", "asr_model", options.asr_models)
        combo("实时预览", "fast_model", (FAST_OFF, *options.asr_models), "先出草稿，定稿后替换")
        combo("识别我", "mic_asr_model", options.asr_models)
        combo("翻译模型", "llm_model", options.llm_models)
        section("面试")
        combo("回答模型", "interview_model", options.interview_models, "云端")
        combo("面试材料", "session", options.sessions)
        tk.Label(body, text="别人怎么称呼你", bg=theme.BG, fg=theme.DIM, font=theme.font(10)).grid(
            row=row, column=0, sticky="w", pady=3)
        name = tk.StringVar(value=current.user_name)
        self._vars["user_name"] = name
        tk.Entry(body, textvariable=name, bg=theme.RAISED, fg=theme.TEXT, insertbackground=theme.TEXT,
                 relief="flat", font=theme.font(10), width=20).grid(row=row, column=1, sticky="w", ipady=5)
        row += 1
        section("资料文件")
        files = tk.Frame(body, bg=theme.BG)
        files.grid(row=row, column=0, columnspan=3, sticky="w")
        for label, action in actions.items():
            FlatButton(files, label, action, size=9, padx=10, pady=4).pack(side="left", padx=(0, 8))

        foot = tk.Frame(self, bg=theme.BG)
        foot.pack(fill="x", padx=28, pady=(18, 22))
        FlatButton(foot, "保存", self._save, kind="primary", bold=True, padx=22).pack(side="right")
        FlatButton(foot, "取消", self.destroy, kind="ghost").pack(side="right", padx=(0, 8))
        self.bind("<Escape>", lambda _e: self.destroy())
        self.update_idletasks()
        x = root.winfo_rootx() + (root.winfo_width() - self.winfo_width()) // 2
        y = root.winfo_rooty() + 60
        self.geometry(f"+{max(0, x)}+{max(0, y)}")
        theme.dark_title_bar(self)
        self.grab_set()

    def _save(self) -> None:
        values = {name: var.get() for name, var in self._vars.items()}
        values["user_name"] = str(values["user_name"]).strip()
        self._on_save(dataclasses.replace(self._current, **values))
        self.destroy()
