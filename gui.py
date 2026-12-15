"""Tkinter GUI front-end for the live interpreter (en->zh, system audio + mic).

One window: a header (state, four switches, start/stop), the conversation
timeline, and an answer panel on the right while the assistant or interview
mode is on. Everything else lives in the settings window and is remembered
between runs (ui/settings.py).
"""
from interpreter.bootstrap import ensure_deps

ensure_deps()  # allow running with bare system python (deps live in .venv)

import dataclasses
import os
import queue
import threading
import time
import tkinter as tk
import traceback
from pathlib import Path

from interpreter.audio_capture import get_input_devices, get_loopback_devices
from interpreter.bootstrap import llm_problem
from interpreter.config import EN_ASR_MODELS, LLM_MODELS, AppConfig, AssistantConfig, InterviewConfig, TranslatorConfig
from interpreter.pipeline import InterpreterPipeline
from ui import settings as settings_store
from ui import theme
from ui.answer_panel import ANALYSIS, ANSWER, AnswerPanel
from ui.settings import FAST_OFF, Options, Settings, SettingsDialog
from ui.timeline import ME, OTHER, Timeline
from ui.widgets import FlatButton, Toggle

DEFAULT_DEVICE_LABEL = "默认扬声器"
DEFAULT_MIC_LABEL = "默认麦克风"
NO_SESSION_LABEL = "（不用）"
INTERVIEW_MODELS = ("deepseek-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite")
DRAIN_BATCH = 200  # events per 50 ms tick, so a burst cannot starve redraws
GUI_ERROR_LOG = Path(__file__).resolve().parent / "logs" / "gui-errors.log"

STATES = {
    # state: (dot colour, label)
    "idle": (theme.FAINT, "未开始"),
    "starting": (theme.AMBER, "正在启动"),
    "running": (theme.GREEN, "正在听"),
    "stopping": (theme.AMBER, "正在停止"),
}


class InterpreterGui:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.pipeline: InterpreterPipeline | None = None
        self.events: "queue.Queue[tuple[str, tuple]]" = queue.Queue()
        self._busy = False
        self._started_at: float | None = None
        self.device_map = _device_map(DEFAULT_DEVICE_LABEL, get_loopback_devices)
        self.mic_map = _device_map(DEFAULT_MIC_LABEL, get_input_devices)
        self.session_map = _session_files()
        self.options = Options(
            capture_devices=tuple(self.device_map), mic_devices=tuple(self.mic_map),
            asr_models=tuple(EN_ASR_MODELS),
            llm_models=tuple(k for k in LLM_MODELS if llm_problem(k) is None) or (TranslatorConfig().model,),
            interview_models=INTERVIEW_MODELS, sessions=tuple(self.session_map),
        )
        self.settings = settings_store.load(self._defaults(), self.options)
        self._build_ui()
        self.root.after(50, self._drain_events)
        self.root.after(1000, self._tick)

    def _defaults(self) -> Settings:
        app = AppConfig()
        return Settings(
            capture_device=DEFAULT_DEVICE_LABEL, mic_device=DEFAULT_MIC_LABEL,
            asr_model=app.en_asr_model, fast_model=app.en_asr_fast_model or FAST_OFF,
            mic_asr_model=app.mic_asr_model, llm_model=TranslatorConfig().model,
            interview_model=InterviewConfig().model, session=next(iter(self.session_map)),
            user_name=AssistantConfig().user_name, tts=app.enable_tts, mic=app.enable_mic,
            assistant=app.enable_assistant, interview=app.enable_interview,
        )

    # -- layout ---------------------------------------------------------------

    def _build_ui(self) -> None:
        self.root.title("Live Interpreter · 英中同传")
        self.root.geometry("1320x800")
        self.root.minsize(760, 480)
        theme.apply(self.root)
        theme.dark_title_bar(self.root)
        self._build_header()
        self.body = tk.PanedWindow(self.root, orient="horizontal", bg=theme.BG, sashwidth=10,
                                   bd=0, sashrelief="flat", showhandle=False)
        self.body.pack(fill="both", expand=True, padx=16)
        self.timeline = Timeline(self.body)
        self.body.add(self.timeline, stretch="always", minsize=420)
        self.panel = AnswerPanel(self.body)
        self._layout_panel()

        foot = tk.Frame(self.root, bg=theme.BG)
        foot.pack(fill="x", padx=20, pady=(6, 10))
        self.status_var = tk.StringVar(value="点「开始」，然后正常开会：对方的声音和你的麦克风会实时转成中英对照")
        tk.Label(foot, textvariable=self.status_var, bg=theme.BG, fg=theme.FAINT, font=theme.font(9),
                 anchor="w").pack(fill="x")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_header(self) -> None:
        bar = tk.Frame(self.root, bg=theme.BG)
        bar.pack(fill="x", padx=16, pady=(14, 12))
        self.dot = tk.Label(bar, text="●", bg=theme.BG, font=theme.font(12))
        self.dot.pack(side="left", padx=(4, 6))
        self.state_label = tk.Label(bar, bg=theme.BG, fg=theme.TEXT, font=theme.font(11, "bold"))
        self.state_label.pack(side="left")
        self.clock = tk.Label(bar, text="", bg=theme.BG, fg=theme.FAINT, font=theme.font(10))
        self.clock.pack(side="left", padx=(10, 24))

        s = self.settings
        self.tts_var, self.mic_var = tk.BooleanVar(value=s.tts), tk.BooleanVar(value=s.mic)
        self.assist_var, self.interview_var = tk.BooleanVar(value=s.assistant), tk.BooleanVar(value=s.interview)
        groups = (
            ("对方", [
                Toggle(bar, "朗读译文", self.tts_var, self._toggles_changed, color=theme.OTHER,
                       tip="对方说的英文，翻成中文念到你的耳机里"),
            ]),
            ("我", [
                Toggle(bar, "识别我说的话", self.mic_var, self._toggles_changed, color=theme.ME,
                       tip="识别你麦克风里说的话，显示在时间线上"),
            ]),
            ("辅助", [
                Toggle(bar, "会议助手", self.assist_var, self._toggles_changed, color=theme.GREEN,
                       tip="分析对方的意图，给出回复建议"),
                Toggle(bar, "面试", self.interview_var, self._toggles_changed, color=theme.AMBER,
                       tip="对方提问时生成回答提纲（问题会发给云端模型）"),
            ]),
        )
        self.toggles = []
        for name, toggles in groups:
            tk.Label(bar, text=name, bg=theme.BG, fg=theme.FAINT, font=theme.font(9)).pack(
                side="left", padx=(14 if self.toggles else 0, 6))
            for toggle in toggles:
                toggle.pack(side="left", padx=(0, 5))
            self.toggles += toggles

        self.start_btn = FlatButton(bar, "开始", self._toggle, kind="primary", size=11, bold=True, padx=26)
        self.start_btn.pack(side="right")
        self.settings_btn = FlatButton(bar, "设置", self._open_settings, kind="ghost")
        self.settings_btn.pack(side="right", padx=(0, 8))
        FlatButton(bar, "清空", self._clear_transcript, kind="ghost").pack(side="right")
        self._set_state("idle")

    def _layout_panel(self) -> None:
        """Show the answer panel only while the assistant or interview mode is on."""
        pages = ([ANSWER] if self.interview_var.get() else []) + ([ANALYSIS] if self.assist_var.get() else [])
        shown = str(self.panel) in [str(p) for p in self.body.panes()]
        if pages:
            self.panel.set_pages(pages)
            if not shown:
                self.body.add(self.panel, stretch="never", minsize=320, width=480)
        elif shown:
            self.body.forget(self.panel)

    def _toggles_changed(self) -> None:
        self._layout_panel()
        self._remember(dataclasses.replace(
            self.settings, tts=self.tts_var.get(), mic=self.mic_var.get(),
            assistant=self.assist_var.get(), interview=self.interview_var.get()))

    def _set_state(self, state: str) -> None:
        color, label = STATES[state]
        self.dot.configure(fg=color)
        self.state_label.configure(text=label)
        running = state == "running"
        self.start_btn.configure(text="停止" if running or state == "stopping" else "开始")
        self.start_btn.set_kind("danger" if running or state == "stopping" else "primary")
        self.start_btn.set_enabled(state in ("idle", "running"))
        for widget in (*self.toggles, self.settings_btn):
            widget.set_enabled(state == "idle")
        if state != "running":
            self.clock.configure(text="")

    def _tick(self) -> None:
        if self._started_at is not None:
            s = int(time.monotonic() - self._started_at)
            self.clock.configure(text=f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}")
        self.root.after(1000, self._tick)

    # -- settings -------------------------------------------------------------

    def _open_settings(self) -> None:
        if self._busy or (self.pipeline and self.pipeline.running):
            self.status_var.set("停止后才能改设置")
            return
        SettingsDialog(self.root, self.settings, self.options, self._remember, {
            "词表": lambda: self._open_file("glossary"),
            "背景资料": lambda: self._open_file("background"),
            "面试材料文件夹": lambda: self._open_file("sessions"),
        })

    def _remember(self, new: Settings) -> None:
        self.settings = settings_store.validate(new, self._defaults(), self.options)
        error = settings_store.save(self.settings)
        if error:
            self.status_var.set(f"设置没能保存（本次仍然生效）: {error}")

    def _config_from_ui(self) -> AppConfig:
        s = self.settings
        return AppConfig(
            en_asr_model=s.asr_model,
            en_asr_fast_model="" if s.fast_model == FAST_OFF else s.fast_model,
            enable_tts=self.tts_var.get(),
            # The assistant's verdict is what triggers interview answers.
            enable_assistant=self.assist_var.get() or self.interview_var.get(),
            enable_interview=self.interview_var.get(),
            enable_mic=self.mic_var.get(),
            mic_device_index=self.mic_map.get(s.mic_device),
            mic_asr_model=s.mic_asr_model,
            capture_device_index=self.device_map.get(s.capture_device),
            translator=dataclasses.replace(TranslatorConfig(), model=s.llm_model),
            interview=dataclasses.replace(InterviewConfig(), model=s.interview_model,
                                          session_file=self.session_map.get(s.session, "")),
            assistant=dataclasses.replace(AssistantConfig(), user_name=s.user_name),
        )

    # -- pipeline control (worker threads keep the UI responsive) -------------

    def _toggle(self) -> None:
        if self._busy:
            return
        if self.pipeline and self.pipeline.running:
            self._set_busy("stopping", "正在停止，释放显存 ...")
            threading.Thread(target=self._do_stop, daemon=True).start()
        else:
            self._set_busy("starting", "正在加载模型 ...")
            cfg = self._config_from_ui()  # Tk variables belong to this thread
            threading.Thread(target=self._do_start, args=(cfg,), daemon=True).start()

    def _do_start(self, cfg: AppConfig) -> None:
        from interpreter import owned_procs

        owned_procs.allow_start()  # the last stop closed the gate; late workers stay out
        ev = self.events.put
        pipeline = InterpreterPipeline(
            cfg,
            on_partial=lambda t: ev(("partial", (t,))),
            on_final=lambda t, lang, sid: ev(("final", (t, lang, sid))),
            on_translation=lambda t, lang, s, c, r, sid: ev(("translation", (t, lang, s, c, r, sid))),
            on_provisional=lambda t, lang: ev(("provisional", (t, lang))),
            on_assist=lambda t, s, f: ev(("assist", (t, s, f))),
            on_answer_start=lambda q: ev(("answer_start", (q,))),
            on_answer_delta=lambda t: ev(("answer_delta", (t,))),
            on_answer=lambda r: ev(("answer", (r,))),
            on_mic_partial=lambda t: ev(("mic_partial", (t,))),
            on_mic_final=lambda t, lang, sid: ev(("mic_final", (t, lang, sid))),
            on_mic_translation=lambda t, lang, s, c, r, sid: ev(("mic_translation", (t, lang, s, c, r, sid))),
            on_status=lambda m: ev(("status", (m,))),
            on_idle=lambda s: ev(("idle", (s,))),
        )
        error = pipeline.check_backend()
        if error is None:
            try:
                pipeline.start()  # undoes itself on failure
                self.pipeline = pipeline
            except Exception as e:  # noqa: BLE001
                error = f"启动失败: {e}"
                log_ui_error("pipeline start")
                try:
                    owned_procs.stop_owned()  # give the GPU back: nothing will use it
                except Exception:  # noqa: BLE001 - the error above is the one to show
                    log_ui_error("stop model servers after a failed start")
        self.events.put(("started", (error,)))

    def _do_stop(self, message: str = "已停止，显存已释放") -> None:
        """Stop the session, then the model servers this app started, so they
        give the GPU memory back while the window stays open."""
        from interpreter import owned_procs

        try:
            if self.pipeline:
                self.pipeline.stop()
        except Exception as e:  # noqa: BLE001 - the servers still have to go
            log_ui_error("pipeline stop")
            message = f"⚠ 停止时出错: {e}"
        try:
            if not owned_procs.stop_owned():
                message = "⚠ 识别已停止，但有模型服务未能退出，请关闭窗口"
        except Exception as e:  # noqa: BLE001 - the button must come back
            log_ui_error("stop model servers")
            message = f"⚠ 关闭模型服务时出错，请关闭窗口: {e}"
        self.events.put(("stopped", (message,)))

    def _set_busy(self, state: str, msg: str) -> None:
        self._busy = True
        self._set_state(state)
        self.status_var.set(msg)

    def _on_close(self) -> None:
        if self.pipeline and self.pipeline.running:
            self.pipeline.stop()
        self.root.destroy()

    # -- event marshalling (worker threads -> Tk main thread) -----------------

    def _drain_events(self) -> None:
        # One failing event must never end the drain: the reschedule below is
        # the only thing keeping the window alive. An escaped exception here
        # once froze the transcript mid-interview while the pipeline (and the
        # meeting log) kept running and the stop button stopped responding.
        try:
            for _ in range(DRAIN_BATCH):
                try:
                    kind, args = self.events.get_nowait()
                except queue.Empty:
                    break
                try:
                    getattr(self, f"_ev_{kind}")(*args)
                except Exception:  # noqa: BLE001 - logged, the UI keeps going
                    self._report_ui_error(f"event {kind}")
        finally:
            self.root.after(50, self._drain_events)

    def _report_ui_error(self, where: str) -> None:
        """Append the traceback to logs/gui-errors.log (pythonw has no
        stderr) and say so in the status bar."""
        log_ui_error(where)
        try:
            self.status_var.set(f"⚠ 界面更新出错（{where}），已记录到 {GUI_ERROR_LOG.name}，字幕继续")
        except Exception:  # noqa: BLE001 - the status bar itself may be the problem
            pass

    def _ev_started(self, error: str | None) -> None:
        self._busy = False
        if error:
            self._set_state("idle")
            self.status_var.set(f"⚠ {error}")
            return
        self._started_at = time.monotonic()
        self._set_state("running")

    def _ev_stopped(self, message: str = "已停止") -> None:
        self._busy = False
        self.pipeline = None
        self._started_at = None
        self._set_state("idle")
        self.status_var.set(message)

    def _ev_partial(self, text: str) -> None:
        self.timeline.partial(OTHER, text)

    def _ev_provisional(self, text: str, lang: str) -> None:
        self.timeline.provisional(OTHER, text)

    def _ev_final(self, text: str, lang: str, seg_id: int) -> None:
        self.timeline.final(OTHER, text, seg_id)

    def _ev_translation(self, text: str, lang: str, latency_s: float, corrected: str, raw: str,
                        seg_id: int) -> None:
        self.timeline.translation(seg_id, text, latency_s, corrected, raw, OTHER)

    def _ev_mic_partial(self, text: str) -> None:
        self.timeline.partial(ME, text)

    def _ev_mic_final(self, text: str, lang: str, seg_id: int) -> None:
        self.timeline.final(ME, text, seg_id)

    def _ev_mic_translation(self, text: str, lang: str, latency_s: float, corrected: str, raw: str,
                            seg_id: int) -> None:
        self.timeline.translation(seg_id, text, latency_s, corrected, raw, ME)

    def _ev_assist(self, text: str, latency_s: float, is_final: bool) -> None:
        self.panel.assist(text, latency_s, is_final)

    def _ev_answer_start(self, question: str) -> None:
        self.panel.answer_start(question)

    def _ev_answer_delta(self, text: str) -> None:
        self.panel.answer_delta(text)

    def _ev_answer(self, reply) -> None:
        self.panel.answer(reply)

    def _ev_status(self, msg: str) -> None:
        self.status_var.set(msg)

    def _ev_idle(self, idle_s: float) -> None:
        """The other side has been silent for a long time: the call is over."""
        if self._busy or not (self.pipeline and self.pipeline.running):
            return
        message = f"对方 {idle_s / 60:.0f} 分钟没有说话，已自动停止并释放显存"
        self._set_busy("stopping", "自动停止中 ...")
        threading.Thread(target=self._do_stop, args=(message,), daemon=True).start()

    # -- user files -----------------------------------------------------------

    def _open_file(self, which: str) -> None:
        """Open the glossary, the meeting background or the interview-material folder."""
        from ekb.runtime.direct_common import ROOT
        from interpreter.background import BACKGROUND_PATH
        from interpreter.glossary import GLOSSARY_PATH

        target, done = {
            "glossary": (GLOSSARY_PATH, "词表已打开，保存后下一句翻译就生效"),
            "background": (BACKGROUND_PATH, "背景资料已打开，保存后下一次分析就生效"),
            "sessions": (ROOT / "ekb" / "sessions", "面试材料文件夹已打开，新建或修改后在设置里重新选择"),
        }[which]
        try:
            if which == "sessions":
                Path(target).mkdir(exist_ok=True)
            os.startfile(str(target))
            self.status_var.set(done)
        except OSError as e:
            self.status_var.set(f"打开失败: {e}")

    def _clear_transcript(self) -> None:
        self.timeline.clear()
        self.panel.clear()


def _device_map(default_label: str, lister) -> dict[str, int | None]:
    devices: dict[str, int | None] = {default_label: None}
    try:
        for idx, name in lister():
            devices[f"{name}  [{idx}]"] = idx
    except Exception:  # noqa: BLE001 - the device list is a convenience only
        log_ui_error("list audio devices")
    return devices


def _session_files() -> dict[str, str]:
    """Label -> path for ekb/sessions/*.md, newest first, then 'no material'."""
    from ekb.runtime.direct_common import ROOT

    folder = ROOT / "ekb" / "sessions"
    files = sorted(folder.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True) if folder.is_dir() else []
    return {**{p.stem: str(p) for p in files}, NO_SESSION_LABEL: ""}


def log_ui_error(where: str) -> None:
    """Write the current exception's traceback to GUI_ERROR_LOG."""
    try:
        GUI_ERROR_LOG.parent.mkdir(parents=True, exist_ok=True)
        with GUI_ERROR_LOG.open("a", encoding="utf-8") as f:
            f.write(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')} {where}\n{traceback.format_exc()}\n")
    except OSError:
        pass


def main() -> None:
    try:  # crisp text on high-DPI screens instead of a blurry bitmap stretch
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:  # noqa: BLE001 - not Windows, or too old: Tk still runs
        pass
    root = tk.Tk()
    # Any other Tk callback (button, after) that raises: record it too.
    root.report_callback_exception = lambda *exc: log_ui_error("tk callback")
    InterpreterGui(root)
    root.mainloop()


if __name__ == "__main__":
    main()
