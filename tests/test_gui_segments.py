"""GUI widgets: the timeline attaches translations by segment id (a translation
that arrives after the NEXT final still lands in its own block, and a corrected
source replaces the right line); the answer panel replaces a streamed outline
with the final one; settings survive bad files and vanished options; one
failing event never stops the event drain."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

tk = pytest.importorskip("tkinter")


@pytest.fixture(scope="module")
def _tk():
    # One Tk interpreter for the module: creating one per test sometimes fails
    # to find init.tcl on Windows when the whole suite runs.
    try:
        r = tk.Tk()
    except tk.TclError as e:  # no display
        pytest.skip(f"Tk unavailable: {e}")
    r.withdraw()
    yield r
    r.destroy()


@pytest.fixture
def root(_tk):
    frame = tk.Frame(_tk)
    yield frame
    frame.destroy()


@pytest.fixture
def timeline(root):
    from ui.timeline import Timeline

    return Timeline(root)


def block(who: str, src: str) -> str:
    return f"{who}  t\n{src}\n"


def test_late_translation_lands_in_its_own_block(timeline):
    from ui.timeline import OTHER

    timeline.final(OTHER, "hello", 1, "t")
    timeline.final(OTHER, "hello", 2, "t")           # identical text, next segment
    timeline.partial(OTHER, "and now")               # live block below both
    timeline.translation(2, "你好二", 1.0, "hello", "hello")
    timeline.translation(1, "你好一", 2.5, "hello", "hello")
    assert timeline.plain() == (
        block("对方", "hello") + "你好一   2.5s\n"
        + block("对方", "hello") + "你好二   1.0s\n"
        + "对方  正在说\nand now\n"
    )


def test_correction_promotes_the_right_source_line(timeline):
    from ui.timeline import OTHER

    timeline.final(OTHER, "for the swims I would", 1, "t")
    timeline.final(OTHER, "next question", 2, "t")
    timeline.translation(1, "对于 SWMS 我会", 1.0, "for the SWMS I would", "for the swims I would")
    assert timeline.plain() == (
        block("对方", "for the SWMS I would") + "原: for the swims I would\n对于 SWMS 我会   1.0s\n"
        + block("对方", "next question")
    )


def test_correction_after_previous_late_translation(timeline):
    # Segment 2's start mark sits where segment 1's late translation is
    # inserted; the correction of 2 must still rewrite 2's own line.
    from ui.timeline import OTHER

    timeline.final(OTHER, "one", 1, "t")
    timeline.final(OTHER, "twoo", 2, "t")
    timeline.translation(1, "一", 1.0, "one", "one")
    timeline.translation(2, "二", 1.0, "two", "twoo")
    assert timeline.plain() == (
        block("对方", "one") + "一   1.0s\n" + block("对方", "two") + "原: twoo\n二   1.0s\n"
    )


def test_lanes_interleave_and_keep_their_own_style(timeline):
    from ui.timeline import ME, OTHER

    timeline.final(OTHER, "question", 1, "t")
    timeline.final(ME, "answer", 2, "t")
    timeline.translation(1, "问题", 1.0)
    timeline.translation(2, "回答", 1.0, lane=OTHER)  # the block's own lane wins
    assert timeline.plain() == block("对方", "question") + "问题   1.0s\n" + block("我", "answer") + "回答   1.0s\n"
    assert "src_me" in timeline.text.tag_names("5.0")
    assert "dst_me" in timeline.text.tag_names("6.0")


def test_unknown_segment_appends_at_end(timeline):
    from ui.timeline import OTHER

    timeline.final(OTHER, "a", 1, "t")
    timeline.translation(99, "乙", 1.0)
    assert timeline.plain() == block("对方", "a") + "乙   1.0s\n"


def test_clear_forgets_segments(timeline):
    from ui.timeline import OTHER

    timeline.final(OTHER, "a", 1, "t")
    timeline.clear()
    timeline.translation(1, "甲", 1.0)
    assert timeline.plain() == "甲   1.0s\n"


def test_streamed_answer_is_replaced_by_the_final_one(root):
    from ui.answer_panel import ANALYSIS, ANSWER, AnswerPanel

    panel = AnswerPanel(root)
    panel.set_pages([ANALYSIS, ANSWER])
    panel.show(ANALYSIS)
    panel.answer_start("Why this role?")
    assert panel.cue.cget("text")                       # the user is told it is their turn
    panel.answer_delta("- draft one\n- dra")
    reply = SimpleNamespace(question="Why this role?", answer="- point one\n- point two",
                            notes="", model="m", ttft=0.5, seconds=1.5)
    panel.answer(reply)
    text = panel._pages[ANSWER].text.get("1.0", "end-1c")
    assert text == "问  Why this role?\n- point one\n- point two\nm · 首词 0.5s · 完成 1.5s\n"
    assert panel.cue.cget("text") == ""
    assert panel._page == ANSWER                         # switched to the answer on the question


def test_settings_fall_back_when_a_saved_value_is_gone(tmp_path):
    from ui import settings as st

    options = st.Options(capture_devices=("默认扬声器", "Speakers [3]"), mic_devices=("默认麦克风",),
                         asr_models=("confucius", "cohere"), llm_models=("qwen3-4b",),
                         interview_models=("flash",), sessions=("jd", "（不用）"))
    defaults = st.Settings(capture_device="默认扬声器", mic_device="默认麦克风", asr_model="confucius",
                           mic_asr_model="confucius", llm_model="qwen3-4b", interview_model="flash",
                           session="jd")
    path = tmp_path / "gui-settings.json"
    assert st.load(defaults, options, path) == defaults            # no file yet
    path.write_text("{not json", encoding="utf-8")
    assert st.load(defaults, options, path) == defaults            # broken file
    saved = st.Settings(**{**defaults.__dict__, "capture_device": "Speakers [3]", "asr_model": "gone-model",
                           "interview": True})
    assert st.save(saved, path) is None
    loaded = st.load(defaults, options, path)
    assert loaded.capture_device == "Speakers [3]" and loaded.interview is True
    assert loaded.asr_model == "confucius"                         # removed model -> default
    path.write_text('{"tts": "yes", "user_name": 5}', encoding="utf-8")
    assert st.load(defaults, options, path) == defaults            # wrong types ignored


# -- event drain: one bad event must not freeze the window ----------------------

def test_drain_survives_a_failing_handler(tmp_path, monkeypatch):
    import queue

    import gui

    monkeypatch.setattr(gui, "GUI_ERROR_LOG", tmp_path / "gui-errors.log")
    rescheduled, handled = [], []

    class Root:
        def after(self, ms, fn):
            rescheduled.append(fn)

    class Status:
        def set(self, msg):
            handled.append(("status", msg))

    stub = type("Stub", (), {})()
    stub.root, stub.status_var, stub.events = Root(), Status(), queue.Queue()
    stub._ev_boom = lambda: 1 / 0
    stub._ev_ok = lambda x: handled.append(("ok", x))
    stub._report_ui_error = lambda where: gui.InterpreterGui._report_ui_error(stub, where)
    stub._drain_events = lambda: gui.InterpreterGui._drain_events(stub)
    for ev in [("ok", (1,)), ("boom", ()), ("ok", (2,))]:
        stub.events.put(ev)

    stub._drain_events()

    assert [h for h in handled if h[0] == "ok"] == [("ok", 1), ("ok", 2)]  # kept going
    assert len(rescheduled) == 1                                           # loop alive
    assert "ZeroDivisionError" in (tmp_path / "gui-errors.log").read_text(encoding="utf-8")
    assert any("界面更新出错" in m for k, m in handled if k == "status")
