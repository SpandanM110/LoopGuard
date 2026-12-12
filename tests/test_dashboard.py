"""Headless Streamlit AppTest verification for app/dashboard.py across all 3 views."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_dashboard_three_views_hitl_kill_switch_and_benchmarks(tmp_path: Path) -> None:
    """UI-01..UI-10: Exercise live comparison, HITL pause/approve, kill switch, and 480-task benchmarks without exceptions."""
    import sys

    orig_main_mod = sys.modules.get("__main__")
    orig_main_dict = dict(orig_main_mod.__dict__) if orig_main_mod is not None else {}
    orig_argv = list(sys.argv)
    orig_sys_path = list(sys.path)
    try:
        dash_path = Path(__file__).resolve().parent.parent / "app" / "dashboard.py"
        at = AppTest.from_file(str(dash_path), default_timeout=20)
        at.session_state["hitl_db_path"] = str(tmp_path / "dash_hitl.db")
        at.run()
        assert not at.exception

        # 1. View 1: Live 3-policy comparison switches presets cleanly
        at.segmented_control(key="demo_preset").set_value(
            "Demo D: Polling State (Rules False-Stop, Adaptive Wins)"
        ).run()
        assert not at.exception
        assert len(at.metric) >= 9

        # 2. View 2: Approval Queue, Kill Switch & Durable State
        at.segmented_control(key="workspace_view").set_value(
            "Approval Queue, Kill Switch & Durable State"
        ).run()
        assert not at.exception

        # Launch destructive operation -> pauses before execution -> approve & resume
        at.button(key="launch_hitl_btn").click().run()
        assert not at.exception
        at.button(key="approve_resume_btn").click().run()
        assert not at.exception
        assert at.session_state["hitl_last_result"]["approval_status"] == "APPROVED"
        assert at.session_state["hitl_last_result"]["completed"] is True

        # Toggle kill switch on then off cleanly
        at.button(key="ks_activate_btn").click().run()
        assert not at.exception
        assert len(at.error) >= 1
        at.button(key="ks_deactivate_btn").click().run()
        assert not at.exception

        # 3. View 3: Benchmarks & Generalization displays canonical 480-task benchmark & honest OOD metrics
        at.segmented_control(key="workspace_view").set_value("Benchmarks & Generalization").run()
        assert not at.exception
        assert any("480 tasks" in sh.value for sh in at.subheader)
    finally:
        sys.argv[:] = orig_argv
        sys.path[:] = orig_sys_path
        if orig_main_mod is not None:
            sys.modules["__main__"] = orig_main_mod
            orig_main_mod.__dict__.clear()
            orig_main_mod.__dict__.update(orig_main_dict)
