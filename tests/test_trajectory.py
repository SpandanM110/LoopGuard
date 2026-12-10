"""Unit tests for trajectory recording, hashing, JSONL persistence, and replay."""

from pathlib import Path

from loopguard.monitoring.trajectory import TrajectoryRecorder, compute_observation_hash


def test_observation_hash_is_deterministic() -> None:
    h1 = compute_observation_hash({"records": [1, 2], "page": 1}, error=None)
    h2 = compute_observation_hash({"page": 1, "records": [1, 2]}, error=None)
    h3 = compute_observation_hash({"page": 2, "records": [1, 2]}, error=None)
    assert h1 == h2
    assert h1 != h3


def test_trajectory_record_save_load_and_replay(tmp_path: Path) -> None:
    recorder = TrajectoryRecorder(task_id="t_001", task="Fetch active records", max_budget=5)
    ev1 = recorder.record_step(
        tool_name="query_records",
        arguments={"status": "active", "page": 1},
        observation={"records": [{"id": "1"}]},
        progress_delta=1.0,
    )
    ev2 = recorder.record_step(
        tool_name="query_records",
        arguments={"status": "active", "page": 2},
        observation={"records": [{"id": "2"}]},
        progress_delta=1.0,
        task_completed=True,
    )

    assert ev1.step == 1
    assert ev2.step == 2
    assert recorder.trajectory.completed is True
    assert len(recorder.replay()) == 2

    jsonl_path = tmp_path / "trajectories.jsonl"
    TrajectoryRecorder.save_trajectories_jsonl([recorder.trajectory], jsonl_path)
    loaded = TrajectoryRecorder.load_trajectories_jsonl(jsonl_path)

    assert len(loaded) == 1
    assert loaded[0].task_id == "t_001"
    assert len(loaded[0].events) == 2
    assert loaded[0].events[0].observation_hash == ev1.observation_hash
