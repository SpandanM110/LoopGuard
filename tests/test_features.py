"""Unit tests for task-aware progress feature extraction."""

from loopguard.features.extractor import FeatureExtractor
from loopguard.monitoring.trajectory import TrajectoryRecorder


def test_features_distinguish_repeated_loop_from_pagination() -> None:
    extractor = FeatureExtractor(window_size=5)

    # Identical loop
    loop_rec = TrajectoryRecorder(task_id="loop_1", task="Get records", max_budget=10)
    loop_rec.record_step("query_records", {"page": 1}, {"records": [1, 2]}, progress_delta=2.0)
    loop_rec.record_step("query_records", {"page": 1}, {"records": [1, 2]}, progress_delta=0.0)
    loop_features = extractor.extract(loop_rec.trajectory)

    assert loop_features.repeated_action_count == 1
    assert loop_features.identical_argument_ratio == 1.0
    assert loop_features.identical_observation_ratio == 1.0
    assert loop_features.steps_since_progress == 1

    # Legitimate pagination
    page_rec = TrajectoryRecorder(task_id="page_1", task="Get records", max_budget=10)
    page_rec.record_step("query_records", {"page": 1}, {"records": [1, 2]}, progress_delta=2.0)
    page_rec.record_step("query_records", {"page": 2}, {"records": [3, 4]}, progress_delta=2.0)
    page_features = extractor.extract(page_rec.trajectory)

    assert page_features.repeated_action_count == 0
    assert page_features.same_tool_different_args_count == 1
    assert page_features.identical_observation_ratio == 0.5
    assert page_features.steps_since_progress == 0
    assert page_features.progress_trend > 0


def test_features_track_consecutive_errors_and_budget() -> None:
    extractor = FeatureExtractor()
    rec = TrajectoryRecorder(task_id="err_1", task="Call API", max_budget=6)
    rec.record_step("unstable_api", {"request_id": "r1"}, None, error="503", progress_delta=0.0)
    rec.record_step("unstable_api", {"request_id": "r1"}, None, error="503", progress_delta=0.0)
    features = extractor.extract(rec.trajectory)

    assert features.consecutive_errors == 2
    assert features.remaining_budget == 4
    assert features.last_error == "503"
