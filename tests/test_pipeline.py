from collections import Counter

import pytest
from conftest import ScriptedJudge

from vlog_factory.jobs import JobStatus
from vlog_factory.pipeline import RunPaused
from vlog_factory.records import video_order
from vlog_factory.tracing import build_traces, record_status


def accepted(manifest, role):
    return [sid for sid, record in manifest.records.items() if record.accepted(role)]


def test_full_run(make):
    pipeline = make()
    manifest = pipeline.run()
    assert len(accepted(manifest, "image")) == len(accepted(manifest, "speech")) == 10
    assert set(accepted(manifest, "video")) == set(video_order(list(manifest.records), 42)[:3])
    assert len(manifest.jobs) == 2 + 1 + 2
    for sid in accepted(manifest, "video"):
        record = manifest.records[sid]
        assert record.accepted("video").source_key == record.accepted("image").object_key


def test_narration_is_never_changed(make):
    judge = ScriptedJudge({("speech", "scene-001", 1)})
    pipeline = make(judge=judge)
    first, second = pipeline.run().records["scene-001"].assets["speech"]
    assert first.prompt == second.prompt == pipeline.scenes["scene-001"].narration_text
    assert second.settings["speed"] < first.settings["speed"]


def test_retry_uses_the_fix_and_a_new_seed(make):
    first, second = (
        make(judge=ScriptedJudge({("image", "scene-002", 1)})).run().records["scene-002"].assets["image"]
    )
    assert (first.state, second.state) == ("rejected", "accepted")
    assert "Show the tail." in second.prompt and first.seed != second.seed
    assert first.object_key != second.object_key


def test_two_retries_then_rejected_and_video_moves_to_the_next_scene(make):
    order = video_order([f"scene-{n:03d}" for n in range(1, 11)], 42)
    reject = {("image", order[0], n) for n in (1, 2, 3)} | {("video", order[1], n) for n in (1, 2, 3)}
    manifest = make(judge=ScriptedJudge(reject)).run()
    assert len(manifest.records[order[0]].assets["image"]) == 3
    assert "video" not in manifest.records[order[0]].assets
    assert set(accepted(manifest, "video")) == set(order[2:5])
    assert [record_status(manifest, sid) for sid in order[:3]] == ["rejected", "rejected", "done"]


def test_preempted_job_resubmits_only_unfinished_work(make):
    pipeline = make(interrupt={1: 2})
    manifest = pipeline.run()
    jobs = [job for job in manifest.jobs.values() if job.role == "image"]
    assert [job.outcome for job in jobs] == ["preempted", "completed", "completed"]
    assert set(jobs[2].work_keys) == set(jobs[0].work_keys[2:])
    assert all(len(record.assets["image"]) == 1 for record in manifest.records.values())
    assert set(Counter(pipeline.backend.generation_log).values()) == {1}


def test_repeated_job_failures_pause_the_run(make):
    with pytest.raises(RunPaused, match="preempted"):
        make(interrupt=dict.fromkeys(range(1, 20), 0)).run()
    assert len(accepted(make().run(), "video")) == 3


def test_a_failed_job_pauses_at_once_and_resume_tries_again(make):
    pipeline = make()
    work = pipeline.backend._work
    pipeline.backend._work = lambda *a: JobStatus(state="failed", billed_s=60, detail="out of memory")
    with pytest.raises(RunPaused, match="out of memory"):
        pipeline.run()
    assert len(pipeline.manifest.jobs) == 2, "a broken worker must not be resubmitted"
    pipeline.backend._work = work
    assert len(accepted(make().run(), "video")) == 3


def test_a_job_that_crashes_after_saving_everything_still_counts(make):
    pipeline = make()
    work = pipeline.backend._work
    pipeline.backend._work = lambda *a: work(*a).model_copy(update={"state": "failed"})
    manifest = pipeline.run()
    assert len(accepted(manifest, "video")) == 3 and len(manifest.jobs) == 5


def test_stop_after_runs_one_stage_at_a_time(make):
    assert {j.role for j in make().run(stop_after="image").jobs.values()} == {"image"}
    assert {j.role for j in make().run(stop_after="speech").jobs.values()} == {"image", "speech"}
    assert len(accepted(make().run(), "video")) == 3


def test_pricing_can_change_on_resume(make):
    make().run(stop_after="image")
    jobs = make(pricing="on-demand").run().jobs.values()
    assert {(j.role, j.pricing) for j in jobs} == {
        ("image", "spot"),
        ("speech", "on-demand"),
        ("video", "on-demand"),
    }


def test_budget_stops_before_submitting_and_can_be_raised(make):
    with pytest.raises(RunPaused, match="Budget stop"):
        make(gpu_budget_usd=0.6).run()
    stopped = make(gpu_budget_usd=0.6)
    assert {job.role for job in stopped.manifest.jobs.values()} == {"image", "speech"}
    assert stopped.manifest.gpu_usd <= 0.6
    assert len(accepted(make(gpu_budget_usd=5).run(), "video")) == 3


def test_changed_settings_need_a_new_run(make):
    make().run()
    with pytest.raises(ValueError, match="new run ID"):
        make(video_count=4)


def test_only_one_process_can_drive_a_run(make):
    with make().store.lock(), pytest.raises(RuntimeError, match="Another process"):
        make().run()


def test_newest_manifest_wins(make):
    pipeline = make()
    pipeline.run()
    version = pipeline.manifest.version
    pipeline.store.path.unlink()
    assert make().manifest.version == version


def test_trace_costs_add_up_to_the_job_costs(make):
    judge = ScriptedJudge({("image", "scene-003", 1), ("video", "scene-002", 1)})
    manifest = make(judge=judge, interrupt={2: 1}).run()
    traces = build_traces(manifest)
    assert sum(t["gpu_usd"] for t in traces.values()) == pytest.approx(manifest.gpu_usd)
    assert sum(t["llm_usd"] for t in traces.values()) == pytest.approx(0.001 * len(judge.calls))
    for trace in traces.values():
        for attempt in trace["attempts"]:
            made = [job["generation_s"] for job in attempt["jobs"] if job["generation_s"]]
            assert made == [attempt["gen_s"]]
