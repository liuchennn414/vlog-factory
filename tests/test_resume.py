"""Kill the process at every saved step, restart it, and check nothing is paid for twice."""

from collections import Counter

import pytest
from conftest import ScriptedJudge

REJECT = {("image", "scene-003", 1), ("speech", "scene-004", 1), ("video", "scene-002", 1)}
INTERRUPT = {1: 2}


class Killed(BaseException):
    """Not an Exception, so no handler in the code can swallow it, like a real kill."""


def outcome(manifest):
    return {
        sid: {role: [(a.work_key, a.state, a.gen_s) for a in tries] for role, tries in r.assets.items()}
        for sid, r in manifest.records.items()
    }


def kill_at(target):
    seen = 0

    def checkpoint(name):
        nonlocal seen
        seen += 1
        if seen == target:
            raise Killed(name)

    return checkpoint


def test_kill_at_every_checkpoint(make):
    names = []
    whole = make("whole", judge=ScriptedJudge(REJECT), interrupt=INTERRUPT, checkpoint=names.append)
    expected = outcome(whole.run())
    assert {"intent_saved", "job_created", "job_id_saved", "job_ended", "verdict_saved"} <= set(names)

    for step in range(1, len(names) + 1):
        folder = f"kill-{step}"
        before, after = ScriptedJudge(REJECT), ScriptedJudge(REJECT)
        with pytest.raises(Killed):
            make(folder, judge=before, interrupt=INTERRUPT, checkpoint=kill_at(step)).run()
        resumed = make(folder, judge=after, interrupt=INTERRUPT)
        manifest = resumed.run()
        where = f"killed at step {step} ({names[step - 1]})"
        assert outcome(manifest) == expected, where
        assert set(Counter(resumed.backend.generation_log).values()) == {1}, where
        assert len(resumed.backend.jobs) == len(manifest.jobs) == len(whole.manifest.jobs), where
        assert not set(before.calls) & set(after.calls), where


def test_resuming_a_finished_run_does_nothing(make):
    make().run()
    judge = ScriptedJudge()
    again = make(judge=judge)
    jobs, files = again.backend.jobs, again.backend.generation_log
    again.run()
    assert again.backend.jobs == jobs and again.backend.generation_log == files and not judge.calls


def test_kill_in_the_middle_of_a_job(make):
    pipeline = make(limit=5)
    put, made = pipeline.storage.put, []

    def put_then_die(key, data):
        put(key, data)
        made.append(key) if key.endswith("metrics.json") else None
        if len(made) == 3:
            raise Killed(key)

    pipeline.storage.put = put_then_die
    with pytest.raises(Killed):
        pipeline.run()
    resumed = make(limit=5)
    manifest = resumed.run()
    attempts = [a for r in manifest.records.values() for tries in r.assets.values() for a in tries]
    assert Counter(resumed.backend.generation_log) == Counter(a.object_key for a in attempts)
    assert all(a.gen_s for a in attempts)
