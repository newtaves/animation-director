"""JobStore: registry, artifact hashing, lock behaviour."""
import json

import pytest

from anim_director.utils import sha256_file


def test_create_and_register(store):
    job_id = store.create("topic x", tiny=True)
    reg = store.registry()["jobs"][job_id]
    assert reg["topic"] == "topic x" and reg["tiny"] is True and reg["job_id"] == job_id
    assert store.artifacts_dir(job_id).is_dir()   # state.json only appears after the first run
    assert store.artifacts_dir(job_id).is_dir()


def test_invalid_ids_rejected(store):
    with pytest.raises(ValueError):
        store.dir("../escape")
    with pytest.raises(ValueError):
        store.artifact_path("x" * 10, "bad name!")


def test_record_artifact_hashes_and_revisions(store, runner, tmp_path):
    job_id = store.create("hash test")
    runner.start(job_id)
    state = store.load_state(job_id)
    entry = state["artifacts"]["facts"]
    assert entry["revision"] == 1 and len(entry["sha256"]) == 64
    assert sha256_file(entry["path"]) == entry["sha256"]
    # same hash -> not changed; modified -> changed
    assert store.artifact_changed(job_id, state, "facts") is False
    p = entry["path"]
    json.dump({"claims": [], "guardrails": [], "verified": False}, open(p, "w"))
    assert store.artifact_changed(job_id, store.load_state(job_id), "facts") is True


def test_lock_excludes_second_writer(store, runner):
    job_id = store.create("lock test")
    with store.lock(job_id):
        with pytest.raises(RuntimeError, match="busy"):
            with store.lock(job_id):
                pass
