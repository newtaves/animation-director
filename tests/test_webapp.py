"""Web app endpoints over a fake tiny job."""
import time

import pytest
from fastapi.testclient import TestClient

from anim_director.webapp import app


@pytest.fixture
def client(runner, store, settings, monkeypatch):
    from anim_director.webapp import app
    app.state.settings = settings  # point web endpoints at the tmp jobs dir
    # keep web tests off the real network: research retries throttled ddgs backends
    monkeypatch.setattr("anim_director.nodes.stages.web_search", lambda t, per_query=5, **kw: [])
    job_id = store.create("web fixture", tiny=True, auto="none")
    runner.start(job_id)
    yield TestClient(app), job_id
    app.state.settings = None


def test_dashboard_lists_job(client):
    c, job_id = client
    r = c.get("/")
    assert r.status_code == 200 and job_id in r.text


def test_job_page_shows_review(client):
    c, job_id = client
    r = c.get(f"/jobs/{job_id}")
    assert r.status_code == 200
    assert "Review" in r.text and "facts" in r.text


def test_status_api(client):
    c, job_id = client
    j = c.get(f"/jobs/{job_id}/status").json()
    assert j["review"]["stage"] == "research"


def test_artifact_serving_and_edit_validation(client):
    c, job_id = client
    assert c.get(f"/jobs/{job_id}/artifact/facts").status_code == 200
    assert c.get(f"/jobs/{job_id}/artifact/nope").status_code == 404
    bad = c.get(f"/jobs/{job_id}/artifact/facts").text[:-2]
    r = c.post(f"/jobs/{job_id}/edit", data={"name": "facts", "content": bad})
    assert r.status_code == 400  # invalid JSON refused


def test_redo_via_web(client):
    c, job_id = client
    r = c.post(f"/jobs/{job_id}/redo", data={"stage": "research", "feedback": "redo it"})
    assert r.status_code == 200  # redirect followed
    for _ in range(240):
        time.sleep(0.25)
        if not c.get(f"/jobs/{job_id}/status").json()["running"]:
            break
    j = c.get(f"/jobs/{job_id}/status").json()
    assert j["review"]["stage"] == "research" and j["review"]["revision"] == 2
    assert "redo it" in c.get(f"/jobs/{job_id}").text
    # unknown stage refused
    r = c.post(f"/jobs/{job_id}/redo", data={"stage": "nope"})
    assert r.status_code == 400


def test_feedback_and_finish_via_web(client):
    c, job_id = client
    r = c.post(f"/jobs/{job_id}/action", data={"action": "feedback", "feedback": "add claims"})
    assert r.status_code == 200  # redirect followed
    for _ in range(240):
        time.sleep(0.25)
        if not c.get(f"/jobs/{job_id}/status").json()["running"]:
            break
    j = c.get(f"/jobs/{job_id}/status").json()
    assert j["review"]["stage"] == "research" and j["review"]["revision"] == 2
    for _ in range(16):
        j = c.get(f"/jobs/{job_id}/status").json()
        if j["finished"]:
            break
        c.post(f"/jobs/{job_id}/action", data={"action": "approve"})
        for _ in range(240):
            time.sleep(0.25)
            if not c.get(f"/jobs/{job_id}/status").json()["running"]:
                break
    j = c.get(f"/jobs/{job_id}/status").json()
    assert j["finished"], j
    assert c.get(f"/jobs/{job_id}/artifact/final").status_code == 200


def test_crashed_run_recovers_on_page_view(runner, store, settings):
    """Registry stuck at 'running' (crashed CLI run) must not hide the review UI;
    viewing the page heals the review payload and clears the running state."""
    job_id = store.create("crash web", tiny=True, auto="none")
    runner.start(job_id)                                  # parked at research gate
    state = store.load_state(job_id)
    state["review"] = None                                # simulate lost mirror write
    store.save_state(job_id, state)
    store.register(job_id, status="running")              # simulate crashed CLI run
    app.state.settings = settings                         # point endpoints at tmp jobs dir
    c = TestClient(app)
    j = c.get(f"/jobs/{job_id}/status").json()
    assert j["running"] is False and j["review"]["stage"] == "research"
    page = c.get(f"/jobs/{job_id}").text
    assert "Approve & continue" in page and "pipeline is working" not in page
    assert store.registry()["jobs"][job_id]["status"] == "review"
    app.state.settings = None
