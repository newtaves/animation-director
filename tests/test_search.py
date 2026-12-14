"""Research search provider chain: Tavily -> Exa -> ddgs (all offline here)."""
from anim_director import telemetry
from anim_director.nodes import stages


def _rows(tag: str) -> list[dict]:
    return [{"title": tag, "body": "body", "url": f"https://example.com/{tag}", "query": "q"}]


def _wire(monkeypatch, tavily, exa, ddgs, calls):
    monkeypatch.setattr(stages, "_tavily_rows",
                        lambda t, n, k, d="basic": calls.append("tavily") or tavily)
    monkeypatch.setattr(stages, "_exa_rows",
                        lambda t, n, k: calls.append("exa") or exa)
    monkeypatch.setattr(stages, "_ddgs_rows",
                        lambda t, n: calls.append("ddgs") or ddgs)


def _providers(tmp_path):
    return [e.get("provider") for e in telemetry.read_events(tmp_path)
            if e.get("kind") == "search" and e.get("total") is not None]


def test_offline_env_returns_empty(monkeypatch):
    monkeypatch.setenv("ANIM_SEARCH_OFFLINE", "1")
    assert stages.web_search("topic", api_key="t", exa_key="e") == []


def test_tavily_is_preferred(monkeypatch, tmp_path):
    monkeypatch.delenv("ANIM_SEARCH_OFFLINE", raising=False)
    calls: list[str] = []
    _wire(monkeypatch, _rows("tavily"), _rows("exa"), _rows("ddgs"), calls)
    telemetry.bind_job(tmp_path)
    try:
        rows = stages.web_search("topic", api_key="t", exa_key="e")
    finally:
        telemetry.unbind_job()
    assert rows[0]["title"] == "tavily"
    assert calls == ["tavily"]              # Exa/ddgs are never touched
    assert _providers(tmp_path) == ["tavily"]


def test_exa_is_the_backup(monkeypatch, tmp_path):
    monkeypatch.delenv("ANIM_SEARCH_OFFLINE", raising=False)
    calls: list[str] = []
    _wire(monkeypatch, [], _rows("exa"), _rows("ddgs"), calls)
    telemetry.bind_job(tmp_path)
    try:
        rows = stages.web_search("topic", api_key="t", exa_key="e")
    finally:
        telemetry.unbind_job()
    assert rows[0]["title"] == "exa"
    assert calls == ["tavily", "exa"]
    assert _providers(tmp_path) == ["exa"]


def test_ddgs_is_the_last_resort(monkeypatch, tmp_path):
    monkeypatch.delenv("ANIM_SEARCH_OFFLINE", raising=False)
    calls: list[str] = []
    _wire(monkeypatch, [], [], _rows("ddgs"), calls)
    telemetry.bind_job(tmp_path)
    try:
        rows = stages.web_search("topic", api_key="t", exa_key="e")
    finally:
        telemetry.unbind_job()
    assert rows[0]["title"] == "ddgs"
    assert calls == ["tavily", "exa", "ddgs"]
    assert _providers(tmp_path) == ["ddgs"]


def test_no_keys_skips_paid_providers(monkeypatch, tmp_path):
    monkeypatch.delenv("ANIM_SEARCH_OFFLINE", raising=False)
    calls: list[str] = []
    _wire(monkeypatch, _rows("tavily"), _rows("exa"), _rows("ddgs"), calls)
    telemetry.bind_job(tmp_path)
    try:
        rows = stages.web_search("topic", api_key="", exa_key="")
    finally:
        telemetry.unbind_job()
    assert rows[0]["title"] == "ddgs"
    assert calls == ["ddgs"]                # no key -> no paid API call
