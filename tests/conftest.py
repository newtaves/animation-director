import os
import sys
from pathlib import Path

os.environ["ANIM_FAKE_LLM"] = "1"
os.environ["ANIM_FAKE_TTS"] = "1"
os.environ["ANIM_SEARCH_OFFLINE"] = "1"  # tests never hit Tavily/ddgs or spend credits
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

import pytest

from anim_director.config import Settings


@pytest.fixture
def settings(tmp_path) -> Settings:
    s = Settings(jobs_dir=tmp_path / "jobs", lock_stale_seconds=5)
    return s


@pytest.fixture
def store(settings):
    from anim_director.store import JobStore
    return JobStore(settings)


@pytest.fixture
def runner(store, settings):
    from anim_director.runner import Runner
    return Runner(store, settings, fake_llm=True, use_fake_tts=True)
