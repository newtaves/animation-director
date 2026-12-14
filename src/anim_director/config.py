"""App configuration. Reads .env from the anim-director project (self-contained)."""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(PROJECT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM (Fireworks AI)
    fireworks_api_key: str = ""
    fireworks_model: str = "accounts/fireworks/models/glm-5p3-flash"
    # GLM 5.3 Flash is multimodal: vision QA (still-frame review) uses the same model
    # by default. Override with VISION_MODEL if you want a dedicated vision model.
    vision_model: str = "accounts/fireworks/models/glm-5p3-flash"
    fireworks_temperature: float = 0.7
    fireworks_max_tokens: int = 65536
    fireworks_top_k: int = 40
    llm_timeout: int = 420

    # Research web search. Tavily is used whenever a key is present (fast, LLM-ready
    # snippets); Exa is the second choice; keyless ddgs scraping is the last resort.
    # Set TAVILY_API_KEY / EXA_API_KEY in the environment or anim-director/.env.
    # ANIM_SEARCH_OFFLINE=1 disables search.
    tavily_api_key: str = ""
    tavily_search_depth: str = "basic"
    exa_api_key: str = ""

    # Storage
    jobs_dir: Path = PROJECT_DIR / "jobs"
    db_filename: str = "checkpoints.sqlite"

    # Media
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"
    voice: str = "en-US-AndrewNeural"
    voice_rate: str = "+6%"
    sample_rate: int = 44100
    width: int = 1080
    height: int = 1920
    fps: int = 30
    tail: float = 2.5  # silent seconds appended after the voiceover ends

    # Tiny mode (fast e2e / tests)
    tiny_width: int = 270
    tiny_height: int = 480
    tiny_fps: int = 12

    # HITL
    max_revisions: int = 3
    # gates that auto-approve by default (review fatigue relief). Stages NOT listed
    # here always pause for a human: script, qa (visuals), mux (final).
    # "all" and "none" are accepted too; a job can override via `anim new --auto`.
    auto_approve: str = "research,voice,audio,render"
    web_host: str = "127.0.0.1"
    web_port: int = 8765
    lock_stale_seconds: int = 1800

    # QA: vision critic looks at one still per scene; failures loop back to the
    # owning stage (shot_list for concept fixes, storyboard for code fixes).
    qa_max_rounds: int = 3

    # Telemetry cost estimation ($ per 1M tokens). Set to your Fireworks plan's
    # rates to get cost estimates in `anim telemetry` (0 = tokens only, no $).
    price_input_per_m: float = 0.0
    price_output_per_m: float = 0.0

    def dims(self, tiny: bool) -> tuple[int, int, int]:
        if tiny:
            return self.tiny_width, self.tiny_height, self.tiny_fps
        return self.width, self.height, self.fps


@lru_cache
def get_settings() -> Settings:
    return Settings()
