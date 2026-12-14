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
    vision_model: str = "accounts/fireworks/models/llama4-maverick-instruct-basic"
    fireworks_temperature: float = 0.7
    fireworks_max_tokens: int = 65536
    fireworks_top_k: int = 40
    llm_timeout: int = 420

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
    web_host: str = "127.0.0.1"
    web_port: int = 8765
    lock_stale_seconds: int = 1800

    # QA
    qa_vision: bool = True
    qa_still_count: int = 6

    def dims(self, tiny: bool) -> tuple[int, int, int]:
        if tiny:
            return self.tiny_width, self.tiny_height, self.tiny_fps
        return self.width, self.height, self.fps


@lru_cache
def get_settings() -> Settings:
    return Settings()
