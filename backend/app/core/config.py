from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "AutoFuse AI"
    environment: str = "development"
    api_v1_prefix: str = "/api/v1"
    frontend_origin: str = "http://localhost:3000"
    database_url: str = "postgresql+asyncpg://autofuse:autofuse@localhost:5432/autofuse"
    redis_url: str = "redis://localhost:6379/0"
    api_key: str = ""
    demo_mode: bool = True
    gpu_worker_url: str = ""
    gpu_worker_token: str = ""
    max_workload_elements: int = 65_536
    max_graph_nodes: int = 64
    max_request_bytes: int = 262_144
    max_repetitions: int = 5
    max_tuning_budget: int = 4
    max_threads: int = 4
    request_timeout_seconds: float = 20.0
    rate_limit_per_minute: int = 60
    log_level: str = "INFO"
    database_ssl_required: bool = False

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
