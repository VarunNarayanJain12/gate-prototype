"""App settings and the YAML face policy."""
from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.face.policy import DecisionPolicy, Thresholds
from app.core.face.quality import QualityConfig
from app.db.session import DEFAULT_DB_URL

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Environment overrides use the GATE_ prefix, e.g. GATE_DB_URL."""

    model_config = SettingsConfigDict(env_prefix="GATE_")
    db_url: str = DEFAULT_DB_URL
    data_dir: Path = ROOT / "data"
    models_dir: Path = ROOT / "models"
    config_dir: Path = ROOT / "config"
    access_code: str = ""                # when set, the whole site asks for it (see app/access.py)
    preload_plate_models: bool = False   # server sets GATE_PRELOAD_PLATE_MODELS=true: no slow first scan


class EnrollmentConfig(BaseModel):
    min_photos: int = 5
    duplicate_identity_threshold: float = 0.6
    max_upload_mb: int = 15


class AggregationConfig(BaseModel):
    mode: str = "topk_mean"
    k: int = 2


class ThresholdConfig(BaseModel):
    accept: float
    review: float
    min_margin: float


class ScanConfig(BaseModel):
    max_upload_mb: int = 15
    snapshot_max_side: int = 1280


class FacePolicy(BaseModel):
    version: int = 1
    timezone: str = "Africa/Harare"
    quality: dict = Field(default_factory=dict)
    aggregation: AggregationConfig = AggregationConfig()
    thresholds: dict[str, ThresholdConfig] = Field(default_factory=dict)
    enrollment: EnrollmentConfig = EnrollmentConfig()
    scan: ScanConfig = ScanConfig()

    @property
    def version_label(self) -> str:
        return f"face-policy-v{self.version}"

    def quality_config(self) -> QualityConfig:
        q = dict(self.quality)
        if "brightness_range" in q:
            q["brightness_range"] = tuple(q["brightness_range"])
        return QualityConfig(**q)

    def decision_policy(self) -> DecisionPolicy:
        return DecisionPolicy(
            {name: Thresholds(t.accept, t.review, t.min_margin) for name, t in self.thresholds.items()},
            self.version_label,
        )


def load_face_policy(config_dir: Path) -> FacePolicy:
    path = config_dir / "face_policy.yaml"
    return FacePolicy(**yaml.safe_load(path.read_text(encoding="utf-8")))
