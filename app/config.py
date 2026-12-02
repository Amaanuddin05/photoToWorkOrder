"""
Pydantic-settings configuration for the siglip service.
All values read from environment variables / .env file.
No secrets are printed in repr or logs.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Database ──────────────────────────────────────────────────────────────
    DATABASE_URL: str = "postgresql://postgres:postgres@localhost:5432/wo_search"
    DB_SCHEMA: str = "public"
    DB_POOL_MIN_SIZE: int = 2
    DB_POOL_MAX_SIZE: int = 10
    DB_TIMEOUT_SECONDS: float = 10.0

    # ── TEI Dependencies ──────────────────────────────────────────────────────
    TEI_EMBED_URL: str = "http://tei-embed:80"
    TEI_RERANK_URL: str = "http://tei-rerank:80"
    TEI_API_KEY: str | None = None
    TEI_TIMEOUT_SECONDS: float = 10.0
    TEI_MAX_RETRIES: int = 2
    # Optional pin for the TEI embed model. Unset (default) = use whatever model TEI
    # serves: the catalog is re-embedded for it automatically (ServiceTextEmbedding).
    # Set = TEI must serve exactly this model, otherwise the service is not-ready.
    TEXT_EMBED_MODEL_ID: str | None = None
    # Optional label for the TEI rerank model (logged only when ENABLE_RERANKER=true).
    # Unset = the model id is read from the rerank container's /info.
    RERANK_MODEL_ID: str | None = None
    # Model of the ORIGINAL "WoService"."titleEmb"/"descEmb" columns (English stack and
    # WoSemanticSearch). They are only written when TEI serves this model with the
    # columns' dimension; otherwise they are left untouched.
    LEGACY_TEXT_MODEL_ID: str = "BAAI/bge-base-en-v1.5"

    # ── SigLIP Vision Model ───────────────────────────────────────────────────
    SIGLIP_MODEL_ID: str = "google/siglip2-base-patch16-224"
    SIGLIP_TORCH_THREADS: int | None = None
    SIGLIP_MAX_CONCURRENCY: int = 2
    SIGLIP_LRU_CACHE_SIZE: int = 256
    # On-demand SigLIP: weights are dropped after this many idle seconds and reloaded (~5 s)
    # by the next photo request. 0 = keep loaded forever. PRELOAD loads once at startup to fail fast.
    SIGLIP_IDLE_UNLOAD_SECONDS: int = 600
    SIGLIP_PRELOAD: bool = True
    # Keep a copy of each processed photo (app/data/photos/<sha256>.<ext>, de-duplicated) so the operator UI
    # can show it with the decision. DecisionLog.photoRef holds the file name.
    STORE_PHOTOS: bool = True
    SIGLIP_API_KEY: str | None = None
    SIGLIP_MAX_UPLOAD_BYTES: int | None = None
    SIGLIP_MAX_IMAGES_PER_REQUEST: int = 16
    SIGLIP_MAX_CANDIDATES_PER_REQUEST: int = 100

    # ── Pipeline Weights ──────────────────────────────────────────────────────
    PIPELINE_TEXT_DESC_WEIGHT: float = 0.7
    PIPELINE_TEXT_TOP_N: int = 10
    PIPELINE_IMAGE_TOP_N: int = 5
    PIPELINE_POOL_MAX: int = 10
    PIPELINE_RERANKER_TEMP: float = 1.0
    ENABLE_RERANKER: bool = True
    # Softmax temperature for bi-encoder mode (no cross-encoder reranker).
    # Lower values amplify score gaps: 0.04–0.08 recommended.
    PIPELINE_BIENCODER_TEMP: float = 0.06
    # Agreement bonus added to candidate score when text AND image both rank it #1.
    PIPELINE_BIENCODER_AGREE_BOOST: float = 0.05

    # ── Decision Thresholds ───────────────────────────────────────────────────
    DECISION_CONFIDENCE_THRESHOLD: float = 0.40
    DECISION_GAP_THRESHOLD: float = 0.10
    DECISION_NO_ACTION_FLOOR: float = 0.25
    DECISION_REQUIRE_AGREE: bool = False
    AUTO_CREATE_ENABLED: bool = False
    MIN_DESCRIPTION_WORDS: int = 3
    ALWAYS_DRAFT_SERVICES: str = (
        '["Emergency Response & Area Securing", '
        '"Emergency Reactive Cleaning (Spills, Vomit, Incidents)"]'
    )
    # ── Text Score Guard (Bi-encoder mode) ────────────────────────────────────
    # Global values (calibrated on BAAI/bge-base-en-v1.5); used for any model
    # without an entry in TEXT_GUARD_PROFILES.
    DECISION_TEXT_NO_ACTION_FLOOR: float = 0.40
    DECISION_TEXT_AUTO_MIN: float = 0.45
    DECISION_TEXT_GUARD_ENABLED: bool = True
    # Per-model guard values (the guard uses absolute cosine scores, whose scale
    # depends on the embedding model). JSON: {model_id: {"no_action_floor": x, "auto_min": y}}.
    # bge-m3 calibrated with scripts/calibrate_text_guard.py (EN + AR ground truth and
    # held-out sets): floor 0.35 keeps every real request above it; auto_min unchanged.
    TEXT_GUARD_PROFILES: str = '{"BAAI/bge-m3": {"no_action_floor": 0.35, "auto_min": 0.45}}'
    # Internal: when True (eval runs, which resolve the values up front), the
    # DECISION_TEXT_* values are used as-is and profiles are ignored.
    TEXT_GUARD_PINNED: bool = False
    # ── Safety near-tie ───────────────────────────────────────────────────────
    # A post that would be auto-created for a non-safety service goes to draft when a
    # safety-critical service is in the text top-3 within this text-score margin of the
    # top-1 AND in the photo top-K. 0 / empty list disables the rule.
    DECISION_SAFETY_SERVICES: str = (
        '["Emergency Response & Area Securing", '
        '"Emergency Reactive Cleaning (Spills, Vomit, Incidents)"]'
    )
    DECISION_SAFETY_NEAR_TIE_MARGIN: float = 0.02
    DECISION_SAFETY_IMAGE_TOP_K: int = 3
    # ── Text/photo agreement strictness (used when DECISION_REQUIRE_AGREE=true) ─
    #   strict   : photo top-1 == text top-1 (default)
    #   balanced : strict, OR text top-1 is in the photo top-K and leads text #2 by >= margin
    #   relaxed  : text top-1 is in the photo top-K
    # Eval runs can override it per run; the operator UI test form per request (ENABLE_UI only).
    DECISION_AGREE_MODE: str = "strict"
    DECISION_AGREE_TEXT_MARGIN: float = 0.05
    DECISION_AGREE_IMAGE_TOP_K: int = 3
    # ── Message-intent gate (issue / done / other) on bge-m3 embeddings ────────
    # done/other with prob >= INTENT_MIN_PROB -> no_action (no new work order). Off by default.
    # The classifier only runs when the live TEI model equals the one it was trained on.
    INTENT_ENABLED: bool = False
    INTENT_MODEL_PATH: str = "app/intent/intent_bge_m3.json"
    INTENT_MIN_PROB: float = 0.85
    # ── LLM review of low-confidence drafts (Claude, Anthropic API) ─────────────
    # Drafts with photo + description (not shadow / always-draft / safety) are sent to Claude, which picks a
    # candidate service; a high-confidence pick whose photo matches is promoted to auto_create.
    LLM_ENABLED: bool = False
    LLM_MODEL: str = "claude-sonnet-5-5"
    LLM_ALLOWED_MODELS: str = '["claude-sonnet-5-5", "claude-opus-5-5", "claude-haiku-5-5"]'
    # USD per million tokens (cache_read / cache_write default to 0.1x / 1.25x input when omitted)
    LLM_PRICING: str = ('{"claude-sonnet-5-5": {"input": 2.0, "output": 10.0, "cache_read": 0.10},'
                        ' "claude-opus-5-5": {"input": 4.0, "output": 20.0, "cache_read": 0.20},'
                        ' "claude-sonnet-5": {"input": 2.0, "output": 10.0},'
                        ' "claude-opus-5": {"input": 5.0, "output": 25.0},'
                        ' "claude-opus-4-8": {"input": 5.0, "output": 25.0},'
                        ' "claude-haiku-5-5": {"input": 0.10, "output": 0.50}}')
    LLM_TIMEOUT_SECONDS: float = 30.0
    # JSON list of service titles the LLM may suggest but never promote to auto_create: such posts stay drafts
    # for a human, e.g. '["Emergency Response & Area Securing"]'. Default [] = the LLM may promote any service
    # (ALWAYS_DRAFT_SERVICES still applies on top).
    LLM_ALWAYS_DRAFT_SERVICES: str = "[]"
    LLM_IMAGE_MAX_SIDE: int = 768
    # Also ask the LLM about the intent when the intent gate is unsure: it predicted done/other below
    # INTENT_MIN_PROB (so it did not act), or it predicted issue with P(issue) below this value.
    INTENT_LLM_ISSUE_BELOW: float = 0.5
    ANTHROPIC_API_KEY: str | None = None   # never logged; also read from the process environment

    # ── Security & Auth ───────────────────────────────────────────────────────
    API_KEYS: str = ""          # comma-separated; empty = no auth required
    METRICS_API_KEY: str | None = None

    # ── Operational Limits ────────────────────────────────────────────────────
    MAX_UPLOAD_BYTES: int = 10 * 1024 * 1024   # 10 MB
    STORE_DESCRIPTION: bool = True
    ENABLE_DEBUG_ENDPOINTS: bool = False
    ENABLE_UI: bool = False

    # ── Evaluation Suite ──────────────────────────────────────────────────────
    ENABLE_EVAL: bool = False
    EVAL_MAX_ZIP_BYTES: int = 100 * 1024 * 1024                 # 100 MB max zip upload
    EVAL_MAX_TOTAL_UNCOMPRESSED_BYTES: int = 500 * 1024 * 1024  # 500 MB max uncompressed
    EVAL_MAX_IMAGE_COUNT: int = 1000                            # Max files in eval zip
    EVAL_MAX_IMAGE_BYTES: int = 10 * 1024 * 1024                # 10 MB per image
    EVAL_RUNS_DIR: str = "app/eval/runs"
    EVAL_MAX_HISTORY_RUNS: int = 20

    # ── Demo Services & Zero-Shot Testing ─────────────────────────────────────
    DEMO_REGISTRY_PATH: str = "app/data/demo_services.json"
    DEMO_HARD_DELETE: bool = False

    # ── Logging ───────────────────────────────────────────────────────────────
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "json"     # "json" or "console"

    # ── Computed properties ───────────────────────────────────────────────────
    @property
    def api_key_list(self) -> list[str]:
        keys = [k.strip() for k in self.API_KEYS.split(",") if k.strip()]
        if self.SIGLIP_API_KEY and self.SIGLIP_API_KEY.strip() not in keys:
            keys.append(self.SIGLIP_API_KEY.strip())
        return keys

    @property
    def safety_services_list(self) -> list[str]:
        try:
            return json.loads(self.DECISION_SAFETY_SERVICES)
        except Exception:
            return []

    @property
    def llm_allowed_models(self) -> list[str]:
        try:
            return json.loads(self.LLM_ALLOWED_MODELS)
        except Exception:
            return [self.LLM_MODEL]

    @property
    def llm_always_draft_list(self) -> list[str]:
        try:
            return list(json.loads(self.LLM_ALWAYS_DRAFT_SERVICES))
        except Exception:
            return []

    @property
    def llm_pricing(self) -> dict[str, dict[str, float]]:
        try:
            return json.loads(self.LLM_PRICING)
        except Exception:
            return {}

    @property
    def always_draft_services_list(self) -> list[str]:
        try:
            return json.loads(self.ALWAYS_DRAFT_SERVICES)
        except Exception:
            return []

    def text_guard_for(self, model_id: str | None) -> tuple[float, float, str]:
        """
        (no_action_floor, auto_min, source) of the text guard for this embedding model:
        its TEXT_GUARD_PROFILES entry if any (unless TEXT_GUARD_PINNED), otherwise the
        global DECISION_TEXT_NO_ACTION_FLOOR / DECISION_TEXT_AUTO_MIN.
        """
        if not self.TEXT_GUARD_PINNED and model_id:
            try:
                prof = json.loads(self.TEXT_GUARD_PROFILES or "{}").get(model_id)
            except Exception:
                prof = None
            if prof:
                return (
                    float(prof.get("no_action_floor", self.DECISION_TEXT_NO_ACTION_FLOOR)),
                    float(prof.get("auto_min", self.DECISION_TEXT_AUTO_MIN)),
                    f"profile:{model_id}",
                )
        return float(self.DECISION_TEXT_NO_ACTION_FLOOR), float(self.DECISION_TEXT_AUTO_MIN), "global"

    @property
    def config_version(self) -> str:
        """Stable hash of pipeline-affecting config values."""
        payload = "|".join(str(v) for v in [
            self.SIGLIP_MODEL_ID,
            self.TEXT_EMBED_MODEL_ID,
            self.RERANK_MODEL_ID if self.ENABLE_RERANKER else "",
            self.PIPELINE_TEXT_DESC_WEIGHT,
            self.PIPELINE_TEXT_TOP_N,
            self.PIPELINE_IMAGE_TOP_N,
            self.PIPELINE_POOL_MAX,
            self.PIPELINE_RERANKER_TEMP,
            self.ENABLE_RERANKER,
            self.DECISION_CONFIDENCE_THRESHOLD,
            self.DECISION_GAP_THRESHOLD,
            self.DECISION_NO_ACTION_FLOOR,
            self.DECISION_REQUIRE_AGREE,
            self.DECISION_AGREE_MODE,
            self.INTENT_ENABLED,
            self.LLM_ENABLED,
            self.LLM_MODEL,
            self.MIN_DESCRIPTION_WORDS,
        ])
        return hashlib.sha256(payload.encode()).hexdigest()[:12]

    def safe_repr(self) -> dict[str, Any]:
        """Return a repr safe for logging: secrets masked."""
        return {
            "SIGLIP_MODEL_ID": self.SIGLIP_MODEL_ID,
            "TEI_EMBED_URL": self.TEI_EMBED_URL,
            "TEI_RERANK_URL": self.TEI_RERANK_URL,
            "TEXT_EMBED_MODEL_ID": self.TEXT_EMBED_MODEL_ID,
            "RERANK_MODEL_ID": self.RERANK_MODEL_ID,
            "TEI_API_KEY": "***" if self.TEI_API_KEY else None,
            "ANTHROPIC_API_KEY": "***" if self.ANTHROPIC_API_KEY else None,
            "LLM_ENABLED": self.LLM_ENABLED,
            "LLM_MODEL": self.LLM_MODEL,
            "API_KEYS": f"[{len(self.api_key_list)} keys]",
            "DATABASE_URL": "***@" + self.DATABASE_URL.split("@")[-1] if "@" in self.DATABASE_URL else "***",
            "AUTO_CREATE_ENABLED": self.AUTO_CREATE_ENABLED,
            "ENABLE_DEBUG_ENDPOINTS": self.ENABLE_DEBUG_ENDPOINTS,
            "ENABLE_UI": self.ENABLE_UI,
            "ENABLE_EVAL": self.ENABLE_EVAL,
            "DEMO_REGISTRY_PATH": self.DEMO_REGISTRY_PATH,
            "DEMO_HARD_DELETE": self.DEMO_HARD_DELETE,
            "config_version": self.config_version,
        }


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
