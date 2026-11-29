"""Clients for OpenAI-compatible endpoints. Credentials are read from git-ignored files in the project root
(../.llm_config.json for the default endpoint, ../.<provider>_config.json for others) or from the environment
variables LLM_BASE_URL / LLM_API_KEY; they are never stored in code."""
import json
import os
from pathlib import Path

from openai import OpenAI

_ROOT = Path(__file__).resolve().parents[1]


def client(timeout=120, provider=None):
    cfg_file = _ROOT / (f".{provider}_config.json" if provider else ".llm_config.json")
    cfg = json.loads(cfg_file.read_text()) if cfg_file.exists() else {}
    if provider:
        return OpenAI(base_url=cfg.get("base_url"), api_key=cfg.get("api_key"), timeout=timeout, max_retries=3)
    return OpenAI(base_url=os.environ.get("LLM_BASE_URL", cfg.get("base_url")),
                  api_key=os.environ.get("LLM_API_KEY", cfg.get("api_key")), timeout=timeout, max_retries=3)
