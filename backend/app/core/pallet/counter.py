"""Photos in, validated JSON out. Two ways to reach the AI models:
AI_PROVIDER=google   Google's own API (free tier)
AI_PROVIDER=cheaper  Cheaper Inference (uses prepaid credits), always with zero data retention
"""
from __future__ import annotations

import base64
import json
import logging
import time
from pathlib import Path
from typing import Literal

import httpx
from pydantic import ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.pallet.schema import Analysis

log = logging.getLogger("uvicorn.error")
CHEAPER_URL = "https://api.cheaperinference.com/v1/chat/completions"
URL = "https://generativelanguage.googleapis.com/v1beta/interactions"

PROMPT = """You are doing a stock count in a factory warehouse. The photos are frames, in time order, from ONE video in \
which a person walks around a pallet. They show the SAME pallet from different sides, so never add counts from \
different photos together.

Count the cartons, boxes or buckets on the pallet being filmed (the large one in the foreground that stays in view). \
Ignore stock in the background. Only report a second pallet if it is clearly being filmed too.

Work it out in this order:
1. Find the photos that show a full side and the ones that show the top.
2. Count the layers from the bottom up. A top layer may be only partly filled, and there may be single items on top.
3. For each layer, work out how many items it holds, including hidden ones in the middle. Use the number along two \
neighbouring sides, the shape of the items (long side or short side facing you) and the view from above. Layers can \
have different patterns, so check each one.
4. Corner items show on two sides: count them once.
5. Add up the layers for the total, and check it against another photo.

Report everything a person could see: brand, pack size, text, colour, wrapping, damage, pallet and surroundings. Copy \
text exactly as printed. If you cannot read or see something, say so. Do not guess, and use low confidence when the \
hidden part is uncertain. Do not identify or describe people, only count them."""


class PalletConfig(BaseSettings):
    """Read from the project's .env (git-ignored) on every count, so a change needs no restart."""

    model_config = SettingsConfigDict(env_file=Path(__file__).resolve().parents[4] / ".env", extra="ignore")
    pallets_enabled: bool = False   # off unless switched on: costs money and has no login
    pallets_show_models: bool = False   # model names, costs and the comparison: for us, not for viewers
    ai_provider: Literal["google", "cheaper"] = "google"
    gemini_api_key: str = ""
    cheaper_inference_api_key: str = ""
    pallet_model: str = "gemini-4-hydrogen"
    pallet_backups: str = "gemini-helium,gemini-3.8-flash"   # used only when the main model fails; the paid route uses just the first
    pallet_thinking: str = "medium"

    @property
    def key(self) -> str:
        return self.cheaper_inference_api_key if self.ai_provider == "cheaper" else self.gemini_api_key

    @property
    def backups(self) -> list[str]:
        return [m.strip() for m in self.pallet_backups.split(",") if m.strip()]


class CountError(RuntimeError):
    """A message that is safe to show on the page."""


def _schema() -> dict:
    """Pydantic's schema with $refs written out in place, which every JSON-schema reader accepts."""
    s = Analysis.model_json_schema()
    defs = s.pop("$defs", {})

    def walk(x):
        if isinstance(x, dict):
            if "$ref" in x:
                return walk(defs[x["$ref"].split("/")[-1]])
            out = {k: ({n: walk(v) for n, v in val.items()} if k == "properties" else walk(val))
                   for k, val in x.items() if k != "title" or not isinstance(val, str)}
            if "properties" in out:
                out["additionalProperties"] = False   # some models refuse the schema without this
            return out
        return [walk(v) for v in x] if isinstance(x, list) else x

    return walk(s)


def _google(cfg: PalletConfig, model: str, photos: list[str]) -> tuple[str, dict, dict]:
    parts: list[dict] = [{"type": "text", "text": PROMPT}]
    for i, data in enumerate(photos, 1):
        parts += [{"type": "text", "text": f"Photo {i} of {len(photos)}"},
                  {"type": "image", "data": data, "mime_type": "image/jpeg", "resolution": "high"}]
    return URL, {"x-goog-api-key": cfg.key, "Api-Revision": "2026-05-20"}, {
        "model": model, "input": parts, "store": False, "generation_config": {"thinking_level": cfg.pallet_thinking},
        "response_format": {"type": "text", "mime_type": "application/json", "schema": _schema()}}


def _cheaper(cfg: PalletConfig, model: str, photos: list[str]) -> tuple[str, dict, dict]:
    parts: list[dict] = [{"type": "text", "text": PROMPT}]
    for i, data in enumerate(photos, 1):
        parts += [{"type": "text", "text": f"Photo {i} of {len(photos)}"},
                  {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + data}}]
    return CHEAPER_URL, {"Authorization": "Bearer " + cfg.key}, {
        "model": model, "messages": [{"role": "user", "content": parts}], "zdr": True, "max_tokens": 16000,
        "reasoning_effort": cfg.pallet_thinking,
        "response_format": {"type": "json_schema", "json_schema": {"name": "pallet_count", "schema": _schema()}}}


def _text(body: dict) -> str:
    if "choices" in body:
        return body["choices"][0]["message"].get("content") or ""
    return "".join(c.get("text", "") for step in body.get("steps", []) if step.get("type") == "model_output"
                   for c in step.get("content") or [] if c.get("type") == "text")


def analyse(photos: list[Path], cfg: PalletConfig | None = None, client: httpx.Client | None = None,
            sleep=time.sleep) -> tuple[Analysis, dict]:
    cfg = cfg or PalletConfig()
    if not cfg.key:
        raise CountError("No API key yet. Add it to the .env file.")
    paid = cfg.ai_provider == "cheaper"
    build, images = (_cheaper if paid else _google), [base64.b64encode(p.read_bytes()).decode() for p in photos]
    main, spare = cfg.pallet_model, cfg.backups
    # Paid route: main model, one retry if it was busy, then the backup once. So at most two answers are ever paid for.
    order = [main, main] + (spare[:1] if paid else [m for x in spare for m in (x, main)])
    client = client or httpx.Client(timeout=150)
    start, problem, spent, skip = time.time(), "", 0.0, ""
    for i, model in enumerate(order):
        if model == skip:   # it may already have been charged, so do not pay for the same model twice
            continue
        if i:
            sleep(8)
        began = time.time()
        url, headers, payload = build(cfg, model, images)
        try:
            r = client.post(url, json=payload, headers=headers)
        except httpx.HTTPError as e:
            problem = f"no reply from {model} ({type(e).__name__})"
            if paid and not isinstance(e, httpx.ConnectError):
                skip = model
        else:
            if r.status_code == 200:
                body = r.json()
                spent += (body.get("usage") or {}).get("cost") or 0
                try:
                    result = Analysis.model_validate(json.loads(_text(body)))
                    break
                except (json.JSONDecodeError, ValidationError):
                    problem = f"the answer from {model} was not complete JSON"
                    if not paid:
                        raise CountError(problem + ". Please run it again.") from None
                    skip = model
                    log.warning("try %d/%d: %s", i + 1, len(order), problem)
                    continue
            try:
                msg = r.json()["error"]["message"]
            except Exception:  # noqa: BLE001 - any odd error body
                msg = "no details given"
            problem = f"error {r.status_code} from {model}: {msg[:300]}"
            if r.status_code == 404 and paid:
                skip = model   # the provider no longer offers it
            elif r.status_code not in (429, 500, 502, 503, 504):
                raise CountError("The AI service returned " + problem)
        log.warning("try %d/%d: %s after %.0fs", i + 1, len(order), problem, time.time() - began)
    else:
        raise CountError(f"The AI service is busy or not answering. Please try again in a few minutes. Last problem: {problem}")
    return result, {"model": model, "provider": cfg.ai_provider, "thinking": cfg.pallet_thinking,
                    "backup_used": model != main, "cost": round(spent, 6) if paid else None,
                    "seconds": round(time.time() - began, 1), "waited_seconds": round(began - start, 1),
                    "usage": body.get("usage", {})}
