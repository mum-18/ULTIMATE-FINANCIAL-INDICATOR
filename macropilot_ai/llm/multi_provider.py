"""
Multi-Provider Free-Tier LLM Client (Groq, Google Gemini, OpenRouter).
Dynamically discovers supported models via provider APIs when available,
allows configuration, and never logs API keys.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

import httpx

from data.registry import get_secret, ttl_cached


class MultiProviderLLMClient:
    """Unified interface for Groq, Google Gemini, and OpenRouter free-tier models."""

    def __init__(self):
        self.groq_key = get_secret("GROQ_API_KEY")
        self.gemini_key = get_secret("GEMINI_API_KEY") or get_secret("GOOGLE_API_KEY")
        self.openrouter_key = get_secret("OPENROUTER_API_KEY")

    def available_providers(self) -> List[str]:
        provs = []
        if self.groq_key:
            provs.append("groq")
        if self.gemini_key:
            provs.append("gemini")
        if self.openrouter_key:
            provs.append("openrouter")
        return provs

    def discover_models(self, provider: str) -> List[str]:
        """Retrieve supported models dynamically from provider APIs (cached 30m)."""
        try:
            models, _ = ttl_cached(f"models:{provider}", 1800.0, lambda: self._fetch_models(provider))
            return models
        except Exception:
            return []

    def _fetch_models(self, provider: str) -> List[str]:
        if provider == "groq" and self.groq_key:
            r = httpx.get(
                "https://api.groq.com/openai/v1/models",
                headers={"Authorization": f"Bearer {self.groq_key}"},
                timeout=8.0,
            )
            r.raise_for_status()
            return [m["id"] for m in r.json().get("data", []) if "id" in m]
        if provider == "gemini" and self.gemini_key:
            r = httpx.get(
                "https://generativelanguage.googleapis.com/v1beta/models",
                params={"key": self.gemini_key},
                timeout=8.0,
            )
            r.raise_for_status()
            return [
                m["name"].replace("models/", "")
                for m in r.json().get("models", [])
                if "generateContent" in m.get("supportedGenerationMethods", [])
            ]
        if provider == "openrouter" and self.openrouter_key:
            r = httpx.get(
                "https://openrouter.ai/api/v1/models",
                headers={"Authorization": f"Bearer {self.openrouter_key}"},
                timeout=8.0,
            )
            r.raise_for_status()
            return [m["id"] for m in r.json().get("data", []) if ":free" in m.get("id", "")]
        return []

    def _pick_model(self, provider: str, preferred: Optional[str] = None) -> Optional[str]:
        models = self.discover_models(provider)
        if preferred and (not models or preferred in models):
            return preferred
        if models:
            if provider == "groq":
                for pref in ("openai/gpt-oss-120b", "llama-3.3-70b-versatile", "llama-3.1-8b-instant"):
                    if pref in models:
                        return pref
            if provider == "gemini":
                for pref in ("gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash"):
                    if pref in models:
                        return pref
            return models[0]
        return preferred

    def generate_json(
        self, provider: str, system_prompt: str, user_payload: Dict[str, Any],
        model: Optional[str] = None, timeout: float = 20.0
    ) -> Dict[str, Any]:
        chosen = self._pick_model(provider, model)
        if provider == "groq":
            if not self.groq_key:
                raise RuntimeError("GROQ_API_KEY not configured")
            chosen = chosen or os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
            r = httpx.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.groq_key}", "Content-Type": "application/json"},
                json={
                    "model": chosen,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": json.dumps(user_payload, default=str)},
                    ],
                    "temperature": 0.15,
                    "max_tokens": 900,
                    "response_format": {"type": "json_object"},
                },
                timeout=timeout,
            )
            r.raise_for_status()
            parsed = json.loads(r.json()["choices"][0]["message"]["content"])
            parsed["_provider"] = "groq"
            parsed["_model"] = chosen
            return parsed

        if provider == "openrouter":
            if not self.openrouter_key:
                raise RuntimeError("OPENROUTER_API_KEY not configured")
            chosen = chosen or os.environ.get("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free")
            r = httpx.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.openrouter_key}", "Content-Type": "application/json"},
                json={
                    "model": chosen,
                    "messages": [
                        {"role": "system", "content": system_prompt + " Respond strictly in valid JSON."},
                        {"role": "user", "content": json.dumps(user_payload, default=str)},
                    ],
                    "temperature": 0.15,
                    "max_tokens": 900,
                },
                timeout=timeout,
            )
            r.raise_for_status()
            raw = r.json()["choices"][0]["message"]["content"]
            parsed = json.loads(raw[raw.find("{"):raw.rfind("}") + 1])
            parsed["_provider"] = "openrouter"
            parsed["_model"] = chosen
            return parsed

        if provider == "gemini":
            if not self.gemini_key:
                raise RuntimeError("GEMINI_API_KEY not configured")
            chosen = chosen or os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{chosen}:generateContent"
            r = httpx.post(
                url,
                params={"key": self.gemini_key},
                json={
                    "contents": [{"parts": [{"text": f"{system_prompt}\n\nDATA:\n{json.dumps(user_payload, default=str)}"}]}],
                    "generationConfig": {"temperature": 0.15, "responseMimeType": "application/json"},
                },
                timeout=timeout,
            )
            r.raise_for_status()
            raw = r.json()["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(raw)
            parsed["_provider"] = "gemini"
            parsed["_model"] = chosen
            return parsed

        raise RuntimeError(f"Unsupported LLM provider: {provider}")
