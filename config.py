"""Configuración global de AutoForge (guardada en settings.json)."""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HOME = Path(os.environ.get("AUTOFORGE_HOME", ROOT))
PROJECTS_DIR = HOME / "projects"
SETTINGS_FILE = HOME / "settings.json"

DEFAULTS = {
    "base_url": "http://localhost:1234/v1",
    "model": "",                 # vacío = el primer modelo cargado en LM Studio
    "temperature": 0.2,
    "max_tokens": 8192,          # tope de la RESPUESTA (con thinking, el razonamiento también cuenta)
    "context_tokens": 16384,     # debe coincidir con el Context Length de LM Studio
    "request_timeout": 900,      # segundos por llamada al modelo
    "no_think": True,            # pide al modelo que no razone (/no_think + enable_thinking=false)
    "settings_version": 3,
    "unit_mode": True,           # el developer escribe función por función según un mapa de dependencias
    "unit_max_tokens": 3072,     # tope de respuesta por función
    "min_tps": 2.0,              # si el modelo genera menos tokens/s que esto durante la ventana, se corta y reintenta
    "speed_window": 30,          # segundos de la ventana de velocidad
    "idle_timeout": 300,         # segundos máximos esperando el primer token (procesar el prompt)
    "abort_cooldown": 8,         # segundos de pausa tras cortar una generación, antes de reintentar
    "think_char_limit": 12000,   # si razona más de esto sin responder (con no_think) se corta y reintenta
    "use_venv": True,            # un entorno virtual por proyecto
    "max_attempts_per_stage": 6,
    "segment_chars": 1800,       # tamaño de cada fragmento al analizar logs
    "triage_max_segments": 5,    # cuántos fragmentos del log analiza el modelo como máximo
}


def load_settings() -> dict:
    data = dict(DEFAULTS)
    if SETTINGS_FILE.exists():
        try:
            saved = json.loads(SETTINGS_FILE.read_text("utf-8"))
        except (OSError, ValueError):
            saved = {}
        if saved.get("settings_version", 1) < 2:   # v2: el modelo gastaba todos los tokens razonando
            saved.pop("no_think", None)
            saved.pop("max_tokens", None)
        if saved.get("settings_version", 1) < 3:   # v3: streaming + vigilante; el timeout total ya no manda
            saved.pop("request_timeout", None)
        data.update(saved)
        data["settings_version"] = DEFAULTS["settings_version"]
    return data


def save_settings(new: dict) -> dict:
    data = load_settings()
    for key, value in new.items():
        if key not in DEFAULTS:
            continue
        kind = type(DEFAULTS[key])
        data[key] = bool(value) if kind is bool else kind(value)
    HOME.mkdir(parents=True, exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps(data, indent=2), "utf-8")
    return data
