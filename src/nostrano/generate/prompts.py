"""Versioned prompt templates and personas.

Prompts live in ``configs/prompts/<version>.txt`` and are never edited once used
to generate data: a change means a new version.
"""

from __future__ import annotations

import random
from functools import cache
from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[3] / "configs"


@cache
def load_template(version: str) -> str:
    return (CONFIG_DIR / "prompts" / f"{version}.txt").read_text(encoding="utf-8")


@cache
def load_personas() -> dict[str, str]:
    with open(CONFIG_DIR / "personas.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def pick_persona(rng: random.Random) -> tuple[str, str]:
    """Return ``(persona_id, description)`` chosen with the caller's seeded RNG."""
    personas = load_personas()
    persona_id = rng.choice(sorted(personas))
    return persona_id, personas[persona_id]


def render(version: str, **fields: str) -> str:
    return load_template(version).format(**fields)
