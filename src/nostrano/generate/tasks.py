"""The two generation calls of the spec (section 5) as prompt builders.

A task turns one work item into chat messages; the output is validated against
the schema registered for the prompt version.
"""

from __future__ import annotations

import random
import zlib
from dataclasses import dataclass

from nostrano.generate.prompts import pick_persona, render
from nostrano.schemas import OUTPUT_SCHEMAS, Record


def item_seed(item_id: str) -> int:
    """Stable per-record seed."""
    return zlib.crc32(item_id.encode())


@dataclass(frozen=True)
class Task:
    name: str
    prompt_version: str
    temperature: float
    max_tokens: int

    @property
    def schema(self) -> type[Record]:
        return OUTPUT_SCHEMAS[self.prompt_version]

    def messages(self, item: dict, seed: int) -> tuple[list[dict], str]:
        """Chat messages for ``item`` and the persona id used."""
        persona_id, persona = pick_persona(random.Random(seed))
        if self.name == "questions":
            prompt = render(self.prompt_version, persona=persona, title=item["title"], text=item["text"])
        else:
            first, second = item["passages"]
            prompt = render(self.prompt_version, persona=persona, title=first["title"],
                            text1=first["text"], text2=second["text"])
        return [{"role": "user", "content": prompt}], persona_id


TASKS = {
    "questions": Task("questions", "A-v5", temperature=0.7, max_tokens=700),
    "conversations": Task("conversations", "C-v2", temperature=0.5, max_tokens=900),
}
