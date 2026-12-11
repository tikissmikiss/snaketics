from __future__ import annotations

import json
from pathlib import Path

ArchitectureKey = tuple[int, ...]
DEFAULT_CACHE_PATH = Path("fitness_cache.json")


def load_fitness_cache(cache_path: Path = DEFAULT_CACHE_PATH) -> dict[ArchitectureKey, float]:
    """Loads cached fitness scores by hidden-layer tuple if the JSON file exists."""
    if not cache_path.exists():
        return {}

    raw_data = json.loads(cache_path.read_text(encoding="utf-8"))
    cache: dict[ArchitectureKey, float] = {}

    for key_str, score in raw_data.items():
        if key_str == "":
            arch_key: ArchitectureKey = ()
        else:
            arch_key = tuple(int(part) for part in key_str.split(","))
        cache[arch_key] = float(score)

    return cache


def save_fitness_cache(
    cache: dict[ArchitectureKey, float],
    cache_path: Path = DEFAULT_CACHE_PATH,
) -> None:
    """Persists the architecture fitness cache to JSON."""
    serializable = {",".join(map(str, arch_key)): score for arch_key, score in cache.items()}
    cache_path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
