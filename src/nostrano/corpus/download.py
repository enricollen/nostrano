"""Resumable downloads of the raw sources into ``data/raw/<source>/``.

Every file is written to ``<name>.part`` and renamed only when complete, so an
interrupted run leaves no half file behind and a rerun skips what is done.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import httpx
from huggingface_hub import hf_hub_download, snapshot_download

log = logging.getLogger(__name__)

USER_AGENT = "nostrano-corpus/0.1 (research dataset; resumable downloader)"


def download_file(url: str, dest: Path, params: dict | None = None, retries: int = 3) -> Path:
    """Download ``url`` to ``dest`` unless it already exists. Retries transient errors."""
    if dest.exists():
        log.info("già presente: %s", dest.name)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, retries + 1):
        try:
            with httpx.stream("GET", url, params=params, follow_redirects=True, timeout=600,
                              headers={"User-Agent": USER_AGENT}) as response:
                response.raise_for_status()
                with open(part, "wb") as f:
                    for chunk in response.iter_bytes(1 << 20):
                        f.write(chunk)
            part.rename(dest)
            log.info("scaricato: %s (%.1f MB)", dest.name, dest.stat().st_size / 1e6)
            return dest
        except httpx.HTTPError as error:
            log.warning("tentativo %d/%d fallito per %s: %s", attempt, retries, dest.name, error)
            time.sleep(10 * attempt)
    raise RuntimeError(f"download non riuscito: {url}")


def download_wikipedia(cfg: dict, raw_dir: Path) -> Path:
    """Parquet files of one Wikipedia config; huggingface_hub resumes on its own."""
    target = raw_dir / "wiki"
    snapshot_download(cfg["repo"], repo_type="dataset", revision=cfg["revision"],
                      allow_patterns=[f"{cfg['config']}/*.parquet"], local_dir=target)
    return target


def download_normattiva(cfg: dict, raw_dir: Path) -> list[Path]:
    """One zip per predefined collection, in-force text, JSON export."""
    url = f"{cfg['api']}/api/v1/collections/download/collection-preconfezionata"
    paths = []
    for name in cfg["collections"]:
        dest = raw_dir / "normattiva" / f"{name.replace(' ', '_')}_{cfg['vigenza']}_{cfg['export_format']}.zip"
        params = {"nome": name, "formato": cfg["export_format"], "formatoRichiesta": cfg["vigenza"]}
        paths.append(download_file(url, dest, params=params))
    return paths


def download_benchmark_corpora(cfg: dict) -> dict[str, Path]:
    """Benchmark corpora, used only to exclude their documents from ours."""
    return {
        name: Path(hf_hub_download(b["repo"], b["file"], repo_type="dataset", revision=b.get("revision")))
        for name, b in cfg.items()
    }
