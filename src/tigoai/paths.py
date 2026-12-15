"""Ortak klasor yollari ve preset okuma."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

ROOT = Path(os.environ.get("TIGOAI_ROOT", Path(__file__).resolve().parents[2]))
CONFIG_DIR = ROOT / "config"
DATA_DIR = ROOT / "data"
PRETRAIN_DIR = DATA_DIR / "pretrain"
SFT_DIR = DATA_DIR / "sft"
RAW_DIR = DATA_DIR / "raw"
TOKENIZER_PATH = DATA_DIR / "tokenizer.json"
LEXICON_PATH = DATA_DIR / "sozluk.tsv"  # Turkce karakter onarici icin kelime bicimleri
CKPT_DIR = ROOT / "checkpoints"
LOG_DIR = ROOT / "logs"
MODEL_DIR = ROOT / "models"


def load_presets() -> dict:
    with open(CONFIG_DIR / "presets.json", encoding="utf-8") as f:
        return json.load(f)


def model_preset(name: str) -> dict:
    presets = load_presets()["models"]
    if name not in presets:
        raise SystemExit(f"Bilinmeyen preset: {name} (var olanlar: {', '.join(presets)})")
    return presets[name]


def free_gb(path: Path = ROOT) -> float:
    """Diskteki bos alan (GB)."""
    return shutil.disk_usage(path).free / 1e9
