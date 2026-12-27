"""Tests for --checkpoint-root, bounded isolation, and backward-compatible default paths."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from train_full_dataset import atomic_torch_save, resolve_output_dir


def test_resolve_output_dir_paths(tmp_path: Path):
    root = tmp_path / "repo"
    drive = tmp_path / "gdrive" / "RecipeForge"

    assert resolve_output_dir(root, "gru", is_bounded=False, checkpoint_root=None) == root / "artifacts" / "full_dataset" / "gru"
    assert resolve_output_dir(root, "gru", is_bounded=False, checkpoint_root=drive) == drive / "gru"
    assert resolve_output_dir(root, "gru", is_bounded=True, checkpoint_root=drive) == root / "artifacts" / "smoke_tests" / "gru"


def test_custom_checkpoint_root_atomic_save_load(tmp_path: Path):
    out_dir = resolve_output_dir(tmp_path, "attention", is_bounded=False, checkpoint_root=tmp_path / "drive")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "latest_checkpoint.pt"
    atomic_torch_save({"epoch": 3, "best_val_loss": 2.5}, ckpt_path)
    assert ckpt_path.exists()
