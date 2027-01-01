"""Reproducible Kaggle GPU preflight and architecture benchmark runner."""

import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from benchmark_architectures import benchmark_model
from recipeforge.preprocessing.tokenizer import RecipeTokenizer


def main() -> None:
    print("=== 1. GPU Preflight ===")
    print(f"PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")

    print("\n=== 2. v2.0 Artifact Compatibility ===")
    ingr_tok = RecipeTokenizer.load(PROJECT_ROOT / "artifacts/tokenizers/ingredient_tokenizer.json")
    instr_tok = RecipeTokenizer.load(PROJECT_ROOT / "artifacts/tokenizers/instruction_tokenizer.json")
    print(f"Source vocab: {ingr_tok.vocab_size:,} | Target vocab: {instr_tok.vocab_size:,}")

    print("\n=== 3. Architecture Benchmark (batch_size=32, amp=True) ===")
    results = [benchmark_model(arch, batch_size=32, amp=True) for arch in ["gru", "bigru", "bilstm", "attention", "bigru_cross_attention"]]
    out_path = PROJECT_ROOT / "reports/evaluation/kaggle_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))
    print(f"\nSaved benchmark results to {out_path}")


if __name__ == "__main__":
    main()
