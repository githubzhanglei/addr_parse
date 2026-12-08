"""Model configuration arguments, isolated from the historical evaluation driver."""
from pathlib import Path
from runtime_resources import ROOT, GT as GTBERT, TOKENIZER as MODEL_PATH
from train_config.config import get_argparse
RESULT = GTBERT / 'result'
OUT = ROOT / 'runtime'
EMBEDDING = ROOT / 'embeddings/tencent-ailab-embedding-zh-d200-v0.2.0-s.txt'
MAX_LEN = 128
BATCH_SIZE = 32
def args_for(data_root: Path, dataset: str):
    cache = RESULT / f"{dataset.lower()}_repro_paperconfig_20260613_run1" / "cache"
    return get_argparse().parse_args([
        "--model_path", str(MODEL_PATH),
        "--train_file_data", str(data_root / dataset / "train.json"),
        "--val_file_data", str(data_root / dataset / "dev.json"),
        "--test_file_data", str(data_root / dataset / "test.json"),
        "--label_path", str(data_root / dataset / "labels.json"),
        "--pretrain_embed_path", str(EMBEDDING),
        "--gazetteer_embedding_path", str(EMBEDDING),
        "--data_path", str(cache),
        "--output_path", str(OUT / "runtime_only"),
        "--output_dir", str(OUT / "runtime_only"),
        "--max_seq_length", str(MAX_LEN),
        "--eval_batch_size", str(BATCH_SIZE),
        "--admin_vocab_size", "6",
        "--no-overwrite",
        "--disable_wandb",
    ])
