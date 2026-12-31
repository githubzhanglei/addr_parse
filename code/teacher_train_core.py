"""Final public-data teacher trainer; numerical operations retained."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from runtime_resources import ROOT as PROJECT_ROOT,GT as GTBERT_ROOT,enable_upstream
enable_upstream()
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.nn.utils import clip_grad_norm_  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402
try:
    from transformers import AdamW  # noqa: E402
except ImportError:
    from torch.optim import AdamW  # noqa: E402
from transformers import BertConfig, BertTokenizerFast, get_linear_schedule_with_warmup  # noqa: E402
from loguru import logger  # noqa: E402

from data_processing.data_process_for_le import LEBertProcessor, yeild_data  # noqa: E402
from data_processing.span_alignment_v2 import (  # noqa: E402
    decode_token_span,
    inclusive_raw_to_half_open,
    tokenize_with_native_offsets,
)
from loss_function.loss_fun import global_pointer_crossentropy  # noqa: E402
from model.span_classifier_v2 import span_classifier_loss  # noqa: E402
from model.model import EfficientGlobalPointerNet5 as GlobalPointerNet5  # noqa: E402
from model.model import label_levels_for_categories  # noqa: E402
from model.output_heads_v2 import build_head_variant  # noqa: E402
from train_config.config import get_argparse  # noqa: E402
from utils.tools import setup_seed  # noqa: E402

HASHED_SOURCES = [
    GTBERT_ROOT / 'data_processing/data_process_for_le.py',
    GTBERT_ROOT / 'data_processing/span_alignment_v2.py',
    GTBERT_ROOT / 'model/model.py',GTBERT_ROOT / 'model/lebert.py',
    GTBERT_ROOT / 'model/output_heads_v2.py',GTBERT_ROOT / 'model/span_classifier_v2.py',
    GTBERT_ROOT / 'loss_function/loss_fun.py',GTBERT_ROOT / 'train_config/config.py',Path(__file__)
]
TOKENIZER_FILES = ["vocab.txt", "tokenizer.json", "tokenizer_config.json", "config.json"]


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def load_json(path):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def merge_score_counts(*scores):
    """Pool independent exact-score count dictionaries into one micro score."""
    tp = sum(int(score["tp"]) for score in scores)
    fp = sum(int(score["fp"]) for score in scores)
    fn = sum(int(score["fn"]) for score in scores)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def build_provenance(args, job):
    files = {str(rel.name): sha256_file(rel) for rel in HASHED_SOURCES}
    for name in TOKENIZER_FILES:
        path = Path(args.model_path) / name
        if path.exists():
            files[f"tokenizer/{name}"] = sha256_file(path)
    files["data/train"] = sha256_file(args.train_file_data)
    files["data/dev"] = sha256_file(args.val_file_data)
    files["data/dev_split"] = sha256_file(job["dev_split_path"])
    return files


def check_tokenizer(tokenizer):
    probe = tokenizer.tokenize("AB12室")
    upper_unknown = tokenizer.convert_tokens_to_ids(tokenizer.tokenize("A"))[0] == tokenizer.unk_token_id
    info = {"do_lower_case": bool(getattr(tokenizer, "do_lower_case", False)), "probe_tokens": probe,
            "uppercase_letter_is_unk": bool(upper_unknown)}
    if not info["do_lower_case"] or upper_unknown or any(ch.isupper() for token in probe for ch in token):
        raise SystemExit(f"STOP: tokenizer is not lower-casing as required: {info}")
    return info


class DevScorer:
    """Independent exact typed character-span scoring on fixed dev rows."""

    def __init__(self, dev_rows, tokenizer, maxlen):
        self.gold, self.offsets = [], []
        for row in dev_rows:
            spans = set()
            for entity in row["labels"]:
                start, end = inclusive_raw_to_half_open(entity["start_idx"], entity["end_idx"], len(row["text"]))
                spans.add((start, end, entity["type"]))
            self.gold.append(spans)
            _context, offsets, _starts, _ends = tokenize_with_native_offsets(tokenizer, row["text"], maxlen)
            self.offsets.append(offsets)

    @torch.no_grad()
    def score(self, model, dataset, row_indices, batch_size, id2categories, device):
        model.eval()
        loader = DataLoader(Subset(dataset, row_indices), batch_size=batch_size, shuffle=False)
        tp = fp = fn = 0
        cursor = 0
        for data, admin_ids, word_ids, word_mask, _label in loader:
            input_ids = data["input_ids"].squeeze(1).to(device)
            attention_mask = data["attention_mask"].squeeze(1).to(device)
            token_type_ids = data["token_type_ids"].squeeze(1).to(device)
            pred, _ = model(input_ids, attention_mask, token_type_ids, admin_ids.to(device),
                            word_ids.to(device), word_mask.to(device))
            hits = torch.nonzero(pred > 0).cpu().tolist()
            size = input_ids.shape[0]
            rows = row_indices[cursor:cursor + size]
            cursor += size
            predicted = [set() for _ in range(size)]
            for batch_index, category, token_start, token_end in hits:
                span = decode_token_span(token_start, token_end, self.offsets[rows[batch_index]])
                if span is not None:
                    predicted[batch_index].add((span[0], span[1], id2categories[category]))
            for batch_index, row in enumerate(rows):
                gold = self.gold[row]
                tp += len(predicted[batch_index] & gold)
                fp += len(predicted[batch_index] - gold)
                fn += len(gold - predicted[batch_index])
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def train_epoch(model, loader, optimizer, scheduler, clip_norm, device, max_steps=0, head_variant=None):
    model.train()
    total_loss, steps = 0.0, 0
    for data, admin_ids, word_ids, word_mask, label in loader:
        input_ids = data["input_ids"].squeeze(1).to(device)
        attention_mask = data["attention_mask"].squeeze(1).to(device)
        token_type_ids = data["token_type_ids"].squeeze(1).to(device)
        pred, _logits = model(input_ids, attention_mask, token_type_ids, admin_ids.to(device),
                              word_ids.to(device), word_mask.to(device))
        if head_variant == "span_classifier":
            loss = span_classifier_loss(label.to(device), _logits, attention_mask)
        else:
            loss = global_pointer_crossentropy(label.to(device), pred)
        loss.backward()
        clip_grad_norm_(model.parameters(), max_norm=clip_norm)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        total_loss += loss.item()
        steps += 1
        if max_steps and steps >= max_steps:
            break
    return total_loss / max(steps, 1), steps


def main():
    args = get_argparse().parse_args()
    job = load_json(os.environ["ADDRESS_JOINT_V2_JOB"])
    checkpoint_selection = job.get("checkpoint_selection", "dev_A")
    if checkpoint_selection not in {"dev_A", "full_dev"}:
        raise SystemExit(f"STOP: unsupported checkpoint_selection={checkpoint_selection!r}")
    run_dir = Path(args.output_path)
    run_dir.mkdir(parents=True, exist_ok=True)
    setup_seed(args.seed)
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    logger.add(str(run_dir / f"train-{time.strftime('%Y%m%d%H%M%S')}.log"))
    logger.info(f"job={job['job_id']} device={device}")

    tokenizer = BertTokenizerFast.from_pretrained(args.model_path, do_lower_case=True, local_files_only=True)
    tokenizer_info = check_tokenizer(tokenizer)
    provenance = build_provenance(args, job)
    expected = job.get("expected_sha256") or {}
    mismatched = {key: (expected[key], provenance.get(key)) for key in expected if provenance.get(key) != expected[key]}
    with (run_dir / "provenance.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(
            {"job": job, "tokenizer": tokenizer_info, "sha256": provenance, "mismatched": mismatched,
             "torch": torch.__version__, "cuda": torch.version.cuda},
            stream,
            ensure_ascii=False,
            indent=1,
        )
        stream.write("\n")
    if mismatched:
        raise SystemExit(f"STOP: provenance mismatch {mismatched}")

    maxlen = args.max_seq_length
    processor = LEBertProcessor(args, tokenizer, maxlen=maxlen, max_word_num=args.max_word_num)
    train_loader, categories_size, categories2id, id2categories = yeild_data(
        args.train_file_data, is_train=True, DDP=False, processor=processor, batch_size=args.batch_size, maxlen=maxlen)
    dev_loader = yeild_data(args.val_file_data, categories_size=categories_size, categories2id=categories2id,
                            is_train=False, DDP=False, processor=processor, batch_size=args.eval_batch_size, maxlen=maxlen)
    dev_rows = load_json(args.val_file_data)
    split = load_json(job["dev_split_path"])[job["dataset"]]
    parts = {"A": list(split["A"]), "B": list(split["B"])}
    smoke = job.get("smoke") or {}
    if smoke.get("max_dev_rows_per_part"):
        parts = {name: rows[: int(smoke["max_dev_rows_per_part"])] for name, rows in parts.items()}
    scorer = DevScorer(dev_rows, tokenizer, maxlen)

    config = BertConfig.from_pretrained(args.model_path, local_files_only=True)
    config.num_labels = categories_size
    config.add_layer = args.add_layer
    config.admin_vocab_size = args.admin_vocab_size
    config.learned_level_crf = args.learned_level_crf
    config.level_vocab_size = args.level_vocab_size
    config.label_level_ids = label_levels_for_categories(id2categories, categories_size)
    config.word_vocab_size = processor.word_embedding.shape[0]
    config.word_embed_dim = processor.word_embedding.shape[1]
    model = GlobalPointerNet5(args.model_path, config, categories_size, args.head_size, config.hidden_size)
    head_variant, interaction_rank = job.get("head_variant"), int(job.get("interaction_rank") or 0)
    if head_variant:
        build_head_variant(model, head_variant, categories_size, args.head_size, config.hidden_size,
                           rank=interaction_rank, seed=args.seed)
    model = model.to(device)
    parameter_count = int(sum(p.numel() for p in model.parameters()))
    lexicon_init, lexicon_sha = "random_default", None
    if job.get("load_pretrained_lexicon"):
        pretrained = torch.as_tensor(np.asarray(processor.word_embedding), dtype=model.word_embeddings.weight.dtype)
        if tuple(pretrained.shape) != tuple(model.word_embeddings.weight.shape):
            raise SystemExit(f"STOP: lexicon cache shape {tuple(pretrained.shape)} does not match "
                             f"the embedding {tuple(model.word_embeddings.weight.shape)}")
        with torch.no_grad():
            model.word_embeddings.weight.copy_(pretrained.to(device))
        lexicon_init, lexicon_sha = "pretrained_cache", sha256_file(Path(args.data_path) / "word_embedding.pkl")
    logger.info(f"head_variant={head_variant or 'efficient_global_pointer'} interaction_rank={interaction_rank} "
                f"lexicon_init={lexicon_init}")

    epochs = int(smoke.get("epochs", args.epochs))
    steps_per_epoch = len(train_loader)
    max_steps = int(smoke.get("max_train_steps_per_epoch", 0))
    if max_steps:
        steps_per_epoch = min(steps_per_epoch, max_steps)
    total_steps = steps_per_epoch * epochs
    warmup_steps = int(total_steps * args.warmup_proportion)
    param_optimizer = list(model.named_parameters())
    no_decay = ["bias", "gamma", "beta"]
    # Keep the parameter order and the effective zero decay of Transformers 4.42.3.
    grouped = [
        {"params": [p for n, p in param_optimizer if not any(nd in n for nd in no_decay)]},
        {"params": [p for n, p in param_optimizer if any(nd in n for nd in no_decay)]},
    ]
    optimizer = AdamW(params=grouped, lr=args.learning_rate, weight_decay=0.0)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    logger.info(f"schedule steps_per_epoch={steps_per_epoch} epochs={epochs} total_steps={total_steps} "
                f"warmup_steps={warmup_steps} parameters={parameter_count} dev_rows_A={len(parts['A'])} dev_rows_B={len(parts['B'])}")

    metrics_path = run_dir / "epoch_metrics.jsonl"
    with metrics_path.open("x", encoding="utf-8", newline="\n"):
        pass
    best = {"f1": -1.0}
    optimizer_steps = 0
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        epoch_start = time.perf_counter()
        train_loss, steps = train_epoch(model, train_loader, optimizer, scheduler, args.clip_norm, device, max_steps,
                                        head_variant=head_variant)
        optimizer_steps += steps
        train_seconds = time.perf_counter() - epoch_start
        dev_a = scorer.score(model, dev_loader.dataset, parts["A"], args.eval_batch_size, id2categories, device)
        dev_b = scorer.score(model, dev_loader.dataset, parts["B"], args.eval_batch_size, id2categories, device)
        dev_full = merge_score_counts(dev_a, dev_b) if checkpoint_selection == "full_dev" else None
        selection_score = dev_full if dev_full is not None else dev_a
        record = {
            "epoch": epoch, "optimizer_steps": optimizer_steps, "learning_rate_after_epoch": scheduler.get_last_lr()[0],
            "train_loss": train_loss, "dev_A": dev_a, "dev_B": dev_b, "train_seconds": train_seconds,
            "epoch_seconds": time.perf_counter() - epoch_start,
            "peak_gpu_memory_gib": (torch.cuda.max_memory_allocated() / 2 ** 30) if torch.cuda.is_available() else 0.0,
        }
        if dev_full is not None:
            record["dev_full"] = dev_full
        with metrics_path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        logger.info(f"epoch {epoch}/{epochs} steps={optimizer_steps} loss={train_loss:.5f} "
                    f"devA_f1={dev_a['f1']:.5f} devB_f1={dev_b['f1']:.5f} "
                    f"selection_f1={selection_score['f1']:.5f} peak_mem={record['peak_gpu_memory_gib']:.2f}GiB")
        if selection_score["f1"] > best["f1"]:
            best = {"f1": selection_score["f1"], "epoch": epoch, "dev_A": dev_a, "dev_B": dev_b,
                    "dev_full": dev_full, "optimizer_steps": optimizer_steps}
            checkpoint_name = "model.full_dev_best.pth" if checkpoint_selection == "full_dev" else "model.devA_best.pth"
            torch.save(model.state_dict(), run_dir / checkpoint_name)

    summary = {
        "job_id": job["job_id"], "dataset": job["dataset"], "budget": job.get("budget"), "seed": args.seed,
        "epochs": epochs, "steps_per_epoch": steps_per_epoch, "total_optimizer_steps": optimizer_steps,
        "warmup_steps": warmup_steps, "parameter_count": parameter_count,
        "checkpoint_selection": checkpoint_selection, "best_epoch": best.get("epoch"),
        "best_dev_A": best.get("dev_A"), "dev_B_at_best": best.get("dev_B"), "best_dev_full": best.get("dev_full"),
        "best_in_last_two_epochs": bool(best.get("epoch") and best["epoch"] >= epochs - 1),
        "wall_seconds": time.perf_counter() - started,
        "peak_gpu_memory_gib_max": max(json.loads(line)["peak_gpu_memory_gib"] for line in metrics_path.read_text(encoding="utf-8").splitlines()),
        "checkpoint": str(run_dir / ("model.full_dev_best.pth" if checkpoint_selection == "full_dev" else "model.devA_best.pth")),
        "test_split_used": False,
        "head_variant": head_variant or "efficient_global_pointer", "interaction_rank": interaction_rank,
        "lexicon_init": lexicon_init, "lexicon_cache_sha256": lexicon_sha,
    }
    with (run_dir / "run_summary.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(summary, stream, indent=1, allow_nan=False)
        stream.write("\n")
    logger.info(f"best {checkpoint_selection} epoch={summary['best_epoch']} f1={best.get('f1'):.5f}")
    logger.info("End Training")


if __name__ == "__main__":
    main()
