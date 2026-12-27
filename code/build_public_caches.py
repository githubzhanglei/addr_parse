"""Build the two public lexicons from an empty or partially populated resource tree."""
from pathlib import Path
import sys

PARTS = ("trie_tree.pkl", "word_embedding.pkl", "word_vocab.pkl")


def prepare_cache(args):
    folder = Path(args.data_path)
    folder.mkdir(parents=True, exist_ok=True)
    args.overwrite = not all((folder / name).is_file() and (folder / name).stat().st_size
                             for name in PARTS)
    return folder


def main():
    from runtime_resources import GT, TOKENIZER, enable_upstream
    enable_upstream()
    saved = sys.argv
    try:
        sys.argv = saved[:1]
        import numpy as np
        from transformers import BertTokenizerFast
        from data_processing.data_process_for_le import LEBertProcessor
        from score_reproduction_gap_attribution_20260917 import args_for
        tok = BertTokenizerFast.from_pretrained(TOKENIZER, do_lower_case=True, local_files_only=True)
        for dataset in ("CADD", "GeoETA"):
            args = args_for(GT / "datasets_prepared_text_admin5", dataset)
            folder = prepare_cache(args)
            mode = "build" if args.overwrite else "reuse"
            np.random.seed(1234)  # upstream initializes the two special rows at random
            LEBertProcessor(args, tok, maxlen=128, max_word_num=args.max_word_num)
            if any(not (folder / part).stat().st_size for part in PARTS):
                raise RuntimeError(f"Incomplete cache for {dataset}")
            print(dataset, "PUBLIC_CACHE_READY", mode, flush=True)
    finally:
        sys.argv = saved


if __name__ == "__main__":
    main()
