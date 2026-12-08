"""Final B1 teacher: mask-corrected pointer predictions plus unoccupied library road spans.
Neural inference requires externally prepared public resources and a teacher checkpoint.
"""
import argparse, json, sys
from pathlib import Path
from runtime_resources import ROOT, GT, TOKENIZER, ADMIN
from annot_common import MAP_GTBERT, to_annotation
from prepare_gtbert_text_admin5_20260614 import load_admin_names, build_prefix_admin_ids
from silver_metrics import windows
def fill(base, cands):
    """Add candidates that overlap nothing already present: longest first, then leftmost."""
    taken, out = [(p[1], p[2]) for p in base], set(base)
    for t, a, b in sorted(cands, key=lambda s: (s[1] - s[2], s[1])):
        if all(b <= x or a >= y for x, y in taken):
            out.add((t, a, b)); taken.append((a, b))
    return out


class HotlineParser:
    def __init__(self, roads_path, device="cuda"):
        global torch, diagnostic_core, maskfix_wrapper, DataLoader, BertConfig, BertTokenizerFast
        global load_pickle, LEBertProcessor, NerDataset, tokenize_with_native_offsets
        global EfficientGlobalPointerNet5, label_levels_for_categories, scorer
        from runtime_resources import enable_upstream
        enable_upstream()
        prev = sys.argv; sys.argv = [prev[0]]
        import torch
        import diagnostic_core, maskfix_wrapper
        from torch.utils.data import DataLoader
        from transformers import BertConfig, BertTokenizerFast
        from data_processing.utils import load_pickle
        from data_processing.data_process_for_le import LEBertProcessor, NerDataset
        from data_processing.span_alignment_v2 import tokenize_with_native_offsets
        from model.model import EfficientGlobalPointerNet5, label_levels_for_categories
        import score_reproduction_gap_attribution_20260917 as scorer
        sys.argv = prev
        data = GT / "datasets_prepared_text_admin5"
        train = json.loads((data / "CADD/train.json").read_text(encoding="utf-8"))
        self.cats = list(dict.fromkeys(str(l["type"]) for r in train for l in r["labels"]))
        args = scorer.args_for(data, "CADD")
        cache = GT / "result/cadd_repro_paperconfig_20260613_run1/cache"
        tok_dir = TOKENIZER
        self.tok = BertTokenizerFast.from_pretrained(str(tok_dir), do_lower_case=True, local_files_only=True)
        p = self.proc = LEBertProcessor.__new__(LEBertProcessor)
        p.max_word_num = args.max_word_num
        p.word_embedding = load_pickle(cache / "word_embedding.pkl")
        p.word_vocab = load_pickle(cache / "word_vocab.pkl")
        p.trie_tree = load_pickle(cache / "trie_tree.pkl")
        self.pad = p.word_vocab.convert_token_to_id("[PAD]")
        cfg = BertConfig.from_pretrained(tok_dir, local_files_only=True)
        cfg.num_labels = len(self.cats); cfg.add_layer = args.add_layer
        cfg.admin_vocab_size = args.admin_vocab_size; cfg.learned_level_crf = args.learned_level_crf
        cfg.level_vocab_size = args.level_vocab_size
        cfg.label_level_ids = label_levels_for_categories(dict(enumerate(self.cats)), len(self.cats))
        cfg.word_vocab_size = p.word_embedding.shape[0]; cfg.word_embed_dim = p.word_embedding.shape[1]
        maskfix_wrapper.apply_patch()
        self.model = EfficientGlobalPointerNet5(str(tok_dir), cfg, len(self.cats), args.head_size, cfg.hidden_size)
        ckpt = GT / "result/maskfix_cadd_text_admin5_seed1234/model.full_dev_best.pth"
        self.model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)
        self.device = device
        self.model.to(device).eval()
        self.admin_names = load_admin_names(ADMIN)
        self.roads = set(json.loads(Path(roads_path).read_text(encoding="utf-8"))["roads"])
        self.road_lens = sorted({len(r) for r in self.roads})

    def _model_spans(self, texts):
        flat = [(n, o, w) for n, t in enumerate(texts) for o, w in windows(t)]
        ws = [w for _n, _o, w in flat]
        internal = [[w, build_prefix_admin_ids(w, *self.admin_names)[0], self.proc.build_char_word_ids(w), None] for w in ws]
        ds = NerDataset(internal, self.tok, len(self.cats), {c: i for i, c in enumerate(self.cats)},
                        maxlen=128, word_pad_id=self.pad, max_word_num=self.proc.max_word_num)
        offsets = [tokenize_with_native_offsets(self.tok, w, 128)[1] for w in ws]
        raw, k = [set() for _ in texts], 0
        with torch.inference_mode():
            for batch, adm, wid, wm, _l in DataLoader(ds, batch_size=64, shuffle=False, num_workers=0):
                ids, att, tt = (batch[x].squeeze(1).to(self.device) for x in ("input_ids", "attention_mask", "token_type_ids"))
                sc, _ = self.model(ids, att, tt, adm.to(self.device), wid.to(self.device), wm.to(self.device))
                sc, am = sc.float().cpu().numpy(), att.cpu().numpy()
                for j in range(len(sc)):
                    n, o, _w = flat[k]
                    raw[n] |= {(t, a + o, b + o) for t, a, b in diagnostic_core.scan_scores(sc[j], offsets[k], am[j], self.cats)[0]}
                    k += 1
        return [to_annotation(r, MAP_GTBERT) for r in raw]

    def parse(self, texts):
        """texts -> list of sets of (type, start, end) in the 11 hotline types."""
        out = []
        for t, spans in zip(texts, self._model_spans(texts)):
            roads = {("road", i, i + n) for n in self.road_lens for i in range(len(t) - n + 1) if t[i:i + n] in self.roads}
            out.append(fill(spans, roads))
        return out


def road_candidates(text, roads):
    return {('road', i, i+n) for n in sorted({len(r) for r in roads})
            for i in range(len(text)-n+1) if text[i:i+n] in roads}

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--roads', required=True)
    ap.add_argument('--device', default='cpu')
    a = ap.parse_args()
    rows = [json.loads(line) for line in Path(a.input).read_text(encoding='utf-8').splitlines() if line.strip()]
    parser = HotlineParser(a.roads, a.device)
    with Path(a.output).open('w', encoding='utf-8') as f:
        for row, spans in zip(rows, parser.parse([x['text'] for x in rows])):
            f.write(json.dumps({'id':row['id'], 'spans':sorted(spans)}, ensure_ascii=False)+'\n')
if __name__ == '__main__':
    main()
