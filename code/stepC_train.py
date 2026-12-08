"""Train the public starting model or a student with locally supplied span labels."""
import argparse, hashlib, json, math, pickle, random, sys, time
from collections import Counter
from pathlib import Path

from runtime_resources import ROOT, GT, TOKENIZER, ADMIN, enable_upstream
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--payload", type=Path, required=True, help="Local JSON payload, see README schema")
ap.add_argument("--arm", required=True, choices=["base", "cont", "st", "ds", "ours", "c2", "soft"])
ap.add_argument("--labels", default="", help="c2 pseudo-label JSON with a labels dictionary keyed by short training ID")
ap.add_argument("--min_steps", type=int, default=0, help="at least this many steps per epoch; cycle public windows for base, hotline windows otherwise")
ap.add_argument("--public_dir", type=Path, default=ROOT / "public11")
ap.add_argument("--pool", type=Path, default=ROOT / "weak_pool.json")
ap.add_argument("--infer",action="store_true",help="Load --init and decode eval400 without training data")
ap.add_argument("--export-scores", action="store_true", help="With --infer, also save the local merged score archive")
ap.add_argument("--save_model", action="store_true")
ap.add_argument("--predict_pool", action="store_true")
ap.add_argument("--out", required=True)
ap.add_argument("--init", default="")
ap.add_argument("--epochs", type=int, default=None, help="default: base 6, others 2; 0 skips training and only scores evaluation/pool")
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--batch", type=int, default=24)
ap.add_argument("--lam", type=float, default=1.0, help="weight of the hotline loss")
ap.add_argument("--seed", type=int, default=1234)
ap.add_argument("--smoke", type=int, default=0, help="N public rows / N steps per epoch (CPU check)")
ap.add_argument("--ignore",help="Optional c2 disagreement mask JSON")
a = ap.parse_args()
if a.export_scores and not a.infer:
    ap.error("--export-scores requires --infer")
if a.ignore:
    if a.arm != "c2":
        ap.error("--ignore requires --arm c2")
    from masked_loss import masked_global_pointer_crossentropy
payload = json.loads(a.payload.read_text(encoding="utf-8"))
for _row in payload.get("dev",[]):
    _row["gold"] = {tuple(s) for s in _row["gold"]}
enable_upstream()
HERE = Path(__file__).resolve().parent
prev = sys.argv; sys.argv = [prev[0]]
import numpy as np
import torch
import maskfix_wrapper
from torch.utils.data import DataLoader, Dataset
from transformers import BertConfig, BertTokenizerFast, get_linear_schedule_with_warmup
try:
    from transformers import AdamW          # same optimizer resolution as gtbert_gp_train.py
except ImportError:
    from torch.optim import AdamW
from data_processing.utils import load_pickle
from data_processing.vocab import Vocabulary
from data_processing.data_process_for_le import LEBertProcessor, NerDataset
from data_processing.span_alignment_v2 import tokenize_with_native_offsets, encode_half_open_span
from loss_function.loss_fun import global_pointer_crossentropy
from model.model import EfficientGlobalPointerNet5, LABEL_LEVELS
from utils.tools import setup_seed
from diagnostic_core import legacy_decode
import score_reproduction_gap_attribution_20260917 as scorer
from prepare_gtbert_text_admin5_20260614 import load_admin_names, build_prefix_admin_ids
from silver_metrics import windows
from annot_common import TYPES, to_annotation, score
from stepC_lib import build_sites, window_sites, pool_sure, hot_loss
sys.argv = prev

EPOCHS = a.epochs if a.epochs is not None else (6 if a.arm == "base" else 2)
setup_seed(a.seed)
dev_ = torch.device("cuda" if torch.cuda.is_available() and not a.smoke else "cpu")
OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
t0 = time.time()
log = lambda *x: print(f"[{a.arm} {time.time() - t0:6.0f}s]", *x, file=sys.stderr, flush=True)

CATS = list(TYPES); C2I = {c: i for i, c in enumerate(CATS)}; T = len(CATS)
IDENT = {t: t for t in TYPES}
MAXLEN = 128
TOK = TOKENIZER
tok = BertTokenizerFast.from_pretrained(str(TOK), do_lower_case=True, local_files_only=True)
by_level, max_len = load_admin_names(ADMIN)
a0 = scorer.args_for(GT / "datasets_prepared_text_admin5", "GeoETA")        # model hyper-parameters (paper config)
caches = [GT / "result" / f"{d}_repro_paperconfig_20260613_run1" / "cache" for d in ("cadd", "geoeta")]
words, seen = [], set()
for c in caches:                           # union of the two public corpus vocabularies (ids only: the released
    for w in load_pickle(c / "word_vocab.pkl").idx2token[2:]:      # model trains its word embeddings from scratch)
        if w not in seen:
            seen.add(w); words.append(w)
proc = LEBertProcessor.__new__(LEBertProcessor)
proc.max_word_num = a0.max_word_num
proc.word_vocab = Vocabulary(words, vocab_type="word")
proc.trie_tree = load_pickle(caches[1] / "trie_tree.pkl")
PAD = proc.word_vocab.convert_token_to_id("[PAD]")


def internal(text, admin=None, ents=()):
    return [text, admin if admin is not None else build_prefix_admin_ids(text, by_level, max_len)[0],
            proc.build_char_word_ids(text), None, *ents]


def ner(rows):
    return NerDataset(rows, tok, T, C2I, maxlen=MAXLEN, word_pad_id=PAD, max_word_num=proc.max_word_num)


class Indexed(Dataset):
    def __init__(self, base): self.base = base
    def __len__(self): return len(self.base)
    def __getitem__(self, i): return (i, *self.base[i])


def collate(items):
    idx = [x[0] for x in items]
    ctx = {k: torch.stack([x[1][k] for x in items]).squeeze(1) for k in items[0][1]}
    return idx, ctx, *(torch.stack([x[j] for x in items]) for j in range(2, 6))


def forward(model, ctx, adm, wid, wm):
    return model(ctx["input_ids"].to(dev_), ctx["attention_mask"].to(dev_), ctx["token_type_ids"].to(dev_),
                 adm.to(dev_), wid.to(dev_), wm.to(dev_))[0]


def soft_global_pointer_crossentropy(y_true, y_pred):
    """per (example, type) log(1 + sum_i (1 - t_i) e^{s_i}) + log(1 + sum_i t_i e^{-s_i}).
    Equals global_pointer_crossentropy for 0/1 targets; with t_i = P(span i is true) it upper-bounds the expected hard
    loss (Jensen, log(1 + x) is concave)."""
    bh = y_pred.shape[0] * y_pred.shape[1]
    s, t = torch.reshape(y_pred, (bh, -1)), torch.reshape(y_true, (bh, -1))
    neg = torch.where(t < 1, s + torch.log1p(-t.clamp(max=1 - 1e-6)), torch.full_like(s, -1e12))
    pos = torch.where(t > 0, -s + torch.log(t.clamp(min=1e-12)), torch.full_like(s, -1e12))
    zero = torch.zeros_like(s[..., :1])
    return torch.mean(torch.logsumexp(torch.cat([neg, zero], -1), -1) + torch.logsumexp(torch.cat([pos, zero], -1), -1))


_s, _y = torch.randn(3, 4, 6, 6) * 3, (torch.rand(3, 4, 6, 6) < 0.1).float()
assert abs(float(soft_global_pointer_crossentropy(_y, _s)) - float(global_pointer_crossentropy(_y, _s))) < 1e-4, "SOFT_LOSS"


# ---- model ---------------------------------------------------------------------------------------------------
maskfix_wrapper.apply_patch()
cfg = BertConfig.from_pretrained(TOK, local_files_only=True)
cfg.num_labels = T; cfg.add_layer = a0.add_layer; cfg.admin_vocab_size = a0.admin_vocab_size
cfg.learned_level_crf = a0.learned_level_crf; cfg.level_vocab_size = a0.level_vocab_size
cfg.label_level_ids = [{**LABEL_LEVELS, "room": LABEL_LEVELS["cellno"], "ref": 0}.get(c, 0) for c in CATS]
cfg.word_vocab_size = proc.word_vocab.size; cfg.word_embed_dim = 200
model = EfficientGlobalPointerNet5(str(TOK), cfg, T, a0.head_size, cfg.hidden_size)
if a.arm != "base":
    model.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=True), strict=True)
model.to(dev_)

# ---- public data ---------------------------------------------------------------------------------------------
if not a.infer:
    pub = {s: json.loads((Path(a.public_dir) / f"{s}.json").read_text(encoding="utf-8")) for s in ("train", "dev")}
    if a.smoke:
        pub = {s: v[:a.smoke] for s, v in pub.items()}
    pub_ds = {s: ner([internal(r["text"], r["admin"], [(l["start_idx"], l["end_idx"] + 1, l["type"]) for l in r["labels"]])
                      for r in v]) for s, v in pub.items()}
    g = torch.Generator(); g.manual_seed(a.seed)
    pub_loader = DataLoader(Indexed(pub_ds["train"]), batch_size=a.batch, shuffle=True, generator=g, collate_fn=collate)


# ---- prediction helpers ---------------------------------------------------------------------------------------
def predict_windows(texts, bs=64, thr=0.0):
    """-> per text: {(type, a, b): best score} for score > thr, window predictions merged in full-text offsets
    (iterating the dict gives the spans, so callers that expect a set of spans are unaffected)."""
    flat = [(n, o, w) for n, t in enumerate(texts) for o, w in windows(t)]
    ok, rows, offs = [], [], []
    for n, o, w in flat:
        try:
            offs.append(tokenize_with_native_offsets(tok, w, MAXLEN)[1])
        except Exception:                      # CoordinateStabilityError: character changes length when lower-cased
            continue
        ok.append((n, o)); rows.append(internal(w))
    out = [dict() for _ in texts]
    model.eval()
    with torch.no_grad():
        for b in range(0, len(rows), bs):
            _idx, ctx, adm, wid, wm, _l = collate([(k, *x) for k, x in enumerate(ner(rows[b:b + bs]))])
            sc = forward(model, ctx, adm, wid, wm).float().cpu().numpy()
            for k in range(len(sc)):
                n, o = ok[b + k]
                for c, i, j in np.argwhere(sc[k] > thr):
                    bd = legacy_decode(int(i), int(j), offs[b + k])
                    if bd is not None:
                        key = (CATS[c], bd[0] + o, bd[1] + o)
                        out[n][key] = max(out[n].get(key, -math.inf), float(sc[k][c, i, j]))
    model.train()
    return out, len(flat) - len(ok)


def eval_public():
    model.eval()
    tp = pr = gd = 0
    with torch.no_grad():
        for _i, ctx, adm, wid, wm, lab in DataLoader(Indexed(pub_ds["dev"]), batch_size=64, collate_fn=collate):
            p = forward(model, ctx, adm, wid, wm) > 0
            lab = lab.to(dev_) > 0
            tp += (p & lab).sum().item(); pr += p.sum().item(); gd += lab.sum().item()
    model.train()
    return 200 * tp / max(pr + gd, 1)


def eval_hotline():
    dev = payload["dev"]
    raw, n_skip = predict_windows([x["text"] for x in dev])
    preds = [to_annotation(r, IDENT) for r in raw]
    res = {"windows_skipped": n_skip}
    for scope in ["ALL"] + list(dict.fromkeys(x["stratum"] for x in dev)):
        idx = [k for k, x in enumerate(dev) if scope == "ALL" or x["stratum"] == scope]
        res[scope] = {"with_ref": score([(dev[k]["gold"], preds[k]) for k in idx]),
                      "without_ref": score([(dev[k]["gold"], preds[k]) for k in idx], drop=("ref",))}
    (OUT / f"devpred_{a.arm}.json").write_text(json.dumps(
        {hashlib.sha1(x["id"].encode("utf-8")).hexdigest()[:10]: sorted(p) for x, p in zip(dev, preds)}
    ), encoding="utf-8")
    return res


# ---- hotline windows for training ------------------------------------------------------------------------------
if a.infer:
    if a.arm!="c2" or not a.init or not payload.get("eval400"):
        ap.error("--infer needs --arm c2, --init and a nonempty eval400 list")
    rows=payload["eval400"]
    if len(set(x["key"] for x in rows))!=len(rows):
        ap.error("Duplicate evaluation key")
    raw, skipped=predict_windows([x["text"] for x in rows],thr=-3.0)
    scores={x["key"]:sorted([*k,round(v,4)] for k,v in r.items()) for x,r in zip(rows,raw)}
    from decode_archive import decode
    if a.export_scores:
        with (OUT/"scores.json").open("x",encoding="utf-8") as stream:
            json.dump(scores,stream)
    with (OUT/"predictions.json").open("x",encoding="utf-8") as stream:
        json.dump(dict(windows_skipped=skipped,pred=decode(scores)),stream)
    sys.exit(0)

weak = json.loads(Path(a.pool).read_text(encoding="utf-8"))["items"]
weak = [it for it in weak if it["id"] in payload["train"]]
hot, hst = [], Counter()
IGNORE = None
ign_key = lambda it: hashlib.sha1(it["id"].encode("utf-8")).hexdigest()[:10]
if a.ignore:
    _ig = json.loads(Path(a.ignore).read_text(encoding="utf-8"))["spans"]
    IGNORE = {k: [(t, int(s), int(e)) for t, s, e in v] for k, v in _ig.items()}

if a.arm != "base":
    pseudo = {}
    if a.arm == "st":
        texts = [payload["train"][it["id"]] for it in weak]
        raw, _skip = predict_windows(texts)
        pseudo = {it["id"]: to_annotation(r, IDENT) for it, r in zip(weak, raw)}
        hst["pseudo_spans"] = sum(len(v) for v in pseudo.values())
        log(f"self-training labels: {hst['pseudo_spans']} spans on {len(texts)} texts")
    if a.arm in ("c2", "soft"):  # same windows as st; the labels come from the file (soft: [type, start, end, q])
        lab = json.loads(Path(a.labels).read_text(encoding="utf-8"))["labels"]
        key = lambda it: hashlib.sha1(it["id"].encode("utf-8")).hexdigest()[:10]
        weak = [it for it in weak if key(it) in lab]  # a label file may cover only part of the pool
        if IGNORE is not None and IGNORE.keys()!=lab.keys():
            raise ValueError("Mask and label keys differ")
        pseudo = {it["id"]: {tuple(x[:3]): (float(x[3]) if a.arm == "soft" else 1.0) for x in lab[key(it)]} for it in weak}
        hst["pseudo_spans"] = sum(len(v) for v in pseudo.values())
    for it in weak:
        text = payload["train"][it["id"]]
        sites = build_sites(it, a.arm) if a.arm in ("ds", "ours") else []
        hst["texts"] += 1
        hst["sites"] += len(sites); hst["options"] += sum(len(s) for s in sites)
        hst["latent_sites"] += sum(len(s) > 1 for s in sites)
        for o, w in windows(text):
            try:
                _c, _off, smap, emap = tokenize_with_native_offsets(tok, w, MAXLEN)
            except Exception:
                hst["windows_unstable"] += 1
                continue
            hst["windows"] += 1
            if a.arm in ("st", "c2", "soft"):
                ents = [(s - o, e - o, t) for t, s, e in pseudo[it["id"]] if o <= s and e <= o + len(w)]
                soft = None
                if a.arm == "soft":  # (type id, token start, token end, target q) overriding the 1s of the label tensor
                    enc = lambda x, y: (lambda e: None if e is None else (e.token_start, e.token_end))(
                        encode_half_open_span(x, y, smap, emap))
                    soft = [(C2I[t], *te, q) for (t, s, e), q in pseudo[it["id"]].items() if o <= s and e <= o + len(w)
                            for te in [enc(s - o, e - o)] if te is not None]
                if a.arm == "c2" and IGNORE is not None:
                    enc_c = lambda x, y: (lambda e: None if e is None else (e.token_start, e.token_end))(
                        encode_half_open_span(x, y, smap, emap))
                    ign_spans = [(t, s, e) for t, s, e in IGNORE.get(ign_key(it), ()) if o <= s and e <= o + len(w)]
                    soft = [(C2I[t], *te) for t, s, e in ign_spans for te in [enc_c(s - o, e - o)] if te is not None]
                    hst["ignore_spans_in_windows"] += len(ign_spans)
                    hst["ignore_cells_in_windows"] += len(soft)
                    hst["ignore_spans_not_tokenisable"] += len(ign_spans) - len(soft)
                hot.append((internal(w, ents=ents), soft))
            else:
                enc = lambda x, y: (lambda e: None if e is None else (e.token_start, e.token_end))(
                    encode_half_open_span(x, y, smap, emap))
                ws = pool_sure(window_sites(sites, o, len(w), enc, C2I))
                hst["window_sites"] += len(ws); hst["window_options"] += sum(len(s) for s in ws)
                hot.append((internal(w), ws))
    log("hotline windows:", dict(hst))
hot_ds = ner([h[0] for h in hot])
hot_sites = [h[1] for h in hot]
hot_loader = DataLoader(Indexed(hot_ds), batch_size=a.batch, shuffle=True, generator=g, collate_fn=collate) if hot else None

# ---- training -----------------------------------------------------------------------------------------------
steps = max(len(pub_loader), a.min_steps) if a.arm == "base" else max(len(hot_loader), a.min_steps)
if a.smoke:
    steps = min(steps, 2)
param = list(model.named_parameters())
no_decay = ["bias", "gamma", "beta"]                # grouping copied from gtbert_gp_train.py
opt = AdamW([{"params": [p for n, p in param if not any(nd in n for nd in no_decay)], "weight_decay_rate": 0.01},
             {"params": [p for n, p in param if any(nd in n for nd in no_decay)], "weight_decay_rate": 0.0}], lr=a.lr)
sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps * EPOCHS), steps * EPOCHS)


def cycle(loader):
    while True:
        yield from loader


def predict_eval400(tag):
    """Export predictions when the payload includes evaluation texts."""
    ev = payload.get("eval400")
    if ev:
        scored = a.arm in ("c2", "soft", "base")  # keep scores down to -3 for the F1-optimal threshold
        raw, n_skip = predict_windows([x["text"] for x in ev], thr=-3.0 if scored else 0.0)
        pos = [{k: v for k, v in r.items() if v > 0} for r in raw]
        (OUT / f"eval400pred_{tag}.json").write_text(json.dumps(
            {"windows_skipped": n_skip, "pred": {x["key"]: sorted(to_annotation(r, IDENT)) for x, r in zip(ev, pos)}}), encoding="utf-8")
        if scored:
            (OUT / f"eval400scores_{tag}.json").write_text(json.dumps(
                {x["key"]: sorted([*k, round(v, 4)] for k, v in r.items()) for x, r in zip(ev, raw)}), encoding="utf-8")


if a.arm in ("c2", "soft"):
    predict_eval400("init")
pub_it = cycle(pub_loader)
hot_it = cycle(hot_loader) if hot_loader is not None else None
history, best = [], (-1.0, None)
model.train()
for ep in range(EPOCHS):
    tot = Counter()
    for step in range(steps):
        _i, ctx, adm, wid, wm, lab = next(pub_it)
        loss = global_pointer_crossentropy(lab.to(dev_), forward(model, ctx, adm, wid, wm))
        loss.backward()
        tot["public"] += loss.item()
        if a.arm in ("st", "ds", "ours", "c2", "soft"):
            idx, ctx, adm, wid, wm, lab = next(hot_it)
            pred = forward(model, ctx, adm, wid, wm)
            if a.arm == "c2" and IGNORE is not None:
                ign = torch.zeros(lab.shape, device=dev_)
                for k, i in enumerate(idx):
                    for c, ts, te in hot_sites[i] or ():
                        ign[k, c, ts, te] = 1.0
                labd = lab.to(dev_)
                tot["ignored_cells_applied"] += float((ign * (1 - labd)).sum().item())
                tot["ignore_cells_on_positives_protected"] += float((ign * labd).sum().item())
                tot["windows_with_ignore"] += sum(1 for i in idx if hot_sites[i])
                hl = masked_global_pointer_crossentropy(labd, pred, ign)
            elif a.arm in ("st", "c2"):
                hl = global_pointer_crossentropy(lab.to(dev_), pred)
            elif a.arm == "soft":
                y = lab.to(dev_).float().clone()
                for k, i in enumerate(idx):
                    for c, ts, te, q in hot_sites[i] or ():
                        y[k, c, ts, te] = q
                hl = soft_global_pointer_crossentropy(y, pred)
            else:
                L = ctx["attention_mask"].sum(1).tolist()
                parts = [hot_loss(pred[k], int(L[k]), hot_sites[i]) for k, i in enumerate(idx) if hot_sites[i]]
                hl = sum(parts) / len(idx) if parts else None
            if hl is not None:
                (a.lam * hl).backward()
                tot["hotline"] += hl.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=a0.clip_norm)
        opt.step(); sched.step(); opt.zero_grad()
        if not math.isfinite(tot["public"] + tot["hotline"]):
            raise RuntimeError("LOSS_NOT_FINITE")
    f1 = eval_public() if a.arm == "base" else float("nan")      # selection only in base; others: final model
    history.append({"epoch": ep + 1, "public_dev_f1": round(f1, 3), **{k: round(v / steps, 5) for k, v in tot.items()}})
    log(history[-1])
    if a.arm == "base" and f1 > best[0]:
        best = (f1, ep + 1)
        torch.save(model.state_dict(), OUT / "model_base.pth")
if a.arm == "base" and EPOCHS > 0:
    model.load_state_dict(torch.load(OUT / "model_base.pth", map_location=dev_, weights_only=True))
predict_eval400(a.arm)
if a.save_model:
    torch.save(model.state_dict(), OUT / f"model_{a.arm}.pth")
if a.predict_pool:  # scores for every pool text above -3; hashed ids, no text written
    ids = list(payload["train"])
    raw, _skip = predict_windows([payload["train"][i] for i in ids], thr=-3.0)
    (OUT / f"poolscores_{a.arm}.json").write_text(json.dumps(
        {hashlib.sha1(i.encode("utf-8")).hexdigest()[:10]: sorted([*k, round(v, 4)] for k, v in r.items())
         for i, r in zip(ids, raw)}), encoding="utf-8")
res = {"arm": a.arm, "epochs": EPOCHS, "steps_per_epoch": steps, "lr": a.lr, "lam": a.lam, "seed": a.seed,
       "smoke": a.smoke, "history": history, "best_epoch": best[1], "hotline_windows": dict(hst),
       "public_dev_f1": round(eval_public(), 3), "hotline_dev": eval_hotline() if payload.get("dev") else None, "seconds": round(time.time() - t0, 1)}
(OUT / f"result_{a.arm}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
log(f"Finished. Public development F1 {res['public_dev_f1']:.3f}")
