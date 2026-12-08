# Database-guided distillation for colloquial Chinese address parsing through agreement on road name boundaries

The source parser supplies the initial labels. A municipal road list and a second
parser (M0) independently propose additions in gaps. The student learns from
the original labels plus additions on which both sources agree exactly.
Local manual annotations support development, evaluation and ancillary comparisons.
Training this student requires labeled public addresses, unlabeled local texts
and the local road list. Inference uses one trained student and public resources.
See [Agreement.md](Agreement.md) for the main method and controls.

## Software release 1.0.0

[Download the paper version](https://github.com/githubzhanglei/addr_parse/releases/tag/v1.0.0).
The release includes the training and evaluation scripts, the original evaluation
plan and its [English guide](protocol/English_guide.md). The file
`release_manifest.json` lists checksums for the distributed files.

The examples use invented work orders and road names. You can run them offline
after installing NumPy. Reproducing the study also requires restricted municipal
records, the local road list and separately obtained model resources. We exclude
the municipal inputs, per-record study outputs and trained weights from this release.
Keep real inputs and intermediate results outside the repository.

## Run the offline example

Use Python 3.11. Run the following commands from this directory.

```sh
python -m venv .venv
# Activate .venv using your operating system's command.
python -m pip install -r requirements.txt
python tests/test_joint.py
python tests/test_score_control.py
python tests/test_diagnostics.py
python tests/smoke.py
python tests/test_paired.py
python code/paired_sensitivity.py examples/paired_counts.csv --target D --seed 20261123 --draws 2000
python code/e_calibrated.py --scores examples/fictional_scores.json --calibration examples/calibration.json --evaluate examples/evaluation.json --output calibration_demo.json
python code/evaluate.py --input examples/metrics.json
```

The smoke check runs sliding windows, type mapping, longest-first non-overlapping
road insertion, penalized logistic calibration, the ten-step F1/2 threshold
iteration, typed exact-match scoring, and paired text bootstrap. All fifteen texts
and thirty road names were invented from scratch. The fixture labels only cover
their fictional roads. This check does not load a neural model, train a student,
or reproduce a scientific evaluation.

The joint example also checks agreement, boundary conflicts, disagreement masks,
deterministic sampling and direct inference. After installing the model dependencies,
run `python tests/test_mask.py` for a CPU gradient check.

## Source layout

- `code/joint_labels.py` constructs training targets and matched random controls.
- `code/high_score.py` selects the same number of additions by the frozen parser's score.
- `code/road_errors.py` partitions false road predictions, including boundary errors.
- `code/check_additions.py` checks the two selection rules against a separate annotated set.
- `code/group_influence.py` recomputes the difference after dropping each name group in turn.
- `code/direct_agreement.py` applies agreement at inference.
- `code/masked_loss.py` implements the optional disagreement control.

- `code/parse_hotline_spans.py`: final B1 teacher inference and road insertion.
- `code/stepC_train.py`: final shared trainer including `--epochs 0` handling.
- `code/e_calibrated.py`: final groupwise Platt fit and F1/2 iteration, exposed
  through explicit local JSON inputs instead of historical evaluation databases.
- `code/evaluate.py`: simple exact span scoring and single-pair bootstrap.
- `code/matched_lookup.py`: preparation of matched training labels and application of inference lookup.
- `code/span_counts.py`: four-type counts from decoded, mapped predictions.
- `code/paired_sensitivity.py`: paired, seed-averaged analysis. See [the analysis guide](Analysis.md).
- `code/build_public11.py`: eleven-type conversion of locally prepared public data.
- `code/*` helper modules: import dependencies needed by the above paths.
- `patches/`: changes to upstream GTBERT-Pointer source; upstream code is acquired
  separately and retains CC BY 4.0 attribution. See THIRD_PARTY_NOTICES.md.
- `protocol/PROTOCOL_at_69afba0.md`: byte-for-byte protocol snapshot with SHA256
  `bcee80f09ca51c737214f89a7231fd6be01561abf7d24a09fd6b9e495b19c266`.

## Prepare neural-model resources locally

The following steps are optional and require the resources' own licences and
access conditions. No external download is performed by the example scripts.

1. Obtain **version 2** of Jiachen Huang's GTBERT-Pointer distribution from
   https://doi.org/10.6084/m9.figshare.28823981.v2 . Extract the code archive so the
   resulting directory is `resources/GTBERT-Pointer-main/`. Its bundled public CADD
   and GeoETA archives remain local; neither corpus is redistributed here.
2. Apply the supplied patch and verify every required module:
   `python code/apply_upstream_patch.py --root resources/GTBERT-Pointer-main`.
   It uses `git apply`; Git must be installed. It changes only the separately
   acquired source directory. The original archive must match the pinned source.
3. Obtain `google-bert/bert-base-chinese` from
   https://huggingface.co/google-bert/bert-base-chinese and save its config,
   vocabulary, tokenizer files, and PyTorch model files in
   `resources/bert-base-chinese/`. The model is loaded with `local_files_only=True`.
4. Obtain the upstream administrative-name tables and Tencent 200-dimensional
   static embedding resource via the distribution's data instructions. Put the
   administrative tables in `resources/Administrative_divisions_level1_5/` with
   columns including `name`, files `provinces.csv`, `cities.csv`, `areas.csv`,
   `streets.csv`, and `villages.csv`. Put the vector text file at
   `resources/embeddings/tencent-ailab-embedding-zh-d200-v0.2.0-s.txt`.
5. Install `requirements-model.txt` (choose the appropriate PyTorch installation
   for your machine). Prepare public rows for each corpus as
   `resources/GTBERT-Pointer-main/datasets_prepared_text_admin5/{CADD,GeoETA}/{train,dev,test}.json`
   and `labels.json`. Rows use `text`, inclusive `start_idx`/`end_idx` labels, and
   one `admin` integer per character. Administrative IDs are constructed from the
   text's administrative prefix with `load_admin_names` and `build_prefix_admin_ids`
   in `code/prepare_gtbert_text_admin5_20260614.py`; they must not be copied from
   gold labels. Run `python code/prepare_public_data.py --cadd resources/GTBERT-Pointer-main/datasets/CADD/CADD.zip --geoeta resources/GTBERT-Pointer-main/datasets/GeoETA/GeoETA.zip --admin resources/Administrative_divisions_level1_5 --output resources/GTBERT-Pointer-main/datasets_prepared_text_admin5`.
6. Build public-only lexicon caches using the patched `LEBertProcessor` and
   `args_for` helper, separately for CADD and GeoETA. For each corpus run
   `LEBertProcessor(args_for(data_root, corpus), tokenizer, maxlen=128,
   max_word_num=3)`. The processor builds `word_vocab.pkl`, `word_embedding.pkl`,
   and `trie_tree.pkl` in
   `resources/GTBERT-Pointer-main/result/{cadd,geoeta}_repro_paperconfig_20260613_run1/cache/`.
   Run `python code/build_public_caches.py` to carry out this step.
   Only load locally trusted pickle caches. Their absence is an input preparation
   error, not an instruction to copy the authors' caches.
7. Run `python code/build_public11.py --source resources/GTBERT-Pointer-main/datasets_prepared_text_admin5 --output resources/public11`.

For another location set the environment variable `ADDR_RESOURCES` to your local
resource directory before launching a model command.

### Public JSON format

CADD's original BIO tokens are concatenated in sequence; each contiguous typed
entity becomes a label with zero-based inclusive character endpoints. GeoETA's
character/tag sequences are converted from their B/I/E/S tags the same way.
Retain each distribution's existing split membership and order. Save one JSON
array per split. For each row compute:

```python
by_level, max_len = load_admin_names(admin_directory)
row['admin'] = build_prefix_admin_ids(row['text'], by_level, max_len)[0]
```

`labels.json` is the corpus's ordered type list. Teacher categories are read in
first-occurrence order from CADD training labels. Creating a different order or
different public vocabulary changes model/checkpoint compatibility. These steps
describe the interface; independent public preparation and local training still
need to be validated before any reproduction claim.

## Teacher and student inputs

The teacher additionally needs your locally trained public CADD checkpoint at
`resources/GTBERT-Pointer-main/result/maskfix_cadd_text_admin5_seed1234/model.full_dev_best.pth`.
It is not bundled. Run `python code/train_teacher.py --seed 1234` after preparing
the resources above. This launches the final teacher trainer with the runtime
mask correction, 10 epochs, batch size 24, learning rate 1e-5, sequence length 128,
and full-public-development-set checkpoint selection. The teacher's word
embeddings are initialized from the pretrained vectors in the CADD cache,
matching the configuration used for the reported study. The release launcher creates
a deterministic A/B partition whose counts are pooled for full-dev selection;
the historical A/B audit partition is not bundled. This release does not claim
that a newly trained checkpoint will match the authors' teacher. To parse:

```sh
python code/parse_hotline_spans.py --input examples/fictional_work_orders.jsonl --roads examples/fictional_roads.json --output teacher_predictions.jsonl --device cpu
```

The trainer takes `--payload local_payload.json` with:

```json
{"train":{"local-id":"locally held text"},"dev":[{"id":"dev-id","text":"locally held text","stratum":"group","gold":[["road",0,3]]}],"eval400":[{"key":"evaluation-key","text":"locally held text"}]}
```

The payload illustrates the schema. Omit `dev` entirely for training without local human labels. If supplied, its
mapped gold spans are used only to report a score after training. The optional `eval400` list can have any length. Its keys
identify the predictions in `eval400pred_c2.json`. Character spans in this
payload and all hotline predictions use zero-based, end-exclusive offsets.
The public corpus files use inclusive endpoints as described above.

### Prepare the two public models, source labels and single-source controls

Prepare `resources/weak_pool.json` as `{"items":[{"id":"local-id"}]}`, with
one item per training text in the intended order. Also prepare `pool.jsonl`
with one object per training text, using the same string `id` and a `text`
field identical to the payload. In `local_roads.json`, supply a `roads` array
of distinct road names with at least three characters each. The stand-alone
teacher accepts the list as supplied. The matched utility drops shorter entries.

1. Train the public starting model M0 once. Run the source parser MA with
   the empty road list. Convert these spans into the paired training files
   P (unchanged) and PK (completed). The converter uses the first ten hex
   digits of SHA-1 of the UTF-8 training ID as required by the trainer. Keep
   these identifiers private.
2. Run the two controls from the same M0 checkpoint using `--arm c2` for each.
   The `st` arm would generate labels from M0 itself, a separate control.
3. Use C's default decoded predictions to compute the inference-lookup
   baseline. Keep D's default predictions unchanged.

```sh
python code/stepC_train.py --arm base --seed 1234 --payload local_payload.json --pool resources/weak_pool.json --public_dir resources/public11 --predict_pool --out local_runs/base
python code/parse_hotline_spans.py --input pool.jsonl --roads examples/empty_roads.json --output source.jsonl --device cpu
python code/matched_lookup.py labels --payload local_payload.json --roads local_roads.json --predictions source.jsonl --out local_labels
python code/stepC_train.py --arm c2 --payload local_payload.json --pool resources/weak_pool.json --labels local_labels/P.json --init local_runs/base/model_base.pth --epochs 2 --lr 1e-5 --seed 1234 --save_model --out local_runs/C1234
python code/stepC_train.py --arm c2 --payload local_payload.json --pool resources/weak_pool.json --labels local_labels/PK.json --init local_runs/base/model_base.pth --epochs 2 --lr 1e-5 --seed 1234 --save_model --out local_runs/D1234
python code/decode_archive.py local_runs/C1234/eval400scores_c2.json C1234.json
python code/decode_archive.py local_runs/D1234/eval400scores_c2.json D1234.json
python code/matched_lookup.py lookup --payload local_payload.json --roads local_roads.json --predictions C1234.json --out C_lookup1234
```

Continue with [Agreement.md](Agreement.md) for the proposed student.
Repeat the student, decoding and lookup commands with seeds 2025 and 42, changing
the output and prediction paths for each. Keep M0, labels, evaluation keys
and order fixed. Supply evaluation rows for lookup and paired scoring.
The label and lookup utilities refuse to overwrite their output files.
See [Analysis.md](Analysis.md) for the conversion from predictions to scores.
Private pool construction, additional experimental variants and figure
generation require separate inputs or scripts.

## Calibration and evaluation schema

Scores are a JSON object keyed by an arbitrary local text key, each value a list
of `[type, start, end, raw_score]` candidates. The original scoring path retains
candidates strictly above -3 before rounding stored scores to four decimals.
Supply prefiltered candidates to the calibration script. Do not reapply the
filter to exported scores, since a retained candidate may round to -3.
The trainer also exports predictions using the raw zero threshold at full precision.
For the matched comparisons use decode_archive.py on the stored scores. Calibration/evaluation files are arrays of
`{"key":"example-key","gold":[["road",0,3]]}`. Use disjoint calibration and
evaluation keys. The groups are POI, road, community/road number, and all other
types. A group absent from calibration produces no calibrated predictions.
The threshold iteration is capped at ten steps, matching the original method;
the output includes its trace. It is a data-dependent procedure, and convergence
on arbitrary inputs is not guaranteed.

The metrics input is an array of `{"gold":[["road",0,3]],"prediction":[["road",0,3]]}`.
Optional `prediction_a`/`prediction_b` enable paired text bootstrap. Character
spans are zero-based, end-exclusive, exact and typed. Inputs should be sets of
unique spans represented as JSON arrays.

## Limits and licences

The included tests use fictional inputs.
The private evaluation sets, standard address database, and learned student
weights are excluded, so the reported study numbers cannot be reconstructed
from this package alone. The protocol snapshot is provided for hash comparison;
it is a preserved historical record, including its original local path references.
Author scripts use MIT; see THIRD_PARTY_NOTICES.md for the attributed upstream
patch and external-resource conditions.

## Endpoint audit on public data

The original endpoint-labelability counting logic is provided with explicit local
paths. It reads only the public-data preparation supplied by the person running
it and writes aggregate totals and counts by label type. It does not reproduce
training scores or make claims about the upstream authors' own preprocessing.

```sh
python code/audit_pointer_label_offbyone.py --data-root resources/GTBERT-Pointer-main/datasets_prepared_text_admin5 --tokenizer resources/bert-base-chinese --upstream resources/GTBERT-Pointer-main --output local_audit
```

`--help` works without loading model libraries or data. Use the same preparation,
tokenizer settings and maximum length when comparing encoding percentages.
