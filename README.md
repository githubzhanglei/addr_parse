# Preserving road name recognition in Chinese hotline address parsing with database-guided distillation


The source parser supplies the initial labels. A municipal road list and a second
parser (M0) independently propose additions in gaps. The student learns from
the original labels plus additions on which both sources agree exactly.
Local manual annotations support development, evaluation and ancillary comparisons.
Training this student requires labeled public addresses, unlabeled local texts
and the local road list. Inference uses one trained student and public resources.
See [Agreement.md](Agreement.md) for the main method and controls.

## Software release 1.0.4

[Download the paper version](https://github.com/githubzhanglei/addr_parse/releases/tag/v1.0.4).
The release includes the training and evaluation scripts, the original evaluation
plan and its [English guide](protocol/English_guide.md). The file
`release_manifest.json` lists checksums for the distributed files.

The examples use invented work orders and road names. You can run them offline
after installing NumPy. Reproducing the study also requires restricted municipal
records, the local road list and separately obtained model resources. We exclude
the municipal inputs, per-record study outputs and trained weights from this release.
Keep real inputs and intermediate results outside the repository.
[Analysis.md](Analysis.md#guide-to-the-study-tables) maps the scripts to Tables S1–S7.
Version 1.0.4 adds a text-free road retention calculation and tests for
score precision. It also aligns the final calibration threshold with the
four-decimal value used for the consensus evaluation.

## Run the offline example

Use Python 3.11. Run the following commands from this directory.

```sh
python -m venv .venv
# Activate .venv using your operating system's command.
python -m pip install -r requirements.txt
python code/demo_pipeline.py
python tests/test_retention.py
python tests/test_precision.py
python tests/test_surface_stats.py
python tests/test_evaluation_inputs.py
python tests/test_model_guards.py
python tests/test_release.py
python code/demo_agreement.py
python tests/test_joint.py
python tests/test_score_control.py
python tests/test_diagnostics.py
python tests/smoke.py
python tests/test_paired.py
python code/paired_sensitivity.py examples/paired_counts.csv --target D --seed 20261123 --draws 2000
python code/evaluate.py --input examples/metrics.json
```

Look for `FICTIONAL_PIPELINE_OK`. The pipeline builds inputs from the seven
reports below, runs the label and score selection commands, checks all 28
decisions, and counts road errors and recall by list coverage. Each rule
selects three distinct names. Neither rule reuses a shared name in its two
exclusive additions. A separate test covers repeated names. A second fixture
checks calibration and teacher scoring using simulated predictions.
The example starts from fixed labels and scores and does not train a neural
model. To inspect every intermediate file, pass `--out` with a new directory
outside the software tree. Otherwise the files are temporary.

The smoke check runs sliding windows, type mapping, longest-first non-overlapping
road insertion, penalized logistic calibration, the ten-step F1/2 threshold
iteration, typed exact-match scoring, and paired text bootstrap. All fifteen texts
and thirty road names were invented from scratch. The fixture labels only cover
their fictional roads. This check does not load a neural model, train a student,
or reproduce a scientific evaluation.

The smaller joint unit test also checks agreement, boundary conflicts, disagreement masks,
deterministic sampling and direct inference. After installing the model dependencies,
run `python tests/test_mask.py` for a CPU gradient check.

## Joint labeling in seven fictional reports

After the offline checks above, run `python code/demo_agreement.py` from any
extracted copy. The script uses the same matching, decoding, label generation,
score ranking and error counting functions as the study. It compares its output
with [the expected JSON](examples/agreement_expected.json) and prints
`AGREEMENT_DEMO_OK`. No weights, private inputs or network access are needed.

[The input](examples/agreement_demo.json) gives the road list, text, source
labels and fixed M0 scores. Positions count Unicode characters from zero and
exclude the end position. For each report the script keeps all source labels,
fills gaps independently from the list and from M0, and takes exact matches
between the additions. It ranks the eligible M0 additions across reports and
keeps as many as the agreement rule. Only then does it read the reference labels.

| Case | What happens | Agreement | High score |
| --- | --- | --- | --- |
| shared | Both find 云砚街. The source landmark 星塔 remains. | [0,3) | [0,3) |
| short | The list gives 星铃东路. M0 drops 路. | none | [0,3) |
| unlisted | M0 finds 银穗巷 outside the list. | none | [1,4) |
| lower | Both find 羽灯路 at a lower score. | [0,3) | none |
| offset | Both find 霜弦路 after two characters. | [2,5) | none |
| list_only | Only the list finds 桃符巷. | none | none |
| occupied | 瓷月街 overlaps the existing landmark 瓷月街剧院. | none | none |

Each rule adds three spans. One is shared. Agreement avoids the truncated
prediction but misses the correct unlisted road. The partial span counts as a
false positive and the missed full span as a false negative. These invented
scores illustrate label selection. They do not measure a trained student's accuracy.

## Where to run the remaining commands

The study read restricted consensus queries from controlled storage into
memory. The file examples here illustrate the input formats. Use files such
as `local_payload.json`, `queries.json` and `annotated.json` with text only
where storage is authorized. Otherwise use fictional data or supply inputs
in memory in an approved environment. Offsets and keys can still be sensitive.
For road retention only, `road_retention.py` needs no text or road list.

Use a separate, access-controlled **local** work folder outside the software
tree, version control and cloud synchronization. The shell examples below and
in the two guides use this setup. Start in the extracted software directory
with the Python environment active. Choose an empty work folder and replace
the example path. All subsequent relative inputs and outputs live there.

```sh
export SW="$PWD"
umask 077
mkdir -p "$HOME/address-local"
cd "$HOME/address-local" || exit 1
export ADDR_RESOURCES="$PWD/resources"
```

In PowerShell, choose a folder restricted to your account. Use these commands
from the software directory, then run the same single-line Python commands.

```powershell
$SW = (Get-Location).Path
$workDir = Join-Path $env:LOCALAPPDATA 'address-local'
New-Item -ItemType Directory -Force -Path $workDir | Out-Null
Set-Location -LiteralPath $workDir -ErrorAction Stop
$env:ADDR_RESOURCES = Join-Path $workDir 'resources'
```

Reserve `resources/` for public inputs, local caches and public-model resources.
Keep weak labels, queries, local road names, per-item outputs, scores, logs and
checkpoints in the protected work folder. Treat truncated keys as linkable.
Do not commit or distribute these files. Check output paths before each run,
use a new directory for each variant, and follow the data provider's retention
rules. The ignore patterns only reduce accidental staging. They cannot protect
files already tracked or deliberately added.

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
- `code/paired_sensitivity.py` reports paired F1 differences for the four types
  combined, roads alone and POIs alone. See [the analysis guide](Analysis.md).
- `code/build_public11.py`: eleven-type conversion of locally prepared public data.
- `code/*` helper modules: import dependencies needed by the above paths.
- `patches/`: changes to upstream GTBERT-Pointer source; upstream code is acquired
  separately and retains CC BY 4.0 attribution. See THIRD_PARTY_NOTICES.md.
- `protocol/PROTOCOL_at_69afba0.md`: byte-for-byte protocol snapshot with SHA256
  `bcee80f09ca51c737214f89a7231fd6be01561abf7d24a09fd6b9e495b19c266`.

## Prepare neural-model resources locally

Choose the PyTorch 2.10.0 build for your platform first. In a separate
environment, install the model dependencies from the protected work folder with
`python -m pip install -r "$SW/requirements-model.txt"` in a compatible environment.
The paths below assume `ADDR_RESOURCES` points to `resources/` here.

The following steps are optional and require the resources' own licences and
access conditions. No external download is performed by the example scripts.

1. Obtain **version 2** of Jiachen Huang's GTBERT-Pointer distribution from
   https://doi.org/10.6084/m9.figshare.28823981.v2 . Extract the code archive so the
   resulting directory is `resources/GTBERT-Pointer-main/`. Its bundled public CADD
   and GeoETA archives remain local; neither corpus is redistributed here.
2. Apply the supplied patch and verify every required module:
   `python "$SW/code/apply_upstream_patch.py" --root resources/GTBERT-Pointer-main`.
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

   **Verify the Tencent word vectors.** The uncompressed text file for the
   CADD teacher contains 2,000,000 vectors of 200 dimensions each. The local
   copy used to check the embedding cache has 3,816,288,989 bytes. Its SHA-256
   checksum is
   `aa16aa25f2d8af2c58bb9134877b42d5f05eaa4bd0acc35521fd802456ae2d33`.

   To compare your copy, run this command in the protected work folder with
   Python 3.11 or later, before converting line endings or changing the encoding.

   ```sh
   python -c "import hashlib, os, pathlib; print(hashlib.file_digest((pathlib.Path(os.environ['ADDR_RESOURCES']) / 'embeddings/tencent-ailab-embedding-zh-d200-v0.2.0-s.txt').open('rb'), 'sha256').hexdigest())"
   ```

5. Prepare public rows for each corpus as
   `resources/GTBERT-Pointer-main/datasets_prepared_text_admin5/{CADD,GeoETA}/{train,dev,test}.json`
   and `labels.json`. Rows use `text`, inclusive `start_idx`/`end_idx` labels, and
   one `admin` integer per character. Administrative IDs are constructed from the
   text's administrative prefix with `load_admin_names` and `build_prefix_admin_ids`
   in `code/prepare_gtbert_text_admin5_20260614.py`; they must not be copied from
   gold labels. Run `python "$SW/code/prepare_public_data.py" --cadd resources/GTBERT-Pointer-main/datasets/CADD/CADD.zip --geoeta resources/GTBERT-Pointer-main/datasets/GeoETA/GeoETA.zip --admin resources/Administrative_divisions_level1_5 --output resources/GTBERT-Pointer-main/datasets_prepared_text_admin5`.
6. Run `python "$SW/code/build_public_caches.py"`. The builder creates both
   cache directories under `resources/GTBERT-Pointer-main/result/`. For each
   corpus it checks the trie, vocabulary and embedding pickle files. A missing
   or empty component triggers a rebuild. A complete cache is reused. If inputs
   change or a file is damaged, start with a clean resource tree. Only load
   pickles generated from trusted sources.
7. Run `python "$SW/code/build_public11.py" --source resources/GTBERT-Pointer-main/datasets_prepared_text_admin5 --output resources/public11`.
   Expect 16,928 training and 4,955 development records.

For each public corpus, the upstream processor matches words in the **input
texts** of its training, development and test splits to build the lexicon.
Public test labels play no part in word selection. No hotline texts enter the
public lexicon. Keeping the original vocabulary order matters for checkpoint
compatibility. On a fresh build the script sets NumPy's seed to 1234 for each
corpus. Historically, the [PAD] and [UNK] rows were initialized without a
fixed seed. Other vectors and both vocabularies matched the archived resources
in our check. A new training run may produce different weights.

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

Model training is optional and requires separate resources. Skip the training
commands when checking the offline example. For the full-pool comparisons,
the trainer requires distinct IDs and exact coverage across `train`, pool and
the label file for each supervised arm. Use matching subsets for the separate
100-text controls. Check `pool_coverage` and `hotline_windows` in the local
run summary. The latter records unstable windows and, when requested, skipped
pool prediction windows. Resolve discrepancies before comparing systems.


The teacher additionally needs your locally trained public CADD checkpoint at
`resources/GTBERT-Pointer-main/result/maskfix_cadd_text_admin5_seed1234/model.full_dev_best.pth`.
Use `--checkpoint` with the parser to select a different local checkpoint.
The weights are not bundled. Run `python "$SW/code/train_teacher.py" --seed 1234` after preparing
the resources above. This launches the final teacher trainer with the runtime
mask correction, 10 epochs, batch size 24, learning rate 1e-5, sequence length 128,
and full-public-development-set checkpoint selection. The teacher's word
embeddings are initialized from the pretrained vectors in the CADD cache,
matching the configuration used for the reported study. The release launcher creates
a deterministic A/B partition whose counts are pooled for full-dev selection;
the historical A/B audit partition is not bundled. This release does not claim
that a newly trained checkpoint will match the authors' teacher. To parse:

```sh
python "$SW/code/parse_hotline_spans.py" --input "$SW/examples/fictional_work_orders.jsonl" --roads "$SW/examples/fictional_roads.json" --output teacher_predictions.jsonl --device cpu
```

Use a new or empty `--out` directory for each run of `stepC_train.py`.
For public-only M0 training, omit `--init`, `--pool` and `--payload`. Predicting
on a pool requires both pool and payload. Every student run and every
`--epochs 0` run requires existing weights via `--init`. Zero epochs performs
no training. A positive `--smoke N` limits each public split to N rows and
each epoch to at most two CPU steps. Development scores omitted during
training appear as JSON `null`. Both teacher and student use zero weight decay.

The study commands use `base` and `c2`. Other trainer arms need separate
inputs. Leave the optional upstream administrative augmentation and
invariance switches off. Their extensions are outside this distribution.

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

Prepare `weak_pool.json` as `{"items":[{"id":"local-id"}]}`, with
one item per training text in the intended order. Include `eval400` for the
scoring commands below or use `--infer --export-scores` later. Also prepare `pool.jsonl`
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
3. The commands below assume `eval400` is present. For separate queries see
   [Agreement.md](Agreement.md). Use C's default decoded predictions to compute the inference-lookup
   baseline. Keep D's default predictions unchanged.

```sh
python "$SW/code/stepC_train.py" --arm base --seed 1234 --payload local_payload.json --pool weak_pool.json --public_dir resources/public11 --predict_pool --out local_runs/base
python "$SW/code/parse_hotline_spans.py" --input pool.jsonl --roads "$SW/examples/empty_roads.json" --output source.jsonl --device cpu
python "$SW/code/matched_lookup.py" labels --payload local_payload.json --roads local_roads.json --predictions source.jsonl --out local_labels
python "$SW/code/stepC_train.py" --arm c2 --payload local_payload.json --pool weak_pool.json --labels local_labels/P.json --init local_runs/base/model_base.pth --epochs 2 --lr 1e-5 --seed 1234 --save_model --out local_runs/C1234
python "$SW/code/stepC_train.py" --arm c2 --payload local_payload.json --pool weak_pool.json --labels local_labels/PK.json --init local_runs/base/model_base.pth --epochs 2 --lr 1e-5 --seed 1234 --save_model --out local_runs/D1234
python "$SW/code/decode_archive.py" local_runs/C1234/eval400scores_c2.json C1234.json
python "$SW/code/decode_archive.py" local_runs/D1234/eval400scores_c2.json D1234.json
python "$SW/code/matched_lookup.py" lookup --payload local_payload.json --roads local_roads.json --predictions C1234.json --out C_lookup1234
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
of `[type, start, end, stored_score]` candidates. The original scoring path retains
candidates strictly above -3 before rounding stored scores to four decimals.
Supply prefiltered candidates to the calibration script. Do not reapply the
filter to exported scores, since a retained candidate may round to -3.
For M0 and the students, `--infer` writes `predictions.json` by testing the
stored scores strictly above zero. Use `--export-scores` with it to retain
the score archive. Alternatively, run `decode_archive.py` on stored scores.
The trainer's `devpred_*`, `eval400pred_*` and `hotline_dev` diagnostics use
unrounded scores. Do not substitute them for the matched evaluation.
The separate source parser (MA) uses a strict unrounded zero cutoff.

Calibration/evaluation files are arrays of
`{"key":"example-key","gold":[["road",0,3]]}`. Use disjoint calibration and
evaluation keys. The groups are POI, road, community/road number, and all other
types. A group absent from calibration produces no calibrated predictions.
The calibration loop keeps full precision for up to ten steps, then rounds
the final threshold to four decimals for decoding. A probability must
strictly exceed this threshold. For each run,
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
python "$SW/code/audit_pointer_label_offbyone.py" --data-root resources/GTBERT-Pointer-main/datasets_prepared_text_admin5 --tokenizer resources/bert-base-chinese --upstream resources/GTBERT-Pointer-main --output local_audit
```

`--help` works without loading model libraries or data. Use the same preparation,
tokenizer settings and maximum length when comparing encoding percentages.
The historical audit preserves case by default. Use `--do-lower-case` for a
separate check with the model tokenizer's lowercasing setting.
