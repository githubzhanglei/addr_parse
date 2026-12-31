# Recomputing the paired comparisons

Run the three examples below from the extracted archive with Python 3.11
and the packages in requirements.txt. The study texts, annotations and
predictions are restricted. The examples use fictional records.

## Try the calculation

```sh
python tests/test_paired.py
python code/paired_sensitivity.py examples/paired_counts.csv
python code/unlisted_recall.py examples/sample_recall.csv
```

The first command constructs four fictional records, checks span conversion,
and compares the outputs with `examples/paired_expected.json`. In this example
there are six gold spans across the four scored types. D finds 6, 6 and 5
with no false positives. C finds 4, 4 and 5. The difference between the
mean F1 scores is 13.3333 points. This illustrates why the program pools
counts over texts before scoring each seed.

Every system identifies the one point of interest (POI) in the example.
The POI difference and both interval endpoints are zero. The test also
checks a variant where C misses this POI on one seed and D adds false
positives on a near duplicate. D scores 61.1111 and C scores 66.6667.
The paired difference is −5.5556 points, with a stratified 95% interval
of [−22.2222, 33.3333]. Removing the near duplicate raises the difference
to 33.3333 points.

## Prepare local predictions

Switch to the protected work folder and set `SW` and `ADDR_RESOURCES` as
shown in [README.md](README.md). Keep a row for each evaluation key,
including empty predictions. The matched analyses for M0 and the students keep scores strictly
above zero after rounding to four decimal places. A positive raw score
that rounds to zero is excluded. The training diagnostics listed in
[README.md](README.md#calibration-and-evaluation-schema) use raw scores.
The source parser MA also uses raw scores. Choose one of the following
routes for M0 and the students.

**Queries included during training.** If `local_payload.json` contained
the evaluation set in `eval400`, decode the stored scores. The example
uses the source-only student C and the all-list student D. Apply lookup
only to C. Skip these commands if you already ran them in README.md.

```sh
python "$SW/code/decode_archive.py" local_runs/C1234/eval400scores_c2.json C1234.json
python "$SW/code/decode_archive.py" local_runs/D1234/eval400scores_c2.json D1234.json
python "$SW/code/matched_lookup.py" lookup --payload local_payload.json --roads local_roads.json --predictions C1234.json --out C_lookup1234
```

**Queries supplied later.** Put the evaluation texts in `queries.json` as
`{"eval400":[{"key":"x","text":"ABC12"}]}`. Use the same file for inference
and lookup. This route needs the model resources and saved weights.

```sh
python "$SW/code/stepC_train.py" --arm c2 --infer --export-scores --init local_runs/C1234/model_c2.pth --payload queries.json --out C_scored1234
python "$SW/code/matched_lookup.py" lookup --payload queries.json --roads local_roads.json --predictions C_scored1234/predictions.json --out C_lookup1234
```

Use `C_scored1234/predictions.json` wherever the guide uses `C1234.json`.
It already uses the stored precision. Check `windows_skipped` and keep
`C_scored1234/scores.json` for score-based analyses. Run the inference
command with each other checkpoint and a new output directory.

Repeat for the remaining seeds. Include the agreement student and each
control in the same count table. For a fixed predictor such as direct
agreement, pass identical predictions under each training seed. Use
`--target agreement` when the corresponding prediction system is named
`agreement`. The reported difference is the target minus the comparator.

## Prepare local counts

These file-based examples assume permission to store the inputs. See the
[storage notes](README.md#where-to-run-the-remaining-commands). For retention
alone, omit the text and use the subset calculation below.

Create `annotated.json`, a JSON array with one row per evaluation text.
Map the annotations to the eleven types in `annot_common.py`. Merge adjacent
`poi` spans into one POI and adjacent `room` spans into one room. Keep
different types separate. Scoring expects this mapping and merging to be
complete. Use `[]` for an empty gold set.
The following string and spans are fictional.

```json
[{"item":"x","stratum":"brief","text":"ABC12","gold":[["road",0,3],["roadno",3,5]]}]
```

All offsets use zero-based character positions and exclude the end. The
principal score pools roads (`road`), points of interest (`poi`), communities
or villages (`community`) and house numbers on a road (`roadno`). The separate
building (`houseno`), room (`room`) and reference (`ref`) labels contribute
only to the eleven-type score.

```sh
python "$SW/code/local_groups.py" local_payload.json annotated.json grouped.json --include-fold
python "$SW/code/span_counts.py" grouped.json counts.csv --pred D 1234 D1234.json --pred C 1234 C1234.json --pred C_lookup 1234 C_lookup1234/lookup.json
```

The second command shows one seed for brevity. On the same command line,
append one `--pred SYSTEM SEED FILE` argument per additional system and
seed. Supply all systems for each of 1234, 2025 and 42 to obtain the
three-seed comparison. Each prediction file has the form
`{"pred":{"x":[["road",0,3]]}}`. Use each typed span at most once per
record. The converter emits a CSV row for every item, system, seed and
scored type, including zeros. The last three columns count
exact typed matches, all predictions and all gold spans, respectively.

For each text, `local_groups.py` marks a near duplicate if any local training
text reaches 0.8 Jaccard similarity between sets of character trigrams.
Runs of at least two whitespace characters become one space. An empty union
scores zero. With `--include-fold`, a second test also flags exact matches after
Unicode NFKC normalization, case folding and removal of whitespace. For the
stricter sensitivity analysis, add `--exclude` when making a separate grouped
file. This removes flagged rows and rebuilds the components. Pass `--subset`
to span_counts with this reduced file. Use the resulting all and cluster
intervals. In the study the combined filter removed 73 consensus texts and
8 development texts. For clusters, link texts sharing the exact surface string of
an annotated road, POI or community, including matches across these types.
Take connected components, assigning isolated texts to singleton groups.

## Recompute the main and sensitivity intervals

```sh
python "$SW/code/paired_sensitivity.py" counts.csv --target D --seed 20261123 --draws 2000
```

Use 20261123 for the consensus set and 20261124 for development. For exact
replication the row ordering matters. The program sorts item keys as strings.
In each study set the keys have a common prefix followed by the first ten
hex digits of SHA-1 of the UTF-8 local ID. The stratum strings sort in this
order: brief fields, fields with reference expressions, regular fields,
work-order descriptions. Cluster keys sort by the smallest item in each group.

Each analysis resets the random generator. Each draw supplies the same
multiplicities to every system and seed. Score each seed using
`200 * sum(tp) / (sum(pred) + sum(gold))` (zero for an empty denominator).
Average those scores over seeds, subtract the comparator, then take the
2.5th and 97.5th percentiles of the paired differences. Report differences
before rounding either mean. The intervals condition on the fitted models.

- `all` resamples texts within each stratum, preserving its size.
- `omit_near` first removes near duplicates and repeats stratified sampling.
- `cluster` resamples whole connected components from the full set, with
  replacement across all components. Group sizes can differ, and the number
  of sampled texts can vary. Its original point estimates match `all`.

Each analysis reports F1 for the four types combined (`four_type`), roads
alone (`road`) and points of interest alone (`poi`). All three use the same
draws. Keep every text in the count table, including texts without a gold
POI, so that false positives on those texts contribute to POI F1.
Each comparator has `target_f1`, `baseline_f1`, `difference` and `ci95`.
The intervals are pointwise. The historical per-seed comparisons have
separate settings in the protocol.

## Road recall by directory membership

Table S5a groups annotated road mentions by exact name membership in the
municipal list. For the agreement and High score rows, use all three seeds
on the same consensus texts. Specify `--target agreement` because the
default target `D` denotes the student trained on all list matches.

```sh
python "$SW/code/road_counts.py" annotated.json local_roads.json recall --pred agreement 1234 agreement1234.json --pred high 1234 high1234.json --pred agreement 2025 agreement2025.json --pred high 2025 high2025.json --pred agreement 42 agreement42.json --pred high 42 high42.json
python "$SW/code/unlisted_recall.py" recall/listed.csv --target agreement
python "$SW/code/unlisted_recall.py" recall/unlisted.csv --target agreement
```

Read `recall_percent` for each row. The agreement minus High score difference
in percentage points is `differences_pp.high.difference` and the paired interval
is `differences_pp.high.ci95`. Add three `--pred` entries per
additional model, repeating the same file for a fixed predictor such as M0.
The program writes a CSV only for a nonempty subset.

Each CSV gives the exact road hits and total gold mentions for every name,
system and seed. Names are represented by zero-padded ranks in Unicode sort
order within each subset. The calculation resamples whole road names with
replacement 2,000 times using seed 20261125. Recall weights mentions equally.
These subsets measure directory coverage. A missing name may still occur in
training texts. The inputs do not identify pronunciation or transcription
errors. Keep the derived count files within the authorized environment.

## Retention, candidate errors and double annotation

For retention alone, supply one reference subset at a time. The reference is
a JSON array such as `[{"item":"x","gold":[["road",0,3]]}]`. The prediction
maps may cover additional items. For each requested item include all runs,
using an empty array if no spans were found. Use the same M0 predictions
for every student and both references.

```sh
python "$SW/code/road_retention.py" subset.json --original base_answers/predictions.json --pred 1234 A1234.json --pred 2025 A2025.json --pred 42 A42.json
```

Repeat for each student on the consensus subset, then for each available
student on the remaining subset and the full set under each reference.
A road must match the item, type and both endpoints. For each run divide
the number still correct by the number M0 got right. Report the mean of
these percentages, rounding only at the end. For the full set, pool counts
before dividing. An empty denominator is undefined. The command reports
aggregate counts and rates only. Run `python tests/test_retention.py` from
the software root for a fictional example.

To compare candidate errors you also need the text and the road list.

Use the same evaluation keys throughout. The following command counts
correct roads retained from M0, correct roads lost or gained, and agreement
or disagreement spans repeated by one student. Repeat per seed and average
the counts. A repeated prediction must match the road boundaries exactly.

```sh
python "$SW/code/diagnose_agreement.py" --annotated annotated.json --source source_eval.jsonl --model base_answers/predictions.json --student answers/predictions.json --roads local_roads.json
```

For the two-reference check, order the two annotations within each text
by annotator identifier. Create one reference file from each position.
The first position need not denote the same individual across texts.
Score the remaining 1,042 texts separately against each reference.
For all 3,000, combine counts over the full collection before computing
each seed's four-type micro-F1, then average over training seeds. For
each reference use paired_sensitivity with 2,000 draws and seed 20261207.
Read the within-stratum text intervals under `analyses.all`. Intervals are pointwise.

## Comparing agreement with High score

Use the same annotation file and order for both students. Decode their
predictions as above. Include both in counts.csv under the system names
agreement and high. Repeat for each seed. The following examples use the
consensus set.

```sh
python "$SW/code/paired_sensitivity.py" counts.csv --target agreement --seed 20261123 --draws 2000
python "$SW/code/group_influence.py" counts.csv agreement high
python "$SW/code/road_errors.py" annotated.json high1234.json high2025.json high42.json
python "$SW/code/road_errors.py" annotated.json agreement1234.json agreement2025.json agreement42.json
```

In the first command's JSON output, `analyses.all.poi.high` gives the
agreement student's POI F1 minus High score's POI F1 and its 95% interval.
Read `analyses.cluster.poi.high` for the shared-name interval and
`analyses.omit_near.poi.high` for the analysis excluding flagged texts.

To compare agreement with the student trained on source labels alone
(Section 3.1), include that student's predictions for all three seeds
in the same count table under the name `source_only`. Keep the target
`agreement` and use the first command above. Read `analyses.all.poi.source_only`
for the change in POI F1 and its interval. This contrast requires predictions
from the source-only student, not the source parser. The public example uses
synthetic counts and cannot reproduce the hotline scores.

The second command removes each shared-name group in turn and returns the
range of paired differences and the result without the largest group.
The last two commands count four-type and road hits, false positives and
misses for each seed and average the counts. A false road prediction is
assigned once, using the first applicable category below. Use all mapped
reference types, even when reporting the four-type score.

1. Exact endpoints of a reference span of another type.
2. Overlap with a reference road at different endpoints (road boundary error).
3. Overlap with a reference point of interest.
4. Other overlap.
5. No overlap.

## Checking additions before student training

For a separate diagnostic, apply each rule to annotated evaluation texts.
Generate source_eval.jsonl as in Agreement.md. Supply one set of mapped
references at a time. Use a fresh inference output directory for the
optional local score export.

```sh
python "$SW/code/stepC_train.py" --arm c2 --infer --export-scores --init local_runs/base/model_base.pth --payload queries.json --out base_scored
python "$SW/code/check_additions.py" --annotated annotated.json --source source_eval.jsonl --scores base_scored/scores.json --roads local_roads.json --cutoff 2.5242
```

Check windows_skipped in predictions.json. The diagnostic compares added
roads before fitting a student. The matched analysis takes as many roads
as the agreement rule selected on that evaluation set. The fixed analysis
uses the last score selected in the training pool and may retain a different
number. Substitute your training cutoff when working with another pool.
References enter only the accuracy and error counts. Neither comparison
measures the unknown correctness of the actual training additions.

## Directory membership and paired road counts

Run these summaries on authorized local files. They write aggregate counts
to standard output. The training command reads the completed label files
from Agreement.md. It does not use any human labels.

```sh
python "$SW/code/selection_audit.py" train local_payload.json local_labels/P.json joint/model.json local_roads.json joint/high_score.json
python "$SW/code/selection_audit.py" eval annotated.json source_eval.jsonl base_answers/predictions.json local_roads.json
```

The three columns count eligible M0 additions, those whose exact substring
occurs in the directory, and those retained after the directory resolves
competing matches. A longer match can displace a listed substring. Each
occurrence counts once. Training gives 3,426, 2,703 and 2,691. Of 258
additions unique to High score relative to agreement, four are listed.

The training output also gives four counts under `surface_stats`.
`agreement_distinct` and `high_distinct` count distinct road names added
by each rule across texts. A shared mention requires the same record,
start and end. Collect the exact substrings of those shared mentions.
`agreement_only_in_shared` and `high_only_in_shared` count occurrences
selected by just one rule whose name is in that collection. Repeated
occurrences count separately. The report contains no names, texts or IDs.

The evaluation command also counts exact reference hits. Use separate
inputs for development (53, 32, 32 candidates) and the agreement subset
of the double annotations (335, 276, 275). These counts describe candidate
selection before student training. No student was trained on the intermediate
membership subset for this comparison.

For the trained students, provide one pair of decoded prediction files per
seed, agreement first. Keep the item keys identical across systems. Repeat
with one reference file at a time for each evaluation set and annotator.
For combined sets preserve the original item prefixes when sorting.

```sh
python "$SW/code/selection_audit.py" counts annotated.json --pair agreement1234.json high1234.json --pair agreement2025.json high2025.json --pair agreement42.json high42.json
```

The columns give boundary false positives, all false positives, false
negatives and true positives for roads. Boundary errors follow the priority
in road_errors.py. A prediction with the exact extent of another reference
type counts as a type error. Each prediction contributes at most once.
The output gives mean totals across fitted seeds and paired differences
(agreement minus High score). Negative differences in false positives
mean fewer errors under agreement. For count differences only, reset the
NumPy generator to 20261207 for each set. Sort keys and strata as above.
Draw 2,000 stratified samples of texts with replacement, keeping both systems
and every seed together. The two rows of paired95 give the pointwise 2.5th
and 97.5th percentiles. The F1 procedures above use their own seeds.

## Guide to the study tables

| Table | Inputs and calculation |
| --- | --- |
| S1 | Sampling, annotation and separation checks used private records. The release provides the formats and synthetic checks. |
| S2 | Run the label commands in [Agreement.md](Agreement.md) with `--payload`. See `joint/counts.json`, the output of `high_score.py` and `selection_audit.py train`. |
| S3 | Use `score_runs.py` for four- and eleven-type micro-F1. Count exact road and four-type predictions with `road_errors.py`. |
| S4 | Use `local_groups.py`, `span_counts.py` and `paired_sensitivity.py`. Set the target to `agreement` for the joint student. |
| S5 | Use `road_counts.py`, `unlisted_recall.py`, `check_additions.py` and `road_errors.py`. Keep candidate errors separate from student errors. |
| S6 | Repeat scoring and paired counts for each reference separately, retaining the same predictions. See `selection_audit.py counts` for road error differences. |
| S7 | Use the original [protocol](protocol/English_guide.md) for calibration and per-seed teacher comparisons. The supervised controls are described below. |

### Systems and direction

`P` contains source labels. `PK` adds list matches. Students trained on
them are `C` (source) and `D` (all list matches). `C_lookup` adds the same
list at inference. `model` uses M0 additions. `agreement` requires matching
boundaries. `high` ranks the same number by M0 score. File names in the
guides are local examples. In the synthetic count example and the all-list
comparison the target is D. The main comparison uses agreement minus high.
The paired analysis subtracts each comparator from the target and averages
the per-seed differences in each resample.

### Per-model scores and the original comparison

Use one reference set in its original order per call. Each row of `annotated.json`
has `item` and `gold`. Extra prediction keys are ignored so a subset can be
scored, but every reference item must have a prediction, including empty lists.
Pool exact typed counts before computing each model's micro-F1. Average the
three F1 values without rounding. Run once per system and reference set.

```sh
python "$SW/code/score_runs.py" annotated.json --pred 1234 agreement1234.json --pred 2025 agreement2025.json --pred 42 agreement42.json
```

For S7, put the 100 calibration texts and a disjoint evaluation set in the
`eval400` array of `combined.json`. In `calibration.json` and
`evaluation.json`, use the `key` and `gold` fields described in README.md.
Each evaluation `key` corresponds to an `item` in `annotated.json`. Repeat
the first two commands for seeds 2025 and 42 with their own all-list
checkpoints and new outputs. Keep weights fixed during calibration.
For S7, use the stored four-decimal scores. The loop tests convergence before
updating the threshold and keeps full precision between steps. It returns
the final threshold rounded to four decimals for consensus decoding.
Use only evaluation texts for `queries.jsonl` (one `id` and `text` per line).
The fixed teacher here uses the source parser **with** the municipal list.
The empty-list predictions in `source_eval.jsonl` serve a different comparison.

```sh
python "$SW/code/stepC_train.py" --arm c2 --infer --export-scores --init local_runs/D1234/model_c2.pth --payload combined.json --out D_combined1234
python "$SW/code/e_calibrated.py" --scores D_combined1234/scores.json --calibration calibration.json --evaluate evaluation.json --output calibrated1234.json
python "$SW/code/parse_hotline_spans.py" --input queries.jsonl --roads local_roads.json --output s7_teacher.jsonl --device cpu
python "$SW/code/score_runs.py" annotated.json --pred 1234 calibrated1234.json --pred 2025 calibrated2025.json --pred 42 calibrated42.json --teacher s7_teacher.jsonl --draws 2000
```

The scorer reads the teacher's `.jsonl` output directly, mapping each
unique `id` to its `spans`. It also accepts JSON with a single prediction
map named `pred` or `predictions`. All files must cover every evaluation ID.

The four-type paired difference is student minus teacher, with text resampling
seeds 20261020, 20261021 and 20261022 for training seeds 1234, 2025 and 42,
respectively. Item order affects the sampled intervals. The lower-level
`evaluate.py --input metrics.json --seed 20261020 --draws 2000` computes B
minus A for the supplied types. Filter to four types for the S7 comparison.
S4 and S6 instead use paired draws across models and seeds.

### Supervised controls in S7 only

Prepare `aux.json` with the 100 auxiliary texts in `train`, a matching
`aux_pool.json` and `aux_labels.json` with manually supplied spans keyed as
in P. Keep evaluation items out of the training pool. Use the same public
data and the final epoch. These two commands start training.

```sh
python "$SW/code/stepC_train.py" --arm c2 --seed 1234 --min_steps 910 --epochs 2 --lr 1e-5 --payload aux.json --pool aux_pool.json --labels aux_labels.json --init local_runs/base/model_base.pth --save_model --out local_runs/aux_base1234
python "$SW/code/stepC_train.py" --arm c2 --seed 1234 --min_steps 910 --epochs 2 --lr 1e-5 --payload aux.json --pool aux_pool.json --labels aux_labels.json --init local_runs/D1234/model_c2.pth --save_model --out local_runs/aux_list1234
```

Repeat for 2025 and 42 using the fixed M0 checkpoint and the matching D
checkpoint. The shorter M0 schedule uses `--min_steps 91` and a separate
output directory. Use the saved `model_c2.pth` files with the separate
inference route above and decode at the default threshold.
