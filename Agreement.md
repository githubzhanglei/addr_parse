# Agreement on road name boundaries

From the extracted archive, run `python code/demo_agreement.py` to inspect
individual decisions or `python code/demo_pipeline.py` to follow seven
fictional reports through label selection and scoring. Both use fixed
inputs and require no training. The remaining commands use the **external work folder**
and `SW` and `ADDR_RESOURCES` from [README.md](README.md).

Use the resource and public training steps in README.md through the creation
of P.json and PK.json. P holds the source predictions and PK adds eligible
directory matches. The base training command uses `--predict_pool` to export
M0 scores on the same training pool. Supply the training texts in `train`.
Neither `dev` nor `eval400` is needed for student training. Keep evaluation
annotations separate. Use a new output directory for each run. The commands
with `--epochs 2` below train students. To score an existing checkpoint,
go straight to [prediction](#predict-without-the-directory). A zero-epoch
run also needs an existing checkpoint supplied with `--init`.

## Build labels and train one student

```sh
python "$SW/code/joint_labels.py" --source local_labels/P.json --directory local_labels/PK.json --pool-scores local_runs/base/poolscores_base.json --payload local_payload.json --out joint
python "$SW/code/stepC_train.py" --arm c2 --payload local_payload.json --pool weak_pool.json --labels joint/agreement.json --init local_runs/base/model_base.pth --epochs 2 --lr 1e-5 --seed 1234 --save_model --out local_runs/agreement1234
```

Read `joint/counts.json` for Table S2. For each rule, including `directory`
(all list matches), `added` counts proposed additions and `texts` counts
their distinct texts before token alignment. With `--payload`, `encoded`
counts spans with at least one valid window, `encoded_texts` counts the
texts retaining such spans and `window_cells` counts all aligned occurrences
including repeats. The score control reports its own counts on stdout.
For another corpus replace 2691 below with the number of agreed additions.
If no spans agree, the program stops. Use the offline demo to test the rule.

Use seeds 1234, 2025 and 42 separately with the same starting weights and
training pool order. The student uses the final epoch. The directory rule
fills gaps longest first, breaking ties by the leftmost start. For the
model rule, decode all M0 types at stored score above zero, resolve overlaps,
retain roads, and fill gaps in the same source output. Agreement requires
equal character boundaries in the same text. Intersect the two completed
sets. The original source labels remain present in all arms.

## Controls

Keep every other argument fixed, changing output paths. For the source-only
and directory-only controls use P.json and PK.json. For the model-only
control use joint/model.json. For the disagreement control use joint/agreement.json
and append `--ignore joint/ignore.json`. This removes only the disputed
road positions from the negative loss. Positive labels remain supervised.
The main agreement student treats unmarked candidates as usual.

The random controls sample additions without replacement to match the
number of agreed additions. For seed 1234 use joint/RD_1234.json for
directory sampling before token alignment, joint/RX_1234.json for directory
sampling after alignment and joint/RM_1234.json for model sampling. Substitute
the matching number for the other seeds. The ordering is the SHA-256 rank
of a serialized tuple containing a fixed tag, source, seed, short item key
and typed span. RX skips unencodable candidates in the same ordering.
If a model sample contains unencodable additions, use
`joint/RM_strict_<seed>.json` for the aligned comparison. The program writes
that file only when the sample changes. In the study it did not. All agreed
additions must be encodable for this exact matching design. Counts include
each occurrence once. Overlapping windows may repeat an occurrence during
training. Inspect joint/counts.json for both counts.

Without `--payload`, label generation runs without the neural dependencies
but omits the aligned controls. The synthetic test uses a simulated tokenizer
boundary failure. Use the real tokenizer for research.

## High score

Use the frozen M0 score archive and the same source labels. The number of
agreed additions sets the budget. The ranking needs no directory entries.
The study used 2,691 additions from 3,426 candidates. For another pool,
replace 2691 with the agreement count in joint/counts.json.

```sh
python "$SW/code/high_score.py" --source local_labels/P.json --scores local_runs/base/poolscores_base.json --count 2691 --payload local_payload.json --output joint/high_score.json
python "$SW/code/stepC_train.py" --arm c2 --payload local_payload.json --pool weak_pool.json --labels joint/high_score.json --init local_runs/base/model_base.pth --epochs 2 --lr 1e-5 --seed 1234 --save_model --out local_runs/high1234
```

Reuse this single label file for seeds 2025 and 42. Rank individual occurrences
across the pool, after decoding all types and excluding roads that overlap
source labels. Each typed interval takes its maximum score over windows,
stored to four decimals. Sort by decreasing raw score, then ascending short
text key, start and exclusive end. These scores are uncalibrated. The last
selected and first excluded study scores were 2.5242 and 2.5237. The optional
payload checks token alignment. In the study every selected span was encodable.
Counting overlapping windows gave 2,702 positive positions for High score
and 2,707 for agreement. Each rule selected 2,691 distinct occurrences,
of which 2,433 coincided. No evaluation annotations enter this selection.

## Predict without the directory

Make queries.json with an `eval400` array of objects containing `key` and
`text`. Use distinct string keys. No training data, municipality directory
or calibration file is required. Keep the public tokenizer, model config,
lexical caches and administrative tables prepared as in README.md.

```sh
python "$SW/code/stepC_train.py" --arm c2 --infer --init local_runs/agreement1234/model_c2.pth --payload queries.json --out answers
```

`answers/predictions.json` contains `pred` and `windows_skipped`. Check the
skip count before scoring. The decoder keeps strictly positive scores after
rounding to four decimals. To retain the candidates as well, add
`--export-scores` to the command above. This writes `answers/scores.json`.
See [Analysis.md](Analysis.md#prepare-local-predictions) for both ways to
obtain scores and apply lookup to a matched comparator.

## Apply the two rules directly at inference

For this comparator, export the same queries as queries.jsonl with each
`key` renamed to `id`. Source inference uses an empty road list. The final
command requires access to the actual local directory.

```sh
python "$SW/code/parse_hotline_spans.py" --input queries.jsonl --roads "$SW/examples/empty_roads.json" --output source_eval.jsonl --device cpu
python "$SW/code/stepC_train.py" --arm c2 --infer --init local_runs/base/model_base.pth --payload queries.json --out base_answers
python "$SW/code/direct_agreement.py" --payload queries.json --source source_eval.jsonl --model base_answers/predictions.json --roads local_roads.json --output direct.json
```

See [Analysis.md](Analysis.md) for scoring and paired uncertainty intervals.
Distribute only code and authorized resources. Local predictions, label files
and short item keys may still identify sensitive information.

