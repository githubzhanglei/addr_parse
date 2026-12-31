# English guide to the original evaluation plan

The original Chinese document in this directory records the plan before the
first evaluation on the consensus set. This guide explains its terminology.
The original file is unchanged. Its hash identifies the content. The author
retains the dated local records. The plan was recorded locally.

## Planned evaluation

Two annotators had to agree on all spans and types (or the absence of any
address), with neither marking uncertainty. This left 1,958 texts from two
batches. The original 14 annotation categories were mapped to 11 for scoring.
The plan called for reporting group retention and both the 300-text development
set (one annotator working without predictions) and the consensus set. It ruled
out tuning on the consensus set.

B0 means the source parser. B1 adds local road matches to B0. S0 applies the
same rule to the public starting model. The planned student used hard labels
and seeds 1234, 2025 and 42. The primary decoder used groupwise calibration on
100 earlier texts. The plan also called for the default decoder and allowed
a soft-label variant if computing time permitted.

The principal metric pools four types. The plan also covers all eleven types
and results by text group. It specifies student minus B1 with 2,000 paired
text resamples per seed, using random seeds 20261020 plus the seed index.
The original file gives the checks against earlier development results, the
expected handling of discrepancies, the overlap checks and the data restrictions.

## Handling the evaluation inputs

For the consensus evaluation, workers read queries into memory from a
controlled source. Scoring used keyed labels, offsets and predictions.
The file-based interfaces in this release describe portable examples for
authorized environments. They do not require exporting the original work
orders. Check storage permissions before using any text-bearing input.

## Subsequent analyses

The original protocol specifies the student trained on directory-completed
labels. The agreement student, direct agreement at inference, random and
high-score controls, disagreement mask and overlap sensitivity checks are subsequent
analyses of the same evaluation sets. Use the paired analysis described in
Analysis.md for these comparisons. Keep the original per-seed comparisons
separate. The historical protocol is preserved unchanged.
