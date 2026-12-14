# How to build a good specialist

This guide takes one specialist classifier from idea to a model you can serve. The example is a
**return-reason classifier** for an online shop. It reads the customer's message and sorts it into one of
four labels. Your own project will differ in its labels and data, but the steps are the same.

The commands below were all run in this repository. The numbers you get depend on your data. The
benchmark results in `docs/STATUS.md` come from one synthetic dataset and do not predict your accuracy.

## 1. Write down the labels before you collect anything

A label set is the most important decision. Write one sentence for each label, and one example that
belongs and one that does not. If two labels overlap, merge them or add a rule for the overlap.

    refund_request   the customer wants money back, not a replacement
    wrong_item       the item received is not the one ordered
    damaged          the item arrived broken or leaking
    other            anything else, including questions about delivery times

Rule: `other` is a real label. Do not use it as a dump for hard examples, or the model learns to
guess it.

## 2. Collect real examples

Each record is one JSON object per line with an `id`, the `text`, and a `label`:

    {"id": "ret-0001", "text": "I want my money back, the jacket never arrived", "label": "refund_request"}
    {"id": "ret-0002", "text": "you sent me a medium but I ordered a large", "label": "wrong_item"}

Practical rules:
- Use real messages, anonymised by you before they go in. The file is plain text on your disk.
- Take examples from the people who will use the model, not from what you imagine they write.
- Aim for per-label counts that are not tiny. `data stats` prints them, along with a class-balance
  figure. This project has no measured minimum, so judge the result by the slice and validation
  results in step 6, not by a rule of thumb.

## 3. Check for personal data and for bad rows

    python3 -m aistudio data scan-pii ./returns/data.jsonl
    python3 -m aistudio data validate ./returns/data.jsonl
    python3 -m aistudio data stats ./returns/data.jsonl

`scan-pii` reports counts and record ids only, never the text. Review the flagged records before you
train. `validate` names the file, line and field of each error.

## 4. Find likely label mistakes

    python3 -m aistudio quality --out ./returns/quality.csv ./returns/data.jsonl
    python3 -m aistudio noise-review --out ./returns/suspects.csv ./returns/data.jsonl

`quality` writes per-example flags to a new file. `noise-review` uses out-of-fold predictions to list
rows whose label the model disagrees with. Both write new files and change nothing. A person reads
`suspects.csv`, decides each row, and you write the corrected rows to a new file. The tools never edit
labels for you.

## 5. Lock a test set before you tune anything

    python3 -m aistudio holdout-lock --lock ./returns/holdout.lock ./returns/data.jsonl
    python3 -m aistudio holdout-verify --lock ./returns/holdout.lock ./returns/data.jsonl

`holdout-lock` splits off a test set and records its digest. It refuses to change an existing lock.
Run `holdout-verify` before each training session to confirm the split has not moved. Do not look at
the test set while you tune. This release has no command that scores only the locked split, so the
test number comes from `bench --report-test`, which uses the split for each seed. Use that flag once,
at the end, and say which seed you used.

## 6. Train and check that it is not overfitting

    python3 -m aistudio create --profile balanced --data ./returns/data.jsonl --run-dir ./returns/run --dry-run
    python3 -m aistudio create --profile balanced --data ./returns/data.jsonl --run-dir ./returns/run
    python3 -m aistudio curves ./returns/run
    python3 -m aistudio slices ./returns/run ./returns/data.jsonl

`--dry-run` checks the data and prints the plan. The real run then trains and stops before any promotion.
`curves` shows the best validation epoch and whether early stopping fired. If the best epoch is much
earlier than the last one, the model is overfitting, and `restore_best` (in `balanced-v2`) keeps the
best weights. `slices` splits accuracy by message length, so a model that only works on long messages
shows up.

Compare profiles and settings over at least three seeds, because one seed can mislead:

    python3 -m aistudio bench --profile balanced --data ./returns/data.jsonl --seeds 0 1 2
    python3 -m aistudio bench --profile balanced-v2 --data ./returns/data.jsonl --seeds 0 1 2

`bench` refuses fewer than three seeds. Use validation accuracy to choose. Do not report a test number
from a bench run unless you have decided to stop tuning.

## 7. Compare two candidates on the same examples

    python3 -m aistudio compare-stats ./returns/run_a ./returns/run_b ./returns/data.jsonl
    python3 -m aistudio model report ./returns/run_a ./returns/data.jsonl --out ./returns/report.md --format markdown

`compare-stats` gives the accuracy difference with a 95% interval from a paired bootstrap, computed on the
same examples. If the interval includes zero, the two runs are not clearly different. The report puts the
numbers, the calibration and the slices into one file for a reviewer.

Only when you have decided that a model is final, run `bench --report-test` once as described in step 6,
and record that number with its seed and the date.

## 8. Export, verify, register and serve

    python3 -m aistudio export --out ./returns/return-reason.aisb ./returns/run
    python3 -m aistudio verify-bundle ./returns/return-reason.aisb
    python3 -m aistudio registry register return-reason ./returns/run --license MIT --author "Your Name"
    python3 -m aistudio registry promote --help
    python3 -m aistudio keys issue returns-app --scope classify --days 30
    python3 -m aistudio serve return-reason --api-keys .aistudio/api_keys.json

`verify-bundle` checks every checksum without importing. `registry register` needs a license and an author.
Check `registry promote --help` for its arguments before you promote the version that `serve` will load.
The key is printed once. Give it to the app that calls the model, and rotate it with `keys revoke` if it
leaks. `serve` binds to loopback by default. If your app runs on another machine on the same network,
start `serve` with `--host`, `--tls-cert` and `--tls-key` (see `docs/serving.md`).

Promotion and rollback need the `promote` permission (admin by default). See `docs/limitations.md` for
the access-control limits.

## Checklist before you rely on a model

- [ ] Labels have one written definition each, and `other` is a real label.
- [ ] The data is real, anonymised, and passed `scan-pii` and `validate`.
- [ ] A person reviewed the `noise-review` suspects, and corrections went to a new file.
- [ ] The holdout is locked and `holdout-verify` passes.
- [ ] Choices were made on validation accuracy, over at least three seeds.
- [ ] `curves` shows no strong overfitting, and `slices` shows no weak group you care about.
- [ ] The model's test result was measured once, and recorded with its date.
- [ ] The bundle verifies, the keys are issued for one app each, and serving is on loopback or behind TLS.
