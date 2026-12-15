# The scorecard

A scorecard answers one question: did the small setup match the big one? It scores small specialists, the
router's team and a big model side by side on the same locked test set, and ends with a plain verdict.

It is the results sheet for the experiment in "Making small AIs match big ones": each step of the
experiment adds a contestant, and the report fills in the sheet.

## Start one and lock the test set

    python3 -m aistudio scorecard new banking77 banking77-test.jsonl --note "Banking77, 77 kinds of question"

The test set is JSONL with `text` and `label`. From now on every contestant is scored on exactly these
questions; a changed or different file is refused. Keep this file away from every training step.

The scorecard is kept in `.aistudio/scorecards/banking77.json`. It holds the test set's fingerprint and its
labels, never the questions, so a test set of your own mail stays in its own file.

- `--margin` is how far behind the big model still counts as matching, in macro-F1 points (default 1).
- `--speed-goal` is how many times faster the small model should be (default 10).

## Add contestants

A small specialist, or a baseline such as naive Bayes (a trained run in this project):

    python3 -m aistudio scorecard add banking77 banking77-test.jsonl --as "Naive Bayes" --run runs/nb --step 2
    python3 -m aistudio scorecard add banking77 banking77-test.jsonl --as "Small transformer, teacher labels" \
        --run runs/tiny-teacher --step 4 --train teacher-labels.jsonl

The big model, from the Ollama app on this computer:

    python3 -m aistudio scorecard add banking77 banking77-test.jsonl --as "Big model, prompted" \
        --ollama qwen2.5:32b --examples banking77-train.jsonl --step 3 --reference

- The big model sorts each question into the test set's labels, with the same prompt as `distill label`.
- `--examples` gives it a fair prompt: two example questions of each label from the training file
  (`--per-label` changes how many). Examples from the test set are refused.
- `--reference` makes it the model the others must match. You can change that later with
  `scorecard reference banking77 "Big model, prompted"`. With only one big model, it is picked by itself.
- A big model can take hours over thousands of questions. Answers are saved every 20 questions; if it stops,
  run the same command with `--resume`. `--limit 500` scores 500 more questions now and leaves the rest.

The router's team (set it up first, see `docs/router.md`):

    python3 -m aistudio scorecard add banking77 banking77-test.jsonl --as "Small model with big-model backup" \
        --router --step 7

When the router has a fallback, the big model is asked about every question once, as `router eval --sweep`
does, and two more contestants are added for free: "big model alone" and "specialists alone". Their speeds
and the team's are then estimates from per-question times. `--no-parts` asks the big model only when the
team needs it, so the team's speed is exact, without the two extra contestants.

`--train FILE` on any contestant checks its training file against the test set and warns if they share
questions. `--replace` scores a contestant again from the start; `scorecard remove NAME LABEL` takes one off.

## Read the report

    python3 -m aistudio scorecard show banking77
    python3 -m aistudio scorecard show banking77 --format html -o reports/banking77.html
    python3 -m aistudio scorecard show banking77 --format json -o reports/banking77.json

The Studio's **Scorecard** page shows the same report.

The report has:

- **The verdict.** "Yes" when a small model matched or beat the big model; "Yes, as a team" when only the
  router's team did, with the share of questions it sent to the big model; "Not proven" when the score is
  within the margin but the range says it could be further behind; "No" otherwise. It says whether the
  speed goal was met.
- **Side by side**, in step order: macro-F1 with its 95% range, accuracy, the difference from the big model
  with its own 95% range, how many times as fast, size on disk and number of weights, memory in use, and
  for the team the share sent to the big model.
- **The labels where the best small setup trails the big model most.**
- **Each label's F1** for every contestant.
- **Worth knowing:** test questions found in a training file, labels a model doesn't know, questions with no
  clear answer (they count as wrong), and a small test set.
- **Not finished:** contestants stopped part way, with how far they got.

## How "matched" is decided

Macro-F1 counts every label equally, so a model can't score well by getting only the common questions
right. It is the same definition `router eval` uses.

The test set is resampled 1,000 times, and every contestant is scored on the same resamples. That gives a
95% range for each score and for each difference from the big model. A small model **matched** when even the
low end of the range for the difference is no more than the margin (1 point) behind; it **beat** the big
model when the whole range is above zero. So a lucky split of the test set can't fake a win.

## Sizes, speed and memory

- Questions per second are measured while scoring, on this computer.
- Size is the model's weights on disk. For a run the number of weights is counted too.
- Memory: a small run takes about the size of its weights. For an Ollama model it is what Ollama reports
  while the model is loaded, when it says.

## Roles

Every scorecard command needs the eval role. Starting a scorecard, adding, removing and changing the
reference are written to the audit log.
