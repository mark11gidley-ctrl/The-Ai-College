# Train a specialist on your own data

This is Phase 1 of the roadmap: one real task, a few hundred examples you labelled yourself, and an
honest answer to "is the model actually better than a simple baseline?".

Everything below runs on a normal laptop with no graphics card.

## 1. Pick one task

Choose a small, repetitive sorting job you already do by hand. Good first tasks:

- Sort your email into 3 to 6 folders (for example `bills`, `work`, `personal`, `newsletters`).
- Tag support messages by topic.
- Label notes or journal entries by subject.

Keep it to one label per example and 3 to 6 labels. You can add a label later.

## 2. Start a project

```
python3 -m aistudio project init my-mail --labels bills,work,personal,newsletters --task "sort my inbox"
```

This makes a folder `my-mail/` that holds everything: the examples, your labels, the locked test set
and every experiment. The goal defaults to 300 labelled examples (`--goal` changes it).

## 3. Bring in examples

```
python3 -m aistudio project import my-mail ~/Downloads/inbox.mbox     # Gmail/Thunderbird export
python3 -m aistudio project import my-mail ~/notes/                    # a folder of .txt/.md files
python3 -m aistudio project import my-mail messages.csv --text-col body --label-col topic
```

- An `.mbox` file is the export format from Google Takeout and Thunderbird. Quoted replies are removed.
- A folder whose subfolders are named after labels (`bills/`, `work/` …) is imported already labelled.
- A CSV or TSV can carry labels in a column.
- Email addresses, phone numbers and similar details are replaced with placeholders by default.
  `--keep-pii` turns that off.
- The same text imported twice is kept once.

## 4. Label

```
python3 -m aistudio project label my-mail --limit 50
```

Each example is shown with the label list. Type the number or the name, `s` to skip, `q` to stop.
Your labels are saved as you go, and a later answer for the same example replaces an earlier one.

Once you have trained once, label the examples the model is least sure about first:

```
python3 -m aistudio project label my-mail --run my-mail/experiments/<stamp>/best_run
```

Check progress at any time:

```
python3 -m aistudio project status my-mail
```

It shows how many examples each label has, progress toward the goal, and warnings such as a label
with too few examples.

## 5. Run the experiment

```
python3 -m aistudio project experiment my-mail
```

What happens:

1. One fifth of the examples (chosen by a stable hash, so it never shifts as you add more) is locked
   away as the test set the first time you run this. It is never used for training or choosing.
2. Three profiles are trained on the rest, each with three seeds. The best profile is chosen by its
   average score on a validation slice, never by the test set.
3. The chosen model, a naive Bayes baseline and a "always guess the most common label" baseline are
   each scored once on the test set.
4. A paired bootstrap says whether the gain over naive Bayes is real or could be luck.

The result is written to `my-mail/experiments/<stamp>/report.md`, with a line such as
"the model beats both baselines (the gain over naive Bayes is significant)". If the model does not beat
the baselines, the report says that too. That is a useful answer: label more examples or pick a
clearer task.

The experiment refuses to run if any label has fewer than 5 examples, or if the same text carries two
different labels.

## 6. Use the result

The best run is in `experiments/<stamp>/best_run`. Every existing command works on it, for example:

```
python3 -m aistudio predict text --run my-mail/experiments/<stamp>/best_run --text "Your invoice for December"
```

`project export my-mail -o labelled.jsonl` writes your labelled examples for the other data commands.
