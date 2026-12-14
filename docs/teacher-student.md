# Teacher-student training

A bigger model (the teacher) labels your unlabelled text. The College then trains a small local model
(the student) on those labels, so what you keep runs free, fast and private.

## 1. Check the teacher first

Label 50 or more texts yourself, then:

    python3 -m aistudio distill check-teacher --input my-labelled.jsonl \
        --labels billing,shipping,returns --ollama-model qwen2.5:7b

This reports how often the teacher agrees with you, next to always giving the commonest answer, and the
mix-ups it makes most. If `worth_using` is false, don't train on its labels; try a bigger teacher, add a
guide (below) or label more yourself.

## 2. Label

    python3 -m aistudio distill label --input unlabelled.jsonl --output labelled.jsonl \
        --labels billing,shipping,returns --ollama-model qwen2.5:7b --votes 3

- Texts that already have a label keep it, marked as labelled by a person.
- Every label the teacher gives is marked `"source": "teacher"` with the teacher's name, so you can always
  tell them apart.
- `--votes 3` asks three times and keeps a label only when the answers agree (`--min-agreement`, default
  all of them). Texts with no clear answer are left out and counted.
- `--guide guide.json` gives the teacher a line on what each label means, for example
  `{"returns": "wants to send something back"}`.
- The prompt marks your text as data and tells the teacher to ignore instructions inside it. A reply that
  isn't exactly one of your labels is left out, not guessed.

## 3. Train the student

Train as usual on the output, for example `aistudio presets train` or the Studio's Train page, and test it
on texts a person labelled, never on teacher labels.

## Teachers

- **Ollama on this computer** (`--ollama-model`): free, and nothing leaves the computer. Install the
  Ollama app and pull a model first.
- **A hosted provider** (`--hosted-url`, `--hosted-model`, `--key-env`, `--price-in`, `--price-out`,
  `--monthly-tokens`): only for data classified as allowed to leave this computer
  (`aistudio data classify FILE public`), only when the setting `privacy.network_allowed` is on, and it
  stops before the monthly token budget is spent. The key is read from the environment variable you name
  and is never saved. Choosing a provider and a budget is up to you.

Labelling needs the trainer role and is written to the audit log.
