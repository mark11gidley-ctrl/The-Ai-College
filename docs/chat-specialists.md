# Specialist chat models

This is roadmap Phase 4: small chat models that know your subject, tested against the model they
started from. It uses the Ollama app on your computer to run models. Nothing leaves your computer.

The steps:

1. Build training data from your documents and question-and-answer files.
2. Write a test set with answers that can be checked.
3. See which base model and method fit your graphics card.
4. Fine-tune (LoRA) and load the result into Ollama. *This step needs PyTorch and a graphics card;
   the training command arrives with the next part of Phase 4.*
5. Test the fine-tuned model against its base, in the Studio's Chat page or on the command line.

## 1. Training data

    python3 -m aistudio chat build-data --qa faq.csv --docs my-docs/ -o chatdata/

- **Q&A files:** CSV or TSV with `question` and `answer` columns, or JSONL with `question`/`answer`
  (also `prompt`/`response` or `instruction`/`output`).
- **Documents:** a folder of `.md` and `.txt` files. Each Markdown heading with text under it becomes
  one example ("What does *guide* say about *Returns*?"). Plain text without headings is only turned
  into examples if you name a teacher model with `--teacher qwen2.5:3b`: the teacher writes a question
  for each passage, and the passage itself is the answer, so the teacher invents nothing in the answers.
- **Privacy:** emails, phone numbers, card and ID numbers, API keys and street addresses are replaced
  with placeholders such as `[EMAIL]`. `--keep-pii` turns that off; use it only for data that is yours.
- **Split:** about 10% of examples go to `test.jsonl`, chosen by a hash of each example, so adding
  examples later never moves old ones between train and test.

Check a file, and check that no test question is also in training:

    python3 -m aistudio chat check-data chatdata/train.jsonl --test chatdata/test.jsonl

## 2. A test set

One question per line, in `chat/tests/` inside your Studio folder so the Chat page finds it:

    {"id": "returns", "prompt": "How long do I have to return an item?", "check": {"type": "contains", "value": "30 days"}}
    {"id": "sum", "prompt": "What is 12 x 3?", "check": {"type": "number", "value": 36}}
    {"id": "pick", "prompt": "Which plan has phone support: A, B or C?", "check": {"type": "choice", "value": "C"}}
    {"id": "why", "prompt": "Why do we lock a test set?", "reference": "So it is never used for tuning.", "check": {"type": "judge"}}

Check types: `exact`, `contains` (a value or a list, all must appear), `not_contains`, `regex`,
`number` (with optional `tolerance`), `choice` (options A to E unless you give `options`), and
`judge`. Everything except `judge` is decided by code. A `judge` question is graded 1 to 5 by a judge
model with a fixed rubric; 4 or more counts as a pass. The rubric's fingerprint and the judge's name are
saved with every result, so you can tell when a judge changed. Prefer checkable answers: they cannot
drift.

## 3. What fits your computer

    python3 -m aistudio chat plan --data chatdata/train.jsonl

This reads your graphics card (the same check as `aistudio hardware`) and picks a base model and
method, LoRA when the model fits in 16-bit and QLoRA (4-bit) when it does not. The memory figures are
rough guides, not measurements. Without a graphics card it says so: LoRA on a CPU is too slow to be
practical. Each base model has its own licence; the plan shows it.

## 4. Load a model into Ollama

After fine-tuning you have either a LoRA adapter for a base model or a merged GGUF file. Write a
Modelfile and load it:

    python3 -m aistudio chat modelfile --base qwen2.5:1.5b --adapter out/adapter --system "You answer questions about our shop." -o Modelfile
    python3 -m aistudio chat ollama-create shop-helper --modelfile Modelfile

The adapter must have been trained on that same base model.

## 5. Compare with the base model

In the Studio, open **Chat**. Ask both models the same question side by side, or run a test set on
both. The result says which model wins, with a 95% interval on the difference, and is saved in
`chat/results/`. On the command line:

    python3 -m aistudio chat test --set chat/tests/shop.jsonl --model shop-helper --base qwen2.5:1.5b

## Limits

- Ollama must be running on this computer. The client refuses any address that is not this computer.
- A small test set gives a wide interval. Thirty or more checkable questions make the verdict useful.
- A teacher model's questions are only as good as the teacher. Spot-check them in `train.jsonl`.
