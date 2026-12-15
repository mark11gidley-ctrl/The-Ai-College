# The router

The router is one front door for a team of specialists. Each question goes to the specialist that fits it.
A specialist that is sure answers. When it isn't sure, or when no specialist fits, the question goes to a
bigger model in the Ollama app on this computer, the "fallback". Nothing leaves your computer.

This is the "small model with big-model backup" setup: most questions are answered fast and free by a
small specialist, and only the hard ones wait for the big model.

## Set up a team

    python3 -m aistudio router add banking --run runs/banking --min-confidence 0.6 --about "card and account questions"
    python3 -m aistudio router add travel --run runs/travel
    python3 -m aistudio router fallback --ollama qwen2.5:14b
    python3 -m aistudio router show

- `--run` is a trained run in this project, one you trained or installed from the library.
- `--ollama NAME` adds a chat specialist instead, such as a LoRA model you made with `chat ollama-create`.
- `--min-confidence` is how sure a text specialist must be to answer by itself (0 to 1). Below it, the
  question goes to the fallback.
- `router show` prints the team and plain warnings about anything that will route badly.

The team is kept in `.aistudio/router.json`.

## How a specialist is picked

- **One specialist:** it gets every question.
- **No gate:** every text specialist scores the question, and the most confident one wins. Confidence is
  measured above chance, so a specialist with 3 labels doesn't win just because it has fewer labels than
  one with 77.
- **A gate:** a small classifier whose labels are the specialists' names picks. Train one from example
  questions for each specialist (JSONL with a `text` field, at least 10 each):

      python3 -m aistudio router train-gate --examples banking=bank-questions.jsonl \
          --examples travel=trip-questions.jsonl --run-dir runs/router-gate

  When the gate is less sure than its own `--min-confidence` (default 0.5), the question goes to the
  fallback. A gate is needed to route to chat specialists, because they can't score a question themselves.

## What the fallback does

- For a text specialist that was unsure, the fallback sorts the question into that specialist's labels,
  with the same prompt as `distill label` (the question is fenced as data, and instructions inside it are
  ignored). `--votes 3` asks three times and takes the majority.
- When no specialist fits and every specialist is a text one, the fallback sorts the question into all of
  their labels together.
- For chat questions, the fallback answers in its own words.
- If the fallback gives no clear label, or Ollama isn't answering, the specialist's guess is kept and the
  answer is marked unsure.

With no fallback, an unsure specialist's guess is kept and marked unsure.

## Ask it

    python3 -m aistudio router ask "my card hasn't arrived"
    cat questions.txt | python3 -m aistudio router ask

Each answer says which specialist the question was routed to and how, who answered, the specialist's
confidence, and why it went to the fallback if it did. The Studio's **Router** page shows the team and asks
it a question the same way.

## Score it

    python3 -m aistudio router eval test.jsonl --sweep -o reports/router.json

The test set is JSONL with `text` and `label`. The report gives accuracy and macro-F1 for the whole team,
how many questions went to the fallback, and each answerer's share and accuracy.

With `--sweep`, the fallback is asked about every question once, and the report adds:

- the score and the share sent to the fallback at confidence thresholds from 0 to 0.95, so you can pick the
  threshold that keeps the score while sending the fewest questions to the big model;
- `fallback_alone`: the big model on every question;
- `specialists_alone`: the specialists with no fallback.

`--no-fallback` scores the specialists alone without calling Ollama at all. `--limit N` scores only the first
N questions, which helps when the fallback is slow on your computer.

## The small-versus-big experiment

This covers step 7 of the experiment in "Making small AIs match big ones": train a specialist (steps 4 to
6), add it with `router add`, set your biggest local model as the fallback, then run
`router eval banking77-test.jsonl --sweep`. One run gives you the big model alone, the small model alone and
the combined team at each threshold, with the share of questions the big model had to answer.

To put every step of the experiment side by side with a verdict, use the scorecard
(`scorecard add NAME TEST --router`, see `docs/scorecard.md`).

## Roles

Changing the team needs the register role, training a gate needs train, asking needs classify and scoring
needs eval. Every change is written to the audit log.
