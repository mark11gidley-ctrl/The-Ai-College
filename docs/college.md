# The College: lessons and challenges

The Ai College teaches as you build. Each lesson explains one idea in a few short paragraphs, then looks
at your own run or data file and tells you what it sees there. Challenges give you a goal and score your
model on examples it has never seen.

## Lessons

    python3 -m aistudio learn list
    python3 -m aistudio learn lesson overfitting --run runs/my-run
    python3 -m aistudio learn lesson mistakes --run runs/my-run --data my-data.jsonl
    python3 -m aistudio learn done overfitting

The Foundations course has four lessons:

- **Good data** (`data`): how many examples, how balanced the labels are, repeats and missing labels.
- **Learning by heart** (`overfitting`): where the check-set loss turned, and what the College kept.
- **Is it any good?** (`evaluation`): the score at the best epoch, compared with always giving the
  commonest answer.
- **Read the mistakes** (`mistakes`): the commonest mix-up and the mistakes the model was sure about.

In the Studio, open **Learn**, pick a lesson, then pick your run or data file and press **Look at mine**.

## Challenges

    python3 -m aistudio learn challenges
    python3 -m aistudio learn check spam-hour --run runs/my-run

Each challenge names a preset, for example `email-intent` for the spam filter, and a target score. The
check scores your run on a test set made from that preset's own word lists with a seed that the demo
data never uses, and compares it with always giving the commonest answer. You pass when you reach the
target and beat that by at least 10 points. A check that doesn't pass says what to try next.

This is practice. Passing shows your model learned the preset's task, not that it works on real mail.
For a real number, use your own locked test set (see `docs/real-data-guide.md`).

Checking needs the trainer role. Every check is written to the audit log.

## Progress and the completion page

    python3 -m aistudio learn progress
    python3 -m aistudio learn certificate -o foundations.html

Progress is kept per person in `.aistudio/college/progress.json`. A passed challenge stays passed; until
one passes, the latest attempt is kept. Once every lesson is read and one challenge is passed, the
completion page lists the challenges and their scores. It is a record made on this computer, not an
accredited qualification, and it says so.

## Teachers

    python3 -m aistudio learn class

In team mode (`docs/team-mode.md`) each person signs in, so the College keeps their progress apart. The
class view, on the command line or at **Learn → /learn/class** in the Studio, shows everyone's lessons,
passed challenges and best score. It needs the admin role.
