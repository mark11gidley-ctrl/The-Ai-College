# The specialist library

Share a trained specialist so nobody starts from zero, and install other people's with a score you can
trust.

## Pack a specialist

    python3 -m aistudio library pack runs/my-run --test my-test.jsonl -o mood.aicspec \
        --name mood --licence MIT --author "Your name" --description "Sorts reviews by mood"

A `.aicspec` file holds the model, its model card, the test set you give (at least 20 examples, kept
apart from training) and a manifest with a SHA-256 for every file. Packing refuses:

- a licence that isn't one of MIT, Apache-2.0, BSD-3-Clause, CC0-1.0, CC-BY-4.0, CC-BY-SA-4.0 or
  CC-BY-NC-4.0;
- a test set, description or author name that holds personal details such as emails, phone numbers or
  card numbers (run `aistudio data clean` first);
- encrypted weights, which nobody else could read;
- a remix of a CC-BY-SA-4.0 specialist under any other licence.

## Check one yourself

    python3 -m aistudio library verify mood.aicspec

Verifying checks every file and checksum, checks the licence and privacy again, then scores the bundled
test set on this computer. The library only lists a file whose score here matches what it claims.

The score is measured on the author's own test set. It shows the file is honest about that set, not that
the model works on your data. Try it on yours before relying on it.

## The library folder

    python3 -m aistudio library publish mood.aicspec
    python3 -m aistudio library list reviews
    python3 -m aistudio library show mood
    python3 -m aistudio library install mood        # into runs/mood-1.0.0
    python3 -m aistudio library rate mood 5
    python3 -m aistudio library report mood --reason "the labels look wrong"
    python3 -m aistudio library remix mood --data my-data.jsonl --run runs/my-mood

The library lives in `.aistudio/library` inside the project. A version can't be replaced with different
contents; publish a new version instead. Installing checks the stored file again. A remix trains the same
settings on your own data and records where it came from, so a specialist packed from it says it's a fork.

The Studio's **Library** page lists the same specialists with their checked scores and lets you install
and rate them.

## Admins

    python3 -m aistudio library reports
    python3 -m aistudio library takedown mood --reason "copied data"

A takedown removes the listing and the stored file, and blocks that exact file from being listed again.
Publishing and installing need the trainer role; reports and takedowns need admin. Each is written to the
audit log.

## Sharing beyond one computer

`aistudio library export-index -o index.json` writes the listing (names, scores, licences, ratings) with
no model files and no test sets, ready for a website to show.

`aistudio library site -o site` writes the same listing as static web pages: an index with each
specialist's verified score against its baseline, licence and rating, and a page per specialist with its
model card and remix lineage. The pages hold no model files and no test data, run no scripts, and can be
put on any web host. Putting them online is your choice; the command only writes the folder. It writes
only into an empty folder or one it made before.

Accounts for people publishing to a shared website, and moderating it, are not built: they need a server
and someone to run it.
