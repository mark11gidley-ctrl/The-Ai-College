# Getting started

The Ai College builds a small private AI that sorts text into labels you choose, for example sorting
your email into folders. Everything runs on your own computer. Nothing is sent anywhere.

You need no programming. Plan on about 30 minutes for your first one, most of it labelling examples.

## 1. Open the app

**Windows:** download `TheAiCollege-Setup-<version>.exe` from the latest release on the project's
GitHub Releases page and double-click it. It needs nothing else installed first. Windows may warn
that the app is from an unknown publisher, because it is not code-signed yet. Choose **More info**,
then **Run anyway**. The installer can also add PyTorch and Ollama for you; see
`docs/windows-installer.md`. Afterwards, open **The Ai College** from the Start menu.

The single file `ai-hub.exe` on the same page still works too, without installing anything.

The app opens in its own window on the **Start here** page.

**From the source code (any system):** install Python 3.10 or newer, then in the project folder run

```
python -m pip install -e ".[desktop]"
python -m aistudio desktop
```

Without the `desktop` extra, `python -m aistudio desktop` opens the same page in your browser.

## 2. Create a project

On **Start here**, give the project a short name, say what it should sort, and list 2 to 6 labels
separated by commas, for example `bills, work, personal, newsletters`.

## 3. Add examples

Upload a file or paste examples, one per line:

- **Your email:** export it as an `.mbox` file (Google Takeout for Gmail, or Thunderbird's
  ImportExportTools) and upload it.
- **A spreadsheet:** save it as CSV. If it already has a column of labels, type that column's name
  under *Options for CSV files*.
- **Folders:** put examples in folders named after your labels, zip the folders, and upload the zip.

Email addresses, phone numbers and similar details are replaced with placeholders unless you tick the
box to keep them.

## 4. Check and label

The **Check** step shows how many examples each label has and warns about problems. The **Label**
step shows one example at a time: click the right label, or **Skip**. Aim for at least 50 per label;
300 or more in total gives a much better answer.

## 5. Train and test

Click **Train and test**. The app keeps a fifth of your labelled examples aside as a test it never
trains on, tries three settings, and then says plainly whether the model beats two simple guesses.
If it does not, label more examples and try again.

After the first run, the Label step shows the examples the model is least sure about first. Those
teach it the most.

## 6. Use it

- **Try it:** type a text and see the label it picks.
- **Download the model:** a `.aisb` file another copy of the app can import.
- **Make it live** and **Start the local API:** other programs on this computer can then ask the
  model for labels. Create an API key if you want every request to need one. Programs can use the
  clients in `clients/` (see `docs/public-api.md`).

## Install it as an app

The Studio can be added to a phone's home screen or a computer's app list: open it in the browser and
choose "Add to Home Screen" (Safari on iPhone and iPad), "Install app" (Chrome or Edge) or "Add to home
screen" (Chrome on Android). On a phone this needs the on-site server (`docs/onsite.md`) or team mode
with HTTPS, because a phone is a separate device. Nothing is stored on the device: the app opens the
same pages, and you still sign in.

## When something goes wrong

Each step explains what it needs in plain words. The menu on the left holds the expert pages
(runs, calibration, drift and more) when you want to look deeper. Problems and ideas go in the
project's GitHub Issues.
