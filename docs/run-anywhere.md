# Run a specialist anywhere

`aistudio portable` turns a text specialist into one file that runs with nothing installed and no
network:

    python3 -m aistudio portable --run runs/triage --to python -o triage.py
    python3 -m aistudio portable --run runs/triage --to js -o triage.js
    python3 -m aistudio portable --run runs/triage --to html -o triage.html

| File | Runs on | How |
|---|---|---|
| `triage.py` | a Raspberry Pi, a server, any computer with Python 3.8+ | `python3 triage.py "where is my parcel"`, or `from triage import predict` |
| `triage.js` | Node 12+, or a web page | `node triage.js "where is my parcel"`, or `require("./triage.js").predict(text)` |
| `triage.html` | any browser, including a phone's | open the file; type, and the label appears as you type |

Each file carries the labels, the "not sure" threshold and only the weights the model uses, and repeats
the College's word splitting and hashing exactly. The tests check that all three give the same answers as
the College itself.

The HTML page has a content security policy that blocks every network request, so nothing typed into it
leaves the device. To put it on a phone, send yourself the file and open it, or host it on any web space.

Limits:

- Only logistic-regression text runs, the default. Embedding-bag runs and picture or sound specialists are
  not exported yet.
- Encrypted runs are refused, because the export would be a plain copy of the weights. Anyone with the file
  can read the model, so share it only where you would share the model itself.
- An app-store app is a separate job: it needs a developer account, signing and store review, which only
  the owner can do. The HTML page works on phones without it.
