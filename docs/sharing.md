# Sharing presets, skill packs and plugins

## Presets

`aistudio presets export NAME -o FILE` writes one preset (built in or your own) to a JSON file with a
SHA-256 checksum over its contents. `aistudio presets install FILE` (needs the `configure` role):

- checks the format and the checksum, so a file edited after export is refused;
- validates every field the same way as `presets validate`, including the ban on secret-like settings;
- refuses a built-in preset's name, and refuses to replace a different preset you already have;
- writes it to `presets/NAME.json`. Nothing in a preset runs.

## Skill packs

Unchanged: `aistudio skill pack` and `aistudio skill install` (see the README). A pack carries a checksum for
each file and never runs anything.

## Plugins

A plugin is a folder with `plugin.json` listing every file with its SHA-256, an `entry` script and a `kind`.
The one kind today is `transform`: it reads `{"records": [...]}` as JSON on standard input and writes
`{"records": [...]}` to standard output. Each record needs a `text` string; `id` and `label` are kept as given.

1. **Write one:** `aistudio plugin new FOLDER --name NAME` writes an example that tidies whitespace.
   After editing, re-hash it with `aistudio plugin manifest FOLDER --name NAME --version X --entry main.py`.
2. **Install:** `aistudio plugin install FOLDER` (`configure`) copies it only if every hash matches.
   Nothing runs.
3. **Trust:** `aistudio plugin trust NAME` (`configure`) records the manifest's digest. Read the code first.
   Any later change to the plugin's files or manifest takes the trust away until you trust it again.
   `aistudio plugin untrust NAME` removes it.
4. **Run:** `aistudio plugin run NAME --input in.jsonl --output out.jsonl` (`train`).

How a plugin runs:

- in a separate Python process (`python -I -B`), started in an empty temporary folder;
- with a minimal environment: no API keys, tokens or other variables from yours;
- with a time limit (60 seconds by default, `--timeout`) and a 64 MB cap on its output;
- its output is checked before it's written, and trust, runs and record counts go in the audit log.

**This is process isolation, not a sandbox.** A plugin's code can still read files your account can read
and use the network. Trust only plugins whose code you have read, from people you trust.
