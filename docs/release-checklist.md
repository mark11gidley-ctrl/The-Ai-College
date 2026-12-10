# Release checklist

1. Run the full suite on Linux, macOS and Windows (`ci` workflow, manual trigger). Record the count.
2. Run `python -m pytest --cov=aistudio --cov-fail-under=70`.
3. Run `python scripts/secret_scan.py`.
4. Confirm `docs/openapi.yaml` matches the served routes (the OpenAPI sync test).
5. Regenerate the config reference (`python scripts/gen_config_docs.py`) and check it is unchanged.
6. Bump `version` in `pyproject.toml` and the `CHANGELOG.md` heading together.
7. Build the container: `docker build -t aistudio .` and run `aistudio --help` inside it.
8. Read `docs/limitations.md` and `docs/DECISIONS.md`; update the still-not-built list.
9. Tag only when the owner asks. Do not push tags or publish images from this checklist without that instruction.
