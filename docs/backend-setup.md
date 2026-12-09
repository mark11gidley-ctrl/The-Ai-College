# Backend setup

- **Local (implemented):** Python 3.10+ with numpy, PyYAML, cryptography, and Pillow (`requirements.lock` pins the versions here). Run `python3 -m aistudio doctor`.
- **Local jobs (implemented):** `python3 -m aistudio jobs submit CONFIG DATA RUN_DIR`, then `jobs status|logs|cancel|fetch JOB`. Cancel checkpoints before stopping.
- **SSH and cloud (not implemented):** the classes exist and say why they are unavailable. They need a reachable host or an account, and a cloud run also needs a cost estimate approved first.
- **Secrets:** `AISTUDIO_KEY` from the environment only. Run `scripts/install_hooks.sh` once per clone to block commits containing secrets.
- **Roles:** `python3 -m aistudio access set USER viewer|trainer|admin`. With no roles file, the owner is admin.
