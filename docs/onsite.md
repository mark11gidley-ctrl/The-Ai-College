# On-site server

Run The Ai College on one machine inside your organisation's network, so a team uses it from their
browsers and nothing leaves the building. This is the same Studio as `aistudio ui --accounts`, with a
setup step, a safety check before it starts, a service that restarts it, and nightly encrypted backups.

## Set up

You need a machine (Linux is easiest), a TLS certificate and key for its name, and an admin.

    python3 -m aistudio server init --host 0.0.0.0 --tls-cert tls/cert.pem --tls-key tls/key.pem
    python3 -m aistudio users add ana --role admin
    python3 -m aistudio keygen            # the backup key; keep a copy offline
    python3 -m aistudio server doctor

`init` writes `.aistudio/server.json` and a `deploy/` folder, and turns on the team policy that everyone
signs in. It refuses to replace files from an earlier `init` unless you pass `--force`. A host that the
network can reach must have a certificate and key; only a loopback host may skip them.

The `deploy/` folder holds:

- `aicollege.service`: a systemd service that runs `aistudio server start`, restarts it if it stops,
  and can write only to the workspace folder.
- `aicollege-backup.service` and `aicollege-backup.timer`: one encrypted backup every night at 02:30.
- `docker-compose.yml`: the same server in a container, with a read-only filesystem, no extra
  privileges and the workspace mounted at `/work`. Keep the certificate and key inside the workspace and
  give their paths relative to it.
- `README.txt`: the commands to install them.

The backup key goes in `/etc/aicollege/env` (systemd) or `deploy/aicollege.env` (Docker) as
`AISTUDIO_KEY=...`, readable only by the service user.

## The doctor

`aistudio server doctor` prints every check and exits 0 only when the server is safe to start.

| Check | Blocks start | What it looks for |
|---|---|---|
| config | yes | `server.json` exists and is valid |
| https | yes | the certificate and key exist (or the host is loopback) |
| key-permissions | yes | only the owner can read the private key (Linux and macOS) |
| admin-account | yes | at least one admin who can sign in |
| sign-in-required | yes | the policy requires sign-in |
| workspace-health | yes | `aistudio admin check` finds no problems |
| backup-key | no | `AISTUDIO_KEY` is set |
| recent-backup | no | a backup from the last 48 hours |

`aistudio server start` runs the doctor first and does not start while a blocking check fails. Warnings
are printed and the server starts.

## Backups

    AISTUDIO_KEY=... python3 -m aistudio server backup

Each backup is an encrypted archive of `.aistudio`, `data`, `runs` and `projects`, named with the time,
in the backup folder (`backups/` unless you chose another). Only the newest few are kept (`--keep` at
`init`, 7 by default). Check one with `aistudio backup verify FILE` and restore with
`aistudio backup restore FILE --dest FOLDER`.

## Admin page

Admins can open `/admin` in the Studio for a read-only view of the workspace health check, the team
policy and the server checks. Changes stay on the command line.

## Roles

Every `server` command needs `configure`, which only admins have.

## Not included

A certificate itself (use your organisation's, or one from a certificate authority), single sign-on
with an outside identity provider, and installing the service files, which needs root on the machine.
