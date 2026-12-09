# Cost guide

- Local CPU training costs $0 and is always allowed.
- A paid run must carry an estimate: hours × hourly rate, plus tokens × price per million. `python3 -m aistudio spend estimate --hours 2 --rate 0.5`.
- Caps: $25 compute, $15 API tokens, $10 storage, $50 total. Alerts at 50%, 80%, and 100%. At 100% a category is blocked.
- `train --estimate-hours H` checks the estimate against the caps before starting. A refused run exits with status 3.
- **Not wired yet:** API-token and storage spend are not recorded automatically, because no hosted API or cloud backend exists. Record them by hand with `spend record` until they do.
- Current spend: $0.00. Nothing paid has run.
- Idle-instance shutdown and cloud-job estimates do not apply until a cloud backend exists.
