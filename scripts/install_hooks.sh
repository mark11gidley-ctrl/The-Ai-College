#!/bin/sh
# Installs a pre-commit hook that runs the secret scan on staged files.
set -e
root=$(git rev-parse --show-toplevel)
hook="$root/.git/hooks/pre-commit"
printf '#!/bin/sh\nexec python3 "%s/scripts/secret_scan.py" --staged\n' "$root" > "$hook"
chmod +x "$hook"
echo "installed $hook"
