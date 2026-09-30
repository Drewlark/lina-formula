#!/usr/bin/env bash
# Pre-commit hygiene check: the private module and any corpus DB must be
# git-ignored and must not be staged or tracked.  Exit non-zero on violation.
set -u
cd "$(git rev-parse --show-toplevel)" || exit 2
fail=0

# 1. these paths must be ignored (probe paths need not exist)
for p in systems/private/anything/system.yaml systems/private/drew_vault/core/system.yaml \
         lineara.db corpus.sqlite _data/lineara.db lina.local.toml tests/test_private_local.py; do
  if ! git check-ignore -q "$p"; then
    echo "NOT IGNORED: $p"; fail=1
  fi
done

# 2. nothing private/DB-like may be tracked or staged
bad=$(git ls-files --cached | grep -E '^systems/private/|\.(db|sqlite|sqlite3)$|^_data/|^lina\.local\.toml$|^tests/test_private_' || true)
if [ -n "$bad" ]; then
  echo "TRACKED/STAGED (must not be committed):"; echo "$bad"; fail=1
fi

if [ $fail -eq 0 ]; then echo "hygiene OK: private module + DB are ignored and untracked"; fi
exit $fail
