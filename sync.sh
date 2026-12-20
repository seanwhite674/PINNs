#!/bin/bash
# Sync code with GitHub and the Paper/ folder with Overleaf
set -e
msg="${1:-Sync}"
git add -A
git commit -m "$msg" || true
git pull
git subtree pull --prefix=Paper overleaf main --squash -m "Pull paper from Overleaf"
git push
git subtree push --prefix=Paper overleaf main
