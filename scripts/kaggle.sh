#!/usr/bin/env bash
# Wrapper WSL tương đương: ./scripts/kaggle.sh <cmd>
exec python3 "$(dirname "$0")/kaggle_cli.py" "$@"
