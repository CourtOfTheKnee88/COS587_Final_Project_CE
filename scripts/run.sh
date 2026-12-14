
#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

case "${1:-help}" in

    prepare)
        python scripts/build_collections.py \
            --splits train \
            --workers 8

        python -m src.index.index \
            --corpus data/processed/coliee_corpus.jsonl \
            --out data/processed/coliee_index.json
        ;;

    neural-fusion-train)
        bash scripts/run_overnight_neural.sh
        ;;

    fusion)
        bash scripts/run_overnight_fusion.sh
        ;;

    help|--help|-h)
        echo "COS587 Final Project"
        echo ""
        echo "Activate the COS587-FINAL environment first."
        echo "See README.md for prerequisites and reproduction steps."
        echo ""
        echo "Available commands:"
        echo "  bash scripts/run.sh prepare"
        echo "  bash scripts/run.sh neural-fusion-train"
        echo "  bash scripts/run.sh fusion"
        echo ""
        echo "Running without arguments does not execute experiments."
        ;;

    *)
        echo "Unknown command: $1" >&2
        echo "Run bash scripts/run.sh --help for usage." >&2
        exit 1
        ;;

esac
