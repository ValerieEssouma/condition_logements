#!/usr/bin/env bash
# Refait tout le pipeline (nécessite requirements-dev.txt). Long : plusieurs minutes à dizaines de minutes.
set -e
python -m src.preprocessing
python -m src.experiments
python -m src.finalize
python -m src.explain
python -m src.cross_validation
