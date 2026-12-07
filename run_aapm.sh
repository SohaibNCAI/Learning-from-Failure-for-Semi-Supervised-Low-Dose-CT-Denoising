#!/usr/bin/env bash
# Whole CT study on the 2016 AAPM-Mayo challenge data. Run from the research folder: bash run_aapm.sh
set -e -o pipefail
R="$(pwd -W 2>/dev/null || pwd)"
PY=.venv/Scripts/python.exe
IQA=.venv_iqa/Scripts/python.exe
export PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1 TORCH_HOME="$R/tools/torch" HF_HOME="$R/tools/hf"
[ -f data/ct/manifest.json ] || $PY -I tools/prepare_aapm.py "$R"
[ -f data/ct/split.json ] || $PY src/ct_data.py
$PY src/ct_train.py
$PY src/ct_eval.py
$IQA src/ct_extra.py check
$IQA src/ct_extra.py train
$PY src/ct_extra.py eval
echo AAPM PIPELINE COMPLETE
