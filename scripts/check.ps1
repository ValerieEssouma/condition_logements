# Diagnostic + tests :  .\scripts\check.ps1
python check_env.py
python -m pip install pytest
python -m pytest -q
