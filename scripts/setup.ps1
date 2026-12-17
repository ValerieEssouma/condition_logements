# Installation (depuis le dossier du projet) :  .\scripts\setup.ps1
python -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install --default-timeout=1000 --retries 10 -r requirements.txt
.\.venv\Scripts\python check_env.py
