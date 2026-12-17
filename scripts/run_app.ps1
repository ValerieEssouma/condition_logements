# Lance l'application :  .\scripts\run_app.ps1
if (Test-Path .\.venv\Scripts\python.exe) { .\.venv\Scripts\python -m streamlit run app.py }
else { python -m streamlit run app.py }
