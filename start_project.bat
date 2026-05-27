@echo off

cd /d "C:\Users\Shruti Solanki\Desktop\Fraud Detection"

call venv\Scripts\activate

start cmd /k "cd api && uvicorn main:app --reload --port 8000"

ping 127.0.0.1 -n 6 > nul

start cmd /k "streamlit run frontend/app.py"

ping 127.0.0.1 -n 9 > nul

start http://localhost:8501