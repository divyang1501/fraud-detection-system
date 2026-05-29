@echo off

cd /d "C:\Users\Shruti Solanki\Desktop\Fraud Detection"

start cmd /k "cd api && ..\venv\Scripts\python -m uvicorn main:app --reload --port 8000"

ping 127.0.0.1 -n 6 > nul

start cmd /k "cd frontend-react && npm run dev"

ping 127.0.0.1 -n 9 > nul

start http://localhost:5173
