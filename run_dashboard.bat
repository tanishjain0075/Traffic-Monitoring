@echo off
rem Activate virtual environment and launch Streamlit dashboard
call venv\Scripts\activate.bat
streamlit run app\dashboard.py

