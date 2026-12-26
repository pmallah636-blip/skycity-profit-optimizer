@echo off
REM One-click launcher (Windows). Creates a venv on first run.
if not exist .venv ( python -m venv .venv && call .venv\Scripts\activate && pip install -r requirements.txt ) else ( call .venv\Scripts\activate )
streamlit run app.py
