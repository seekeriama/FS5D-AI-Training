@echo off
rem Train the FS5D defect AI model from every library under data\ (see train.py for the options).
rem Result: models\<date_time>\ with defect_model.onnx, model.json and report.md
cd /d "%~dp0"
".venv\Scripts\python.exe" -I -W ignore train.py %*
pause
