@echo off
rem Abre o bot.   iniciar.bat            -> interface web
rem               iniciar.bat terminal   -> conversa no terminal
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1

if not exist .venv\Scripts\python.exe goto preparar
if not exist models\intent_model.joblib goto preparar
goto abrir

:preparar
echo Primeiro uso: preparando o projeto...
call instalar.bat
if errorlevel 1 exit /b 1

:abrir
if /i "%1"=="terminal" (
    .venv\Scripts\python.exe interfaces\terminal.py
) else (
    .venv\Scripts\python.exe -m streamlit run interfaces\web.py
)
pause
