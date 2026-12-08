@echo off
rem Prepara o projeto: cria o ambiente virtual, instala as bibliotecas e treina o modelo.
rem Uso: dar dois cliques neste arquivo.
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1

set PY=python
where py >nul 2>nul && set PY=py -3

%PY% -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
if errorlevel 1 (
    echo E preciso ter o Python 3.10 ou mais novo instalado. Baixe em https://www.python.org/downloads/
    echo Na instalacao, marque a opcao "Add Python to PATH".
    pause
    exit /b 1
)
if not exist data\Base_Dados.csv (
    echo Falta a planilha. Coloque o arquivo em data\Base_Dados.csv e rode de novo.
    pause
    exit /b 1
)

rem recria o ambiente se ele nao funcionar (acontece quando a pasta do projeto e renomeada ou copiada)
if exist .venv\Scripts\python.exe (
    .venv\Scripts\python.exe -c "pass" >nul 2>nul
    if errorlevel 1 rmdir /s /q .venv
)
if not exist .venv\Scripts\python.exe %PY% -m venv .venv
if errorlevel 1 goto erro

echo ^>^> Instalando as bibliotecas...
.venv\Scripts\python.exe -m pip install --quiet --upgrade pip
.venv\Scripts\python.exe -m pip install --quiet -r requirements.txt
if errorlevel 1 goto erro

echo ^>^> Treinando o modelo...
.venv\Scripts\python.exe scripts\train.py
if errorlevel 1 goto erro

echo.
echo Pronto! Para usar, de dois cliques em iniciar.bat
pause
exit /b 0

:erro
echo.
echo Algo deu errado. Leia as mensagens acima.
pause
exit /b 1
