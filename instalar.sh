#!/usr/bin/env bash
# Prepara o projeto: cria o ambiente virtual, instala as bibliotecas e treina o modelo.
# Uso:  ./instalar.sh     (ou  bash instalar.sh)
set -e
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
if ! command -v "$PY" >/dev/null 2>&1; then
    echo "Python não encontrado. Instale o Python 3.10 ou mais novo (Arch: sudo pacman -S python)."
    exit 1
fi
if ! "$PY" -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)"; then
    echo "É preciso Python 3.10 ou mais novo. Versão encontrada: $("$PY" --version)"
    exit 1
fi
if [ ! -f data/Base_Dados.csv ]; then
    echo "Falta a planilha. Coloque o arquivo em data/Base_Dados.csv e rode de novo."
    exit 1
fi

# recria o ambiente se ele não funcionar (acontece quando a pasta do projeto é renomeada ou copiada)
if [ -d .venv ] && ! .venv/bin/python -c "pass" >/dev/null 2>&1; then
    rm -rf .venv
fi
[ -d .venv ] || "$PY" -m venv .venv

echo ">> Instalando as bibliotecas..."
.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install --quiet -r requirements.txt

echo ">> Treinando o modelo..."
.venv/bin/python scripts/train.py

echo
echo "Pronto! Para usar:"
echo "  ./iniciar.sh            abre a interface web"
echo "  ./iniciar.sh terminal   conversa no terminal"
