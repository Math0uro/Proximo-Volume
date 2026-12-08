#!/usr/bin/env bash
# Abre o bot.   ./iniciar.sh           -> interface web
#               ./iniciar.sh terminal  -> conversa no terminal
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ] || [ ! -f models/intent_model.joblib ]; then
    echo "Primeiro uso: preparando o projeto..."
    bash ./instalar.sh || exit 1
fi

if [ "$1" = "terminal" ]; then
    .venv/bin/python interfaces/terminal.py
else
    .venv/bin/python -m streamlit run interfaces/web.py
fi
