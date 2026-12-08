# Próximo Volume

Chatbot de consulta e recomendação de mangás e HQs. A intenção de cada frase é identificada por um modelo de
machine learning, as respostas e recomendações vêm da planilha `data/Base_Dados.csv`.

## Início rápido

1. Coloque a planilha em `data/Base_Dados.csv`.
2. Instale e treine (uma vez):
   - **Linux / macOS:** `./instalar.sh`
   - **Windows:** dois cliques em `instalar.bat`
3. Abra o bot:
   - **Linux / macOS:** `./iniciar.sh` (interface web) ou `./iniciar.sh terminal`
   - **Windows:** dois cliques em `iniciar.bat` (ou `iniciar.bat terminal` no prompt)

Requisito: Python 3.10 ou mais novo. Os scripts criam o ambiente virtual (`.venv`), instalam as bibliotecas e treinam o
modelo sozinhos. Se a planilha ou o `intents.json` mudarem, rode o instalar de novo para retreinar.

## Uso manual (sempre a partir da raiz do projeto)

```
pip install -r requirements.txt
python scripts/train.py                 # treina e gera models/intent_model.joblib
python interfaces/terminal.py           # conversa no terminal
streamlit run interfaces/web.py         # interface web
```

Depois de editar `data/intents.json` ou a planilha, rode `python scripts/train.py` de novo.
