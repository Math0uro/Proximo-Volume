"""MangaBot - chatbot de consulta e recomendação de mangás e HQs (terminal).

    python chatbot.py            conversa

    python interfaces/terminal.py     (a partir da raiz do projeto; também vale  python -m interfaces.terminal)

Organização do projeto (dentro de bot/, cada arquivo depende só dos anteriores da lista):
  vocabulario.py   texto e vocabulário: sinônimos, stopwords, palavras de pergunta (edite aqui para ensinar palavras)
  dados.py         leitura, limpeza e validação da planilha; regra de autor; tabela de pessoas
  entidades.py     extração de entidades (obras, pessoas, países, gêneros, anos, volumes...)
  recomendador.py  recomendação por similaridade (TF-IDF)
  bot.py           o bot: intenção (ML) -> resposta
interfaces/terminal.py (este arquivo) e interfaces/web.py usam o bot; scripts/ tem o treino e as migrações.
As frases de treino ficam em data/intents.json.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # raiz do projeto: permite "from bot.bot import ..."

from bot.bot import MangaBot


def main():
    bot = MangaBot()
    print("=" * 60)
    print(" MangaBot - consulta e recomendação de mangás e HQs")
    print(f" {len(bot.obras)} obras carregadas. Digite 'ajuda' para ver o que sei fazer e 'sair' para encerrar.")
    print("=" * 60)
    while True:
        try:
            texto = input("\nVocê> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBot> Até mais!")
            break
        if not texto:
            continue
        resposta, info = bot.reply(texto)
        print("\nBot> " + resposta.replace("\n", "\n     "))
        if info.get("intencao") == "despedida":
            break


if __name__ == "__main__":
    main()
