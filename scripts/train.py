"""Verifica a planilha, treina o classificador de intenção e roda o teste de ponta a ponta.
"""
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

from bot.bot import MangaBot
from bot.dados import BASE, carregar_obras
from bot.entidades import EntityExtractor
from bot.vocabulario import normalize

SEED = 42
PREFIXOS = ["por favor, ", "ei bot, ", "então, ", "olha, ", "me diz: ", "queria saber: ", "bot, ", "poderia me dizer: "]
SUFIXOS = [" por favor", " pra mim", " aí", " hein", " ?"]
NUMEROS = [1, 2, 3, 5, 8, 10, 12, 20, 24, 30, 40, 1970, 1985, 1990, 1998, 2000, 2010]


CASOS = [
    ("oi, tudo bem?", "saudacao"), ("valeu!", "agradecimento"), ("até mais", "despedida"),
    ("o que você faz?", "ajuda"), ("quem te criou?", "sobre_bot"),
    ("fale sobre Slam Dunk", "info_obra"), ("Incal", "info_obra"), ("fale sobre bersek", "info_obra"),
    ("qual é a história de Thorgal?", "sinopse_obra"), ("resumo de Vagabond", "sinopse_obra"),
    ("sinopse de vinland sagaa", "sinopse_obra"),
    ("quem criou Vinland Saga?", "detalhe_obra"), ("one piece já acabou?", "detalhe_obra"),
    ("qual a editora de Ashita no Joe", "detalhe_obra"),
    ("mostre os mangás seinen", "buscar_obras"), ("obras de fantasia finalizadas", "buscar_obras"),
    ("quais HQs você tem?", "buscar_obras"), ("obras lançadas depois de 1995", "buscar_obras"),
    ("mangás curtos", "buscar_obras"),
    ("quem desenhou Berserk", "detalhe_obra"), ("de onde é Monster?", "detalhe_obra"),
    ("quem é o roteirista de Death Note", "detalhe_obra"),
    ("obras do Japão finalizadas", "buscar_obras"), ("quadrinhos franceses", "buscar_obras"),
    ("obras roteirizadas por Alan Moore", "buscar_obras"),
    ("quantas obras francesas existem?", "contar_obras"),
    ("quantas obras de aventura existem?", "contar_obras"), ("quantos mangás shounen tem?", "contar_obras"),
    ("me recomende algo parecido com Berserk", "recomendar_similar"),
    ("terminei Monster, o que leio agora?", "recomendar_similar"),
    ("quero ler algo de esportes", "recomendar_preferencia"), ("indica um mangá seinen sombrio", "recomendar_preferencia"),
    ("me surpreenda!", "surpresa"), ("escolhe qualquer uma pra mim", "surpresa"),
    ("qual a cotação do dólar?", "fora_de_escopo"), ("me conta uma piada", "fora_de_escopo"),
    ("quem ganhou a copa?", "fora_de_escopo"),
]

# verificação de conteúdo (não só da intenção)
CHECAGENS = [
    ("quais obras do Takehiko Inoue", ["Vagabond", "Slam Dunk"]),
    ("mangás de esportes", ["Slam Dunk", "Ashita no Joe"]),
    ("quem escreveu Monster", ["Naoki Urasawa"]),
    ("quantos volumes tem One Piece", ["114"]),
    ("quem desenhou Death Note", ["Takeshi Obata"]),
    ("quem escreveu Watchmen", ["Alan Moore"]),
    ("de que país é Thorgal", ["Bélgica"]),
    ("obras da França", ["Incal", "Asterix"]),
    ("obras roteirizadas por Alan Moore", ["Watchmen"]),
    ("quadrinhos do Brasil", ["Cheiro do Ralo"]),
    # recomendação: toda indicação vem com explicação
    ("me recomende algo parecido com Berserk", ["Por quê", "em comum"]),
    ("indica um mangá seinen sombrio finalizado", ["Por quê", "Finalizado"]),
    # perguntas compostas (mais de um atributo na mesma frase)
    ("quem escreveu e de que país é Thorgal", ["Jean Van Hamme", "Bélgica"]),
    ("quem desenhou e quem escreveu Death Note", ["Takeshi Obata", "Tsugumi Ohba"]),
    ("qual a editora e quantos volumes tem Berserk", ["Panini", "43"]),
    ("quem escreveu, quem desenhou e de onde é Watchmen", ["Alan Moore", "Dave Gibbons", "Estados Unidos"]),
    # pessoa só com crédito de autor: a busca por papel explica onde ela aparece
    ("obras desenhadas por Chuck Austen", ["Miracleman"]),
]

ENTIDADES = [
    ("quadrinhos ingleses", lambda e: e["pais"] == ["Reino Unido"]),
    ("quero ler em inglês", lambda e: not e["pais"]),
    ("tem tradução em japonês?", lambda e: not e["pais"]),
    ("mangás japoneses", lambda e: e["pais"] == ["Japão"]),
    ("mangás de arte marcial", lambda e: e.papel is None),
    ("desenho animado de One Piece", lambda e: e.papel is None),
    ("quem faz a arte de Berserk", lambda e: e.papel == "ilustrador"),
    ("obras roteirizadas por Alan Moore", lambda e: e.papel == "roteirista" and e["autor"] == ["Alan Moore"]),
    ("obras do Moebius", lambda e: e["autor"] == ["Moebius (Jean Giraud)"]),
    ("obras do Buronson", lambda e: e["autor"] == ["Sho Fumimura (Buronson)"]),
    ("mangás de ópera espacial", lambda e: e["genero"] == ["Ópera Espacial"]),
    ("quero um faroeste", lambda e: e["genero"] == ["Faroeste"]),
]


def typo(text, rng, p=0.3):
    out = []
    for w in text.split():
        if "{" in w or len(w) < 5 or rng.random() > p:
            out.append(w)
            continue
        i = rng.randrange(1, len(w) - 1)
        kind = rng.choice(["del", "swap", "dup"])
        w = (w[:i] + w[i + 1:] if kind == "del" else
             w[:i] + w[i + 1] + w[i] + w[i + 2:] if kind == "swap" else w[:i] + w[i] + w[i:])
        out.append(w)
    return " ".join(out)


def fill(tpl, rng, pool):
    def rep(m):
        slot = m.group(1)
        return str(rng.choice(NUMEROS)) if slot == "numero" else rng.choice(pool[slot])
    return re.sub(r"\{(\w+)\}", rep, tpl)


def make_pipeline():
    feats = FeatureUnion([
        ("palavras", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("caracteres", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)),
    ])
    return Pipeline([("feat", feats), ("clf", LogisticRegression(C=20, max_iter=3000))])


def main():
    rng = random.Random(SEED)
    obras, avisos = carregar_obras(verificar=True)
    print(f"{len(obras)} obras lidas de data/Base_Dados.csv")
    intents = json.load(open(BASE / "data" / "intents.json", encoding="utf-8"))
    oos = intents.pop("_fora_de_escopo")

    vocab = {w for tpls in intents.values() for t in tpls for w in normalize(re.sub(r"\{\w+\}", " ", t)).split()}
    ex = EntityExtractor(obras, vocab)
    pool = {k: [a for a in v if normalize(a)] for k, v in ex.surface.items()}

    tpls = [(t, label) for label, lst in intents.items() for t in lst]
    labels = [l for _, l in tpls]
    tr_idx, te_idx = train_test_split(range(len(tpls)), test_size=0.25, stratify=labels, random_state=SEED)

    def build(indices, variants):
        X, y = [], []
        for i in indices:
            tpl, label = tpls[i]
            for v in variants:
                txt = v(tpl, rng)
                X.append(ex.extract(fill(txt, rng, pool)).masked)
                y.append(label)
        return X, y

    ident = lambda t, r: t
    pre = lambda t, r: r.choice(PREFIXOS) + t
    suf = lambda t, r: t + r.choice(SUFIXOS)
    ty = lambda t, r: typo(t, r)
    pre_ty = lambda t, r: r.choice(PREFIXOS) + typo(t, r)
    ty_suf = lambda t, r: typo(t, r) + r.choice(SUFIXOS)

    Xtr, ytr = build(tr_idx, [ident, ident, pre, suf, ty, pre_ty, ty_suf])
    Xte, yte = build(te_idx, [ident, ident])
    Xno, yno = build(te_idx, [pre_ty, ty_suf])

    modelo = make_pipeline()
    modelo.fit(Xtr, ytr)
    acc_limpo = accuracy_score(yte, modelo.predict(Xte))
    acc_ruido = accuracy_score(yno, modelo.predict(Xno))

    Xin, yin = Xte + Xno, yte + yno
    p_in = modelo.predict_proba(Xin).max(axis=1)
    ok_in = np.array([a == b for a, b in zip(list(modelo.predict(Xin)), yin)])
    Xout = [ex.extract(t).masked for t in oos]
    p_out = modelo.predict_proba(Xout).max(axis=1)
    cls_out = modelo.predict(Xout)
    grade = []
    for t in np.arange(0.30, 0.71, 0.05):
        aceita = float(np.mean(ok_in & (p_in >= t)))
        rejeita = float(np.mean((cls_out == "fora_de_escopo") | (p_out < t)))
        grade.append((float(t), aceita, rejeita))
    teto = max(a for _, a, _ in grade)
    melhor_t = max(t for t, a, _ in grade if a >= teto - 0.04)

    (BASE / "models").mkdir(exist_ok=True)
    joblib.dump({"pipeline": modelo, "threshold": melhor_t, "vocab": sorted(vocab), "model": "Regressão Logística"},
                BASE / "models" / "intent_model.joblib")

    bot = MangaBot()
    certos = sum(bot.reply(f)[1]["intencao"] == esperado for f, esperado in CASOS)
    ok_cont = sum(all(x in bot.reply(f)[0] for x in termos) for f, termos in CHECAGENS)
    falhas = [f for f, ok in ENTIDADES if not ok(bot.extractor.extract(f))]


if __name__ == "__main__":
    main()
