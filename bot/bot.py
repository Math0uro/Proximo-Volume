import random
from dataclasses import replace

import joblib
import pandas as pd

from .dados import BASE, carregar_obras, mesma_pessoa, split, tabela_pessoas
from .entidades import EntityExtractor
from .recomendador import Recommender
from .vocabulario import (ARTIGO_PAIS, ATRIBUTOS, EXTRA_STOP, NAO_TENHO, PRONOMES, STOPWORDS, normalize,
                         papeis_da_frase)

EXEMPLOS = [
    "me fale sobre Berserk", "sinopse de Vagabond", "quem escreveu Monster?", "quantos volumes tem One Piece?",
    "quais obras de esportes?", "mangás de Takehiko Inoue", "quantas HQs você tem?",
    "quem desenhou Death Note?", "obras do Japão finalizadas", "de que país é Thorgal?",
    "obras parecidas com Vinland Saga", "quero algo sombrio de fantasia", "me surpreenda",
]


class MangaBot:
    def __init__(self):
        self.obras, self.avisos = carregar_obras()
        self.obras["volumes_n"] = pd.to_numeric(self.obras["volumes"], errors="coerce")
        self.obras["ano_n"] = pd.to_numeric(self.obras["ano_inicio"], errors="coerce")
        modelo = BASE / "models" / "intent_model.joblib"
        if not modelo.exists():
            raise SystemExit("Modelo não encontrado. Rode primeiro:  python scripts/train.py")
        bundle = joblib.load(modelo)
        self.model, self.threshold = bundle["pipeline"], bundle["threshold"]
        self.vocab = set(bundle["vocab"])
        self.extractor = EntityExtractor(self.obras, bundle["vocab"])
        self.rec = Recommender(self.obras)
        self.pessoas = tabela_pessoas(self.obras)
        self.last_obra: str | None = None
        self.ref_unica: str | None = None
        self.estruturado: dict | None = None  # última recomendação em forma de dados (a interface web desenha cartões com ela)
        self.rng = random.Random()

    def row(self, titulo):
        return self.obras[self.obras.titulo == titulo].iloc[0]

    @staticmethod
    def lista(v):
        return ", ".join(split(v)) or "—"

    def linha(self, r) -> str:
        extra = ", ".join(x for x in (" / ".join(split(r.tipo)), " / ".join(split(r.demografia))) if x)
        return f"{r.titulo} ({extra}) — {self.lista(r.generos)}"

    def creditos(self, r) -> list[tuple[str, list[str]]]:
        """[('Roteiro e arte', [...])] ou [('Roteiro', [...]), ('Arte', [...])]; cai em 'Autor' se a base não separa os papéis."""
        rot, ilu = split(r.roteirista), split(r.ilustrador)
        if not (rot or ilu):
            return [("Autor", split(r.autor))] if split(r.autor) else []
        if rot and ilu and {normalize(x) for x in rot} == {normalize(x) for x in ilu}:
            linhas = [("Roteiro e arte", rot)]
        else:
            linhas = [(rotulo, nomes) for rotulo, nomes in (("Roteiro", rot), ("Arte", ilu)) if nomes]
        outros = [a for a in split(r.autor) if not any(mesma_pessoa(a, p) for p in rot + ilu)]
        return linhas + ([("Outros créditos", outros)] if outros else [])

    @staticmethod
    def de_pais(valor) -> str:
        """'Japão' -> 'do Japão'; 'França|Itália' -> 'da França e da Itália'."""
        contr = {"o": "do", "a": "da", "os": "dos", "as": "das"}
        partes = [f"{contr[ARTIGO_PAIS[p]]} {p}" if p in ARTIGO_PAIS else f"de {p}" for p in split(valor)]
        return " e ".join(partes)

    def ficha(self, r) -> str:
        orig = f" ({r.titulo_org})" if r.titulo_org and r.titulo_org != r.titulo else ""
        creds = "".join(f"  {rotulo}: {', '.join(nomes)}\n" for rotulo, nomes in self.creditos(r))
        return (f"{r.titulo}{orig}\n"
                f"  Tipo: {self.lista(r.tipo)} | País de origem: {self.lista(r.pais_origem)} | "
                f"Início: {r.ano_inicio} | Status: {r.status}\n"
                f"{creds}"
                f"  Volumes: {r.volumes} | Editora: {r.editora or '—'} | Público: {self.lista(r.demografia)}\n"
                f"  Gêneros: {self.lista(r.generos)}\n  Temas: {self.lista(r.temas)}")

    def filtrar(self, ent) -> pd.DataFrame:
        df = self.obras

        def pessoas(r):  # sem papel especificado, vale qualquer participação na obra
            cols = [ent.papel] if ent.papel else ["autor", "roteirista", "ilustrador"]
            return {p for c in cols for p in split(getattr(r, c))}

        pares = [("autor", lambda r, vs: any(a in pessoas(r) for a in vs)),
                 ("pais", lambda r, vs: any(p in split(r.pais_origem) for p in vs)),
                 ("genero", lambda r, vs: any(g in split(r.generos) for g in vs)),
                 ("tema", lambda r, vs: any(t in split(r.temas) for t in vs)),
                 ("tipo", lambda r, vs: any(t in split(r.tipo) for t in vs)),
                 ("publico", lambda r, vs: any(p in split(r.demografia) for p in vs)),
                 ("status", lambda r, vs: r.status in vs), ("editora", lambda r, vs: r.editora in vs)]
        for kind, fn in pares:
            if ent[kind]:
                df = df[pd.Series([fn(r, ent[kind]) for r in df.itertuples()], index=df.index, dtype=bool)]
        if ent.year_min is not None:
            df = df[df.ano_n >= ent.year_min]
        if ent.year_max is not None:
            df = df[df.ano_n <= ent.year_max]
        if ent.vol_min is not None:
            df = df[df.volumes_n >= ent.vol_min]
        if ent.vol_max is not None:
            df = df[df.volumes_n <= ent.vol_max]
        return df

    @staticmethod
    def _faixa_txt(lo, hi) -> str:
        if lo is not None and hi is not None:
            return f"{lo} a {hi}" if lo != hi else f"{lo}"
        return f"{lo} ou mais" if lo is not None else f"até {hi}"

    def descrever_filtros(self, ent) -> str:
        nomes = {"autor": ent.papel or "autor", "pais": "país", "genero": "gênero", "tema": "tema", "tipo": "tipo", "publico": "público",
                 "status": "status", "editora": "editora"}
        p = [f"{n}: {' ou '.join(ent[k])}" for k, n in nomes.items() if ent[k]]
        if ent.year_min is not None or ent.year_max is not None:
            p.append("ano: " + self._faixa_txt(ent.year_min, ent.year_max))
        if ent.vol_min is not None or ent.vol_max is not None:
            p.append("volumes: " + self._faixa_txt(ent.vol_min, ent.vol_max))
        return "; ".join(p)

    def dica_pessoa(self, ent) -> str:
        """Busca por papel veio vazia: diz em que papéis/obras a pessoa aparece de fato."""
        dicas = []
        for nome in ent["autor"]:
            linha = self.pessoas[self.pessoas.nome == nome]
            if linha.empty:
                continue
            d = linha.iloc[0]
            dicas.append(f"{nome} aparece na base como {' / '.join(d.papeis.split('|'))} em: {', '.join(d.obras.split('|')[:5])}.")
        return "\n".join(dicas)

    def resolver_obra(self, ent):
        if ent["obra"]:
            self.last_obra = ent["obra"][0]
            return ent["obra"]
        if self.last_obra and PRONOMES & set(ent.tokens):
            return [self.last_obra]
        return []

    def pedir_obra(self, ent) -> str:
        sug = self.extractor.suggest([t for t in ent.tokens])
        if sug:
            return "Não achei essa obra na base. Você quis dizer: " + ", ".join(sug) + "?"
        return (f"Não encontrei essa obra na minha base (tenho {len(self.obras)} obras cadastradas). "
                "Se quiser ver quais existem, peça 'liste todas as obras'.")

    def h_saudacao(self, ent, txt):
        return self.rng.choice(["Olá! Sou um bot de consulta e recomendação de mangás e HQs. Como posso ajudar?",
                                "Oi! Pergunte sobre uma obra ou peça uma recomendação.",
                                "E aí! Quer consultar alguma obra ou receber uma indicação?"])

    def h_despedida(self, ent, txt):
        return self.rng.choice(["Até mais! Boas leituras.", "Tchau! Volte quando quiser outra indicação.", "Até a próxima!"])

    def h_agradecimento(self, ent, txt):
        return self.rng.choice(["De nada! Quer mais alguma indicação?", "Por nada! Posso ajudar em algo mais?"])

    def h_ajuda(self, ent, txt):
        n_m, n_h = (self.obras.tipo == "Mangá").sum(), (self.obras.tipo == "HQ").sum()
        return (f"Tenho {len(self.obras)} obras na base ({n_m} mangás, {n_h} HQs). Posso:\n"
                "  - mostrar a ficha, a sinopse ou um detalhe (autor, volumes, editora...) de uma obra;\n"
                "  - buscar e contar obras por gênero, tema, autor/roteirista/ilustrador, país, editora, público, status, ano ou tamanho;\n"
                "  - recomendar obras parecidas com uma que você gosta ou a partir do que você procura.\n"
                "Exemplos:\n" + "\n".join(f"  > {e}" for e in EXEMPLOS))

    def h_sobre_bot(self, ent, txt):
        return ("Sou um chatbot acadêmico de consulta e recomendação de mangás e HQs. Não uso LLM: a intenção da sua "
                "frase é identificada por um modelo de machine learning (TF-IDF + Regressão Logística) treinado por "
                "mim, e as recomendações vêm de similaridade de cosseno sobre os dados da base.")

    def h_info_obra(self, ent, txt):
        obras = self.resolver_obra(ent)
        if not obras:
            if ent.has_filters():
                return self.h_buscar_obras(ent, txt)
            return self.pedir_obra(ent)
        return "\n\n".join(self.ficha(self.row(o)) for o in obras[:3])

    def h_sinopse_obra(self, ent, txt):
        obras = self.resolver_obra(ent)
        if not obras:
            return self.pedir_obra(ent)
        return "\n\n".join(f"{o}: {self.row(o).sinopse}" for o in obras[:3])

    def h_detalhe_obra(self, ent, txt):
        obras = self.resolver_obra(ent)
        if not obras:
            return self.pedir_obra(ent)
        toks = set(ent.tokens)
        if toks & NAO_TENHO:
            return "Essa informação (preço, nota ou popularidade) não está na minha base ainda."
        rot, arte = papeis_da_frase(ent.tokens, tem_contexto=True)
        flags = {"roteirista": rot, "ilustrador": arte}
        attrs = [a for a, keys in ATRIBUTOS.items() if (flags[a] if a in flags else toks & keys)]
        if "pais" not in attrs and ("de", "onde") in zip(ent.tokens, ent.tokens[1:]) and "comprar" not in toks:
            attrs.append("pais")  # "de onde é Berserk?"
        if "autor" in attrs and ({"roteirista", "ilustrador"} & set(attrs)):
            attrs.remove("autor")  # "quem criou e desenhou": o detalhe de papéis já cobre
        out = []
        for o in obras[:3]:
            r = self.row(o)
            if not attrs:
                out.append(self.ficha(r))
                continue
            frases = {
                "autor": f"{o} — " + "; ".join(f"{rot.lower()}: {', '.join(ns)}" for rot, ns in self.creditos(r)) + ".",
                "roteirista": (f"Roteiro de {o}: {self.lista(r.roteirista)}." if split(r.roteirista)
                               else f"O roteirista de {o} não está registrado na base."),
                "ilustrador": (f"Arte de {o}: {self.lista(r.ilustrador)}." if split(r.ilustrador)
                               else f"O ilustrador de {o} não está registrado na base."),
                "pais": (f"{o} é {self.de_pais(r.pais_origem)}." if split(r.pais_origem)
                         else f"O país de origem de {o} não está registrado na base."),
                "ano": f"{o} começou em {r.ano_inicio}.",
                "volumes": f"{o} tem {r.volumes} volume(s) na base ({r.status.lower()}).",
                "editora": f"A editora registrada para {o} é {r.editora or 'desconhecida'}.",
                "status": f"{o} está: {r.status.lower()}.",
                "generos": f"Gêneros de {o}: {self.lista(r.generos)}.",
                "temas": f"Temas de {o}: {self.lista(r.temas)}.",
                "publico": f"Público de {o}: {self.lista(r.demografia) if split(r.demografia) else 'não informado'}.",
                "tipo": f"Tipo de {o}: {self.lista(r.tipo)}.",
            }
            out.append("\n".join(frases[a] for a in attrs))
        return "\n".join(out)

    def busca_texto(self, ent, silencioso=False):
        """Sem filtros reconhecidos: procura palavras desconhecidas (ex.: 'vingança') nas sinopses e temas."""
        stop = {normalize(w) for w in STOPWORDS} | EXTRA_STOP
        palavras = [t for t in ent.tokens if len(t) >= 5 and t not in self.vocab and t not in stop and not t.isdigit()]
        if not palavras:
            return None
        hits = [r for r in self.obras.itertuples()
                if any(p[:5] in normalize(r.sinopse + " " + r.temas) for p in palavras)]
        if not hits:
            return None if silencioso else f"Não achei nenhuma obra que mencione '{palavras[0]}' na sinopse ou nos temas."
        return (f"{len(hits)} obra(s) cuja sinopse ou temas mencionam '{palavras[0]}':\n"
                + "\n".join("  - " + self.linha(r) for r in hits[:15]))

    def h_buscar_obras(self, ent, txt):
        if not ent.has_filters():
            texto = self.busca_texto(ent)
            if texto:
                return texto
        df = self.filtrar(ent)
        desc = self.descrever_filtros(ent)
        if df.empty:
            dica = self.dica_pessoa(ent) if ent.papel else ""
            return (f"Não encontrei obras com esses filtros ({desc}). Tente menos filtros."
                    + (f"\n{dica}" if dica else ""))
        cab = f"{len(df)} obra(s)" + (f" [{desc}]" if desc else " na base") + ":"
        return cab + "\n" + "\n".join("  - " + self.linha(r) for r in df.sort_values("titulo").head(15).itertuples()) + \
            (f"\n  ... e mais {len(df) - 15}." if len(df) > 15 else "")

    def h_contar_obras(self, ent, txt):
        df = self.filtrar(ent)
        desc = self.descrever_filtros(ent)
        return f"Tenho {len(df)} obra(s)" + (f" com esses filtros ({desc})." if desc else " na base.")

    def so_filtros(self, ent):
        """Cópia de ent só com os critérios DUROS (o que exclui obras); gênero/tema/público ficam para a pontuação."""
        duros = {k: ent[k] for k in ("autor", "pais", "tipo", "status", "editora")}
        return replace(ent, found={**{k: [] for k in ent.found}, **duros})

    GRUPOS_DUROS = ("status", "país", "formato", "autor", "editora", "volumes", "ano")

    def sem_filtro(self, ent, nome):
        """Cópia de ent sem UM grupo de filtros duros (para relaxar o pedido)."""
        campo = {"status": "status", "país": "pais", "formato": "tipo", "autor": "autor", "editora": "editora"}.get(nome)
        if campo:
            return replace(ent, found={**ent.found, campo: []})
        if nome == "volumes":
            return replace(ent, vol_min=None, vol_max=None)
        return replace(ent, year_min=None, year_max=None)

    def rotulo_filtro(self, ent, nome) -> str:
        """'volumes: 101 ou mais', 'status: Finalizado'..."""
        so = self.descrever_filtros(ent)
        resto = self.descrever_filtros(self.sem_filtro(ent, nome))
        partes = [p for p in so.split("; ") if p not in resto.split("; ")]
        return "; ".join(partes) or nome

    def relaxacoes(self, ent) -> list:
        out = []
        for nome in self.GRUPOS_DUROS:
            e2 = self.sem_filtro(ent, nome)
            if self.descrever_filtros(e2) == self.descrever_filtros(ent):
                continue  # esse filtro não estava ativo
            n = len(self.filtrar(self.so_filtros(e2)))
            if n:
                out.append((n, nome, e2))
        return out

    def diagnosticar_vazio(self, ent) -> str:
        achados = sorted(self.relaxacoes(ent), key=lambda x: -x[0])[:3]
        msg = "Não encontrei nenhuma obra com esses critérios."
        if achados:
            opcoes = [self.rotulo_filtro(ent, nome) for _, nome, _ in achados]
            msg += " Se você abrir mão de " + " ou de ".join(opcoes) + ", consigo indicar algumas."
        return msg

    def formatar_rec(self, n, rec, com_sinopse=False) -> str:
        r = self.rec.obras.iloc[rec.idx]
        razoes = list(rec.razoes)
        if rec.ref and rec.ref != self.ref_unica:
            razoes.insert(0, f"parecida com {rec.ref}")
        txt = f"  {n}. {self.linha(r)}\n     Por quê: " + "; ".join(razoes or ["perfil geral próximo"])
        if rec.faltas:
            txt += "\n     Não tem: " + ", ".join(rec.faltas)
        if com_sinopse:
            sin = r.sinopse if len(r.sinopse) <= 170 else r.sinopse[:167].rsplit(" ", 1)[0] + "..."
            txt += f"\n     {sin}"
        return txt

    def h_recomendar_similar(self, ent, txt):
        obras = self.resolver_obra(ent)
        if not obras:
            return self.pedir_obra(ent)
        refs = obras[:3]
        cand = None
        if ent.has_filters():  # "parecido com Berserk, mas finalizado / curto / do Japão..."
            df = self.filtrar(ent)
            if df.empty:
                return self.diagnosticar_vazio(ent)
            cand = [int(i) for i in df.index]
        recs = self.rec.similares(refs, k=3, candidatos=cand)
        if not recs:
            return f"Não achei nada parecido com {' / '.join(refs)} na base."
        self.ref_unica = refs[0] if len(refs) == 1 else None
        if ent.has_filters():
            for rec in recs:
                rec.razoes += self.rec.razoes_filtros(ent, rec.idx)
        nomes = " e ".join(refs)
        cab = f"Se você gostou de {nomes}, veja estas indicações:\n"
        self.last_obra = self.rec.obras.iloc[recs[0].idx].titulo
        self.estruturado = {"tipo": "similar", "cab": cab.strip(), "recs": recs, "refs": refs}
        return cab + "\n".join(self.formatar_rec(i, rec) for i, rec in enumerate(recs, 1))

    def h_recomendar_preferencia(self, ent, txt):
        ignorar = self.vocab | {t for t in ent.tokens if t in PRONOMES}
        duro = self.so_filtros(ent)
        cand = self.filtrar(duro)
        relaxado = None  # (nome do filtro removido, rótulo, n de obras)
        original = ent
        if cand.empty and duro.has_filters():
            # nenhuma obra passa em TODOS os filtros: relaxa o filtro que deixa o melhor resultado
            melhor = None
            for n, nome, e2 in self.relaxacoes(ent):
                idx2 = [int(i) for i in self.filtrar(self.so_filtros(e2)).index]
                r2, m2 = self.rec.preferencias(e2, ignorar=ignorar, k=1, candidatos=idx2)
                chave = (r2[0].cobertura, r2[0].score, -n) if r2 else (-1, 0, 0)
                if melhor is None or chave > melhor[0]:
                    melhor = (chave, nome, e2, n)
            if melhor is None:
                return self.diagnosticar_vazio(duro)
            _, nome, ent, n = melhor
            relaxado = (nome, self.rotulo_filtro(original, nome), n)
            duro = self.so_filtros(ent)
            cand = self.filtrar(duro)
        idx = [int(i) for i in cand.index]
        self.rng.shuffle(idx)  # empates variam de uma conversa para outra
        recs, meta = self.rec.preferencias(ent, ignorar=ignorar, k=3, candidatos=idx)
        if meta["vazio"]:
            return ("Me diga o que você curte: um gênero, tema, clima (sombrio, leve, épico...), público, status ou tamanho. "
                    "Ou peça 'me surpreenda'.")
        if not recs:
            return "Não encontrei nada que combine com esse pedido na base. Tente menos critérios."
        self.ref_unica = None
        cab = "Estas são as minhas indicações:\n"
        if relaxado:
            nome, rotulo, n = relaxado
            for rec in recs:
                rec.faltas.append(rotulo)
            cab = f"Não encontrei nada com {rotulo}, mas estas são as que mais combinam com o resto do seu pedido:\n"
        elif meta["parcial"]:
            cab = "Nenhuma obra reúne tudo isso, mas estas são as que mais se aproximam do seu pedido:\n"
        self.last_obra = self.rec.obras.iloc[recs[0].idx].titulo
        self.estruturado = {"tipo": "preferencia", "cab": cab.strip(), "recs": recs, "refs": []}
        return cab + "\n".join(self.formatar_rec(i, rec, com_sinopse=True) for i, rec in enumerate(recs, 1))

    def h_surpresa(self, ent, txt):
        r = self.obras.sample(1, random_state=self.rng.randint(0, 10**6)).iloc[0]
        self.last_obra = r.titulo
        return f"Que tal esta?\n{self.ficha(r)}\n\n{r.sinopse}"

    def h_fora(self, ent, txt):
        return ("Isso foge do que eu sei: só falo de mangás e HQs da minha base "
                f"({len(self.obras)} obras). Se você perguntou de uma obra específica, talvez ela ainda não esteja "
                "cadastrada. Digite 'ajuda' para ver o que posso fazer.")

    def reply(self, text: str):
        self.estruturado = None
        ent = self.extractor.extract(text)
        if not ent.tokens:
            return "Pode digitar sua pergunta?", {}
        proba = self.model.predict_proba([ent.masked])[0]
        i = int(proba.argmax())
        intent, conf = str(self.model.classes_[i]), float(proba[i])
        # texto sem nenhuma palavra conhecida e sem entidade (ex.: "blablabla") não vira intenção nenhuma
        if not any(t in self.vocab or t.startswith("x") for t in ent.masked.split()):
            intent, conf = "fora_de_escopo", 1.0
        debug = {"mascarada": ent.masked, "intencao": intent, "confianca": round(conf, 2), "entidades": ent.summary()}
        if intent == "fora_de_escopo" or conf < self.threshold:
            if ent["obra"]:  # citou uma obra, mas a intenção ficou vaga
                self.last_obra = ent["obra"][0]
                if any(t.startswith(("recomend", "indic", "sugir", "parecid", "similar", "gost")) for t in ent.tokens):
                    return self.h_recomendar_similar(ent, text), debug
                return self.ficha(self.row(ent["obra"][0])), debug
            if intent != "fora_de_escopo":  # confiança baixa: plano B = busca por palavra nas sinopses
                achou = self.busca_texto(ent, silencioso=True)
                if achou:
                    return achou, debug
            return self.h_fora(ent, text), debug
        handler = getattr(self, "h_" + intent)
        return handler(ent, text), debug
