"""Recomendador: combina atributos da base com similaridade de texto (TF-IDF) e SEMPRE explica o resultado.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .dados import pessoa_generica, split
from .vocabulario import ATRIBUTOS, EXTRA_STOP, HUMOR, STOPWORDS, normalize, slug

STOP_N = {normalize(w) for w in STOPWORDS} | EXTRA_STOP
STOP_N |= {w for ws in ATRIBUTOS.values() for w in ws}  # "volumes", "editora", "ano"... descrevem o pedido, não o conteúdo
# palavras de enchimento de sinopse: não servem como "termo em comum"
ENCHIMENTO = {"contra", "pelo", "pela", "pelos", "pelas", "busca", "descobre", "durante", "enquanto", "porem",
              "atraves", "onde", "junto", "apos", "desde", "cada", "outros", "outras", "todos", "todas", "inicia"}

ALPHA = 0.45  # peso do texto (TF-IDF) na similaridade entre obras
PESOS_SIM = {"generos": 0.30, "temas": 0.20, "publico": 0.12, "tipo": 0.08, "pais": 0.05, "autor": 0.10,
             "tamanho": 0.05, "epoca": 0.05, "status": 0.05}  # soma 1.0
PESO_COBERTURA = 0.65
PESO_DESEJO = {"gênero": 3.0, "tema": 2.0, "público": 2.0, "clima": 1.5}
ROTULO_DESEJO = {"gênero": "gênero pedido", "tema": "tema pedido", "público": "público pedido"}


@dataclass
class Rec:
    idx: int
    score: float
    razoes: list = field(default_factory=list)
    faltas: list = field(default_factory=list)
    atendidos: int = 0
    total: int = 0
    cobertura: float = 1.0
    ref: str | None = None  # obra de referência mais próxima (recomendação por semelhança)


def _num(x):
    try:
        v = float(x)
        return None if np.isnan(v) else v
    except (TypeError, ValueError):
        return None


def _faixa(lo, hi) -> str:
    if lo is not None and hi is not None:
        return f"entre {lo} e {hi}" if lo != hi else f"{lo}"
    return f"{lo} ou mais" if lo is not None else f"até {hi}"


def _porte(v):
    return None if v is None else 0 if v <= 10 else 1 if v < 30 else 2


class Recommender:
    def __init__(self, obras: pd.DataFrame):
        self.obras = obras.reset_index(drop=True)
        docs = [self._doc(r) for r in self.obras.itertuples()]
        self.vec = TfidfVectorizer(token_pattern=r"\S+", sublinear_tf=True)
        self.X = self.vec.fit_transform(docs)
        self.names = self.vec.get_feature_names_out()
        self.is_text = np.array(["_" not in f for f in self.names])  # palavras da sinopse (sem prefixo c_/d_/tp_)
        self.forma = {}  # palavra normalizada -> forma original (para mostrar "vingança" e não "vinganca")
        self.info = [self._info(r) for r in self.obras.itertuples()]

    @staticmethod
    def _doc(r) -> str:
        cats = [f"c_{slug(x)}" for x in split(r.generos) + split(r.temas)]
        demo = [f"d_{slug(d)}" for d in split(r.demografia)] * 2
        texto = [t for t in normalize(r.sinopse).split() if t not in STOPWORDS and len(t) > 2]
        return " ".join(cats * 3 + demo + [f"tp_{slug(t)}" for t in split(r.tipo)] + texto)

    def _info(self, r) -> dict:
        rot = lambda v: {slug(x): x for x in split(v)}
        for w in str(r.sinopse).lower().replace("\n", " ").split():
            w = w.strip(".,;:!?()\"'“”")
            self.forma.setdefault(normalize(w), w)
        pessoas = [a for a in split(r.autor) + split(r.roteirista) + split(r.ilustrador) if not pessoa_generica(a)]
        vol = _num(r.volumes)
        return {
            "generos": rot(r.generos), "temas": rot(r.temas), "publico": rot(r.demografia), "tipo": rot(r.tipo),
            "pais": rot(r.pais_origem), "autor": {normalize(a): a for a in pessoas},
            "vol": vol, "ano": _num(r.ano_inicio), "porte": _porte(vol), "status": r.status,
            "stems": {t[:5] for t in normalize(f"{r.sinopse} {r.temas}").split() if len(t) >= 5 and t not in STOP_N},
        }

    def idx(self, titulo: str) -> int:
        return int(self.obras.index[self.obras.titulo == titulo][0])

    @staticmethod
    def _jaccard(a: dict, b: dict) -> float:
        u = set(a) | set(b)
        return len(set(a) & set(b)) / len(u) if u else 0.0

    def _sim_atributos(self, a: dict, b: dict) -> float:
        comp = {c: self._jaccard(a[c], b[c]) for c in ("generos", "temas", "publico", "tipo", "pais")}
        comp["autor"] = 1.0 if set(a["autor"]) & set(b["autor"]) else 0.0
        comp["tamanho"] = (0.0 if a["porte"] is None or b["porte"] is None
                           else 1.0 if a["porte"] == b["porte"] else 0.5 if abs(a["porte"] - b["porte"]) == 1 else 0.0)
        comp["epoca"] = 0.0 if a["ano"] is None or b["ano"] is None else max(0.0, 1 - abs(a["ano"] - b["ano"]) / 20)
        comp["status"] = 1.0 if a["status"] == b["status"] else 0.0
        return sum(PESOS_SIM[c] * v for c, v in comp.items())

    def _palavras_comuns(self, i, j, n=3) -> list[str]:
        prod = self.X[i].multiply(self.X[j]).tocoo()
        pares = sorted(((v, self.names[c]) for c, v in zip(prod.col, prod.data) if self.is_text[c] and len(self.names[c]) >= 5 and self.names[c] not in ENCHIMENTO),
                       reverse=True)
        return [self.forma.get(w, w) for _, w in pares[:n]]

    def _razoes_sim(self, i, j) -> list[str]:
        a, b = self.info[i], self.info[j]
        comuns = lambda campo: [a[campo][k] for k in a[campo] if k in b[campo]]
        out = []
        if g := comuns("generos"):
            out.append("gêneros em comum: " + ", ".join(g))
        if t := comuns("temas"):
            out.append("temas em comum: " + ", ".join(t))
        if p := comuns("publico"):
            out.append(f"mesmo público ({', '.join(p)})")
        if f := comuns("tipo"):
            out.append(f"mesmo formato ({', '.join(f)})")
        if eq := [a["autor"][k] for k in a["autor"] if k in b["autor"]]:
            out.append("mesma equipe criativa: " + ", ".join(eq))
        if o := comuns("pais"):
            out.append(f"mesma origem ({', '.join(o)})")
        if a["porte"] is not None and a["porte"] == b["porte"]:
            out.append(f"tamanho parecido ({int(a['vol'])} e {int(b['vol'])} volumes)")
        if a["ano"] is not None and b["ano"] is not None and abs(a["ano"] - b["ano"]) <= 5:
            out.append(f"mesma época (início em {int(a['ano'])} e {int(b['ano'])})")
        if a["status"] == b["status"] and a["status"]:
            out.append(f"mesmo status ({a['status']})")
        if w := self._palavras_comuns(i, j):
            out.append("sinopses com termos em comum: " + ", ".join(w))
        return out or ["sinopses com vocabulário parecido"]

    def similares(self, titulos, k=3, candidatos=None) -> list[Rec]:
        refs = [self.idx(t) for t in dict.fromkeys(titulos)]
        cos = [cosine_similarity(self.X[r], self.X)[0] for r in refs]
        cand = [int(i) for i in (candidatos if candidatos is not None else range(len(self.obras))) if i not in refs]
        pontos = []
        for c in cand:
            por_ref = [ALPHA * cos[n][c] + (1 - ALPHA) * self._sim_atributos(self.info[r], self.info[c])
                       for n, r in enumerate(refs)]
            pontos.append((float(np.mean(por_ref)), c, refs[int(np.argmax(por_ref))]))
        pontos.sort(key=lambda p: -p[0])
        return [Rec(idx=c, score=s, razoes=self._razoes_sim(ref, c), ref=self.obras.at[ref, "titulo"])
                for s, c, ref in pontos[:k] if s > 0]

    def similar(self, titulo: str, k=3) -> list[Rec]:  # atalho de compatibilidade
        return self.similares([titulo], k)

    def query_tokens(self, ent, tokens, ignorar=frozenset()) -> list[str]:
        q = []
        for g in ent["genero"] + ent["tema"]:
            q += [f"c_{slug(g)}"] * 3
        q += [f"d_{slug(d)}" for d in ent["publico"]] * 2
        q += [f"tp_{slug(t)}" for t in ent["tipo"]]
        for w in tokens:
            for cat in HUMOR.get(w, []):
                q += [f"c_{cat}"] * 2
        q += [w for w, _ in self._livres(ent, ignorar)]
        return q

    def _livres(self, ent, ignorar) -> list[tuple[str, str]]:
        ja = self._palavras_entidade(ent)
        out = []
        for w in ent.tokens:
            if len(w) >= 5 and not w.isdigit() and w not in STOP_N and w not in ignorar and w not in ja \
                    and w not in HUMOR and (w, w[:5]) not in out:
                out.append((w, w[:5]))
        return out

    @staticmethod
    def _palavras_entidade(ent) -> set:
        return {w for vals in ent.found.values() for v in vals for w in normalize(v).split()}

    def _desejos(self, ent) -> list[dict]:
        des = []
        ja = self._palavras_entidade(ent)

        def membro(campo_info, chave):
            return lambda info: (1.0, [info[campo_info][chave]]) if chave in info[campo_info] else (0.0, [])
        for g in ent["genero"]:
            des.append({"campo": "gênero", "rotulo": g, "peso": PESO_DESEJO["gênero"], "avalia": membro("generos", slug(g))})
        for t in ent["tema"]:
            des.append({"campo": "tema", "rotulo": t, "peso": PESO_DESEJO["tema"], "avalia": membro("temas", slug(t))})
        for p in ent["publico"]:
            des.append({"campo": "público", "rotulo": p, "peso": PESO_DESEJO["público"], "avalia": membro("publico", slug(p))})
        vistos = set()
        for w in ent.tokens:
            cats = tuple(HUMOR.get(w, ()))
            if not cats or cats in vistos or w in ja:  # 'medieval' já virou tema: não conta duas vezes
                continue
            vistos.add(cats)

            def clima(info, cats=cats):
                ach = list(dict.fromkeys(d[c] for c in cats for d in (info["generos"], info["temas"]) if c in d))
                return min(1.0, len(ach) / 2), ach
            des.append({"campo": f"clima '{w}'", "rotulo": "", "peso": PESO_DESEJO["clima"], "avalia": clima})
        return des

    def razoes_filtros(self, ent, i) -> list[str]:
        info, r = self.info[i], self.obras.iloc[i]
        out = []
        if ent["status"]:
            out.append(f"status: {r.status}")
        if (ent.vol_min is not None or ent.vol_max is not None) and info["vol"] is not None:
            out.append(f"{int(info['vol'])} volume(s) (pedido: {_faixa(ent.vol_min, ent.vol_max)})")
        if (ent.year_min is not None or ent.year_max is not None) and info["ano"] is not None:
            out.append(f"início em {int(info['ano'])} (pedido: {_faixa(ent.year_min, ent.year_max)})")
        if ent["pais"]:
            out.append("origem: " + ", ".join(split(r.pais_origem)))
        if ent["tipo"]:
            out.append("formato: " + ", ".join(split(r.tipo)))
        if ent["editora"]:
            out.append(f"editora: {r.editora}")
        for nome in ent["autor"]:
            papeis = [rot for rot, col in (("roteiro", "roteirista"), ("arte", "ilustrador")) if nome in split(r[col])]
            out.append(f"{nome} ({' e '.join(papeis) or 'autoria'})")
        return out

    def preferencias(self, ent, ignorar=frozenset(), k=3, candidatos=None):
        des = self._desejos(ent)
        livres = self._livres(ent, ignorar)
        cand = [int(i) for i in (candidatos if candidatos is not None else range(len(self.obras)))]
        meta = {"pedido": [f"{d['campo']} {d['rotulo']}".strip() for d in des] + [w for w, _ in livres],
                "vazio": not (des or livres or ent.has_filters()), "parcial": False}
        if meta["vazio"] or not cand:
            return [], meta
        q = self.query_tokens(ent, ent.tokens, ignorar)
        if q:
            cos = cosine_similarity(self.vec.transform([" ".join(q)]), self.X[cand])[0]
            cosn = cos / cos.max() if cos.max() > 0 else cos
        else:
            cosn = np.zeros(len(cand))
        peso_total = sum(d["peso"] for d in des)
        recs = []
        for pos, i in enumerate(cand):
            info = self.info[i]
            ganho, ok, por_campo, faltas, extras = 0.0, 0, {}, [], []
            for d in des:
                frac, ach = d["avalia"](info)
                ganho += d["peso"] * frac
                if frac >= 0.5:
                    ok += 1
                else:
                    faltas.append(f"{d['campo']} {d['rotulo']}".strip())
                if ach and d["campo"].startswith("clima"):
                    extras.append(f"{d['campo']} (tem {', '.join(ach)})")
                elif ach:
                    por_campo.setdefault(d["campo"], []).extend(ach)
            cob = ganho / peso_total if des else 1.0
            if des and cob == 0:
                continue
            achadas = [w for w, st in livres if st in info["stems"]]
            bonus = 0.1 * len(achadas) / len(livres) if livres else 0.0
            score = (PESO_COBERTURA * cob + (1 - PESO_COBERTURA) * cosn[pos] if des else cosn[pos]) + bonus
            razoes = [f"{ROTULO_DESEJO[c]}: {', '.join(v)}" for c, v in por_campo.items()] + extras
            razoes += self.razoes_filtros(ent, i)
            if achadas:
                razoes.append("a sinopse menciona: " + ", ".join(self.forma.get(w, w) for w in achadas))
            recs.append(Rec(idx=i, score=float(score), razoes=razoes, faltas=faltas, atendidos=ok, total=len(des),
                            cobertura=float(cob)))
        recs.sort(key=lambda r: -r.score) 
        recs = recs[:k]
        meta["parcial"] = bool(des and recs and recs[0].cobertura < 0.999)
        return recs, meta
