"""Leitura, limpeza e validação da planilha (data/Base_Dados.csv).
"""
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz, process

from .vocabulario import GENERO_SIN, PAIS_SIN, PUBLICO_SIN, STATUS_SIN, TIPO_SIN, normalize

BASE = Path(__file__).resolve().parent.parent  # raiz do projeto (data/ e models/ ficam aqui)

REQUIRED = ["id", "titulo", "titulo_org", "tipo", "autor", "roteirista", "ilustrador", "pais_origem", "ano_inicio",
            "status", "volumes", "generos", "temas", "demografia", "sinopse"]


CSV = BASE / "data" / "Base_Dados.csv"


def read_any_csv(path: Path) -> pd.DataFrame:
    for sep in (";", ",", "\t"):
        df = pd.read_csv(path, sep=sep, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        if df.shape[1] > 3:
            return df
    raise SystemExit("Não consegui separar as colunas. Salve o CSV com delimitador ';' (UTF-8).")


def split_list(value: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"[,;|]", value or "") if p.strip()]
    return list(dict.fromkeys(parts))


def canon_map(tabela: dict) -> dict:
    """{'terror': 'Horror', 'horror': 'Horror', ...}: apelido normalizado -> nome padrão."""
    return {normalize(a): canon for canon, aliases in tabela.items() for a in [canon, *aliases]}


GENERO_MAP = canon_map(GENERO_SIN)


def canon_genre(g: str, warnings: list, title: str) -> str:
    key = normalize(g)
    if key in GENERO_MAP:
        canon = GENERO_MAP[key]
        if normalize(canon) != key:
            warnings.append(f"[{title}] gênero '{g}' padronizado para '{canon}'")
        return canon
    best = process.extractOne(key, list(GENERO_MAP), scorer=fuzz.ratio, score_cutoff=85)
    if best:
        warnings.append(f"[{title}] gênero '{g}' corrigido para '{GENERO_MAP[best[0]]}'")
        return GENERO_MAP[best[0]]
    warnings.append(f"[{title}] gênero '{g}' NÃO está no vocabulário (mantido; adicione em GENERO_SIN se quiser sinônimos)")
    return g


def pessoa_generica(nome: str) -> bool:
    n = normalize(nome)
    return n.startswith(("varios", "varias", "diversos", "diversas")) or " varia " in f" {n} "


def mesma_pessoa(a: str, b: str) -> bool:
    na, nb = normalize(a), normalize(b)
    if na == nb:
        return True
    ta, tb = set(na.split()), set(nb.split())
    menor, maior = (ta, tb) if len(ta) <= len(tb) else (tb, ta)
    if menor and menor <= maior and len(" ".join(menor)) >= 5:
        return True
    return fuzz.ratio(na, nb) >= 88


def alinhar_pessoas(df: pd.DataFrame, warnings: list):
    for i in df.index:
        titulo = df.at[i, "titulo"]
        aut = split_list(df.at[i, "autor"].replace("|", ","))
        papeis = [p for c in ("roteirista", "ilustrador") for p in df.at[i, c].split("|") if p and not pessoa_generica(p)]
        novo = []
        for a in aut:
            par = None if (a in papeis or pessoa_generica(a)) else next((p for p in papeis if mesma_pessoa(a, p)), None)
            if par:
                warnings.append(f"[{titulo}] autor '{a}' padronizado para '{par}' (grafia de roteirista/ilustrador)")
            novo.append(par or a)
        for p in papeis:
            if not any(mesma_pessoa(p, a) for a in novo):
                warnings.append(f"[{titulo}] '{p}' consta em roteirista/ilustrador mas não em autor (acrescentado)")
                novo.append(p)
        df.at[i, "autor"] = "|".join(dict.fromkeys(novo))


PESSOA_COLS = ("autor", "roteirista", "ilustrador")


def unificar_pessoas(df: pd.DataFrame, warnings: list):
    freq = defaultdict(int)
    for c in PESSOA_COLS:
        for v in df[c]:
            for n in v.split("|"):
                if n and not pessoa_generica(n):
                    freq[n] += 1
    nomes = sorted(freq)
    pai = {n: n for n in nomes}

    def raiz(n):
        while pai[n] != n:
            pai[n] = pai[pai[n]]
            n = pai[n]
        return n
    for i, a in enumerate(nomes):
        for b in nomes[i + 1:]:
            if mesma_pessoa(a, b):
                pai[raiz(a)] = raiz(b)
    grupos = defaultdict(list)
    for n in nomes:
        grupos[raiz(n)].append(n)
    canon = {}
    for membros in grupos.values():
        melhor = max(membros, key=lambda n: (freq[n], len(n), n))
        for n in membros:
            if n != melhor:
                canon[n] = melhor
                warnings.append(f"nome '{n}' ({freq[n]}x) padronizado para '{melhor}' em toda a base (mesma pessoa?)")
    if canon:
        for c in PESSOA_COLS:
            df[c] = ["|".join(dict.fromkeys(canon.get(n, n) for n in v.split("|") if n)) for v in df[c]]


def tabela_pessoas(df: pd.DataFrame) -> pd.DataFrame:
    linhas = defaultdict(lambda: {"papeis": set(), "obras": []})
    for r in df.itertuples():
        for papel in PESSOA_COLS:
            for n in str(getattr(r, papel)).split("|"):
                if n and not pessoa_generica(n):
                    linhas[n]["papeis"].add(papel)
                    if r.titulo not in linhas[n]["obras"]:
                        linhas[n]["obras"].append(r.titulo)
    return pd.DataFrame([{"nome": n, "papeis": "|".join(p for p in PESSOA_COLS if p in d["papeis"]),
                          "n_obras": len(d["obras"]), "obras": "|".join(d["obras"])}
                         for n, d in sorted(linhas.items())], columns=["nome", "papeis", "n_obras", "obras"])


def carregar_obras(verificar=False):
    df = read_any_csv(CSV)
    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise SystemExit(f"Colunas ausentes na planilha: {missing}")
    for c in df.columns:
        df[c] = df[c].str.strip()

    warnings = []
    # tipo e demografia podem ter vários valores ("HQ, Graphic Novel"), como generos
    m_tipo, m_pub, m_status = canon_map(TIPO_SIN), canon_map(PUBLICO_SIN), canon_map(STATUS_SIN)
    padroniza = lambda v, mapa: "|".join(dict.fromkeys(mapa.get(normalize(x), x) for x in split_list(v)))
    df["tipo"] = [padroniza(v, m_tipo) for v in df["tipo"]]
    df["demografia"] = [padroniza(v, m_pub) for v in df["demografia"]]
    df["status"] = [m_status.get(normalize(x), x) for x in df["status"]]
    for col in ("ano_inicio", "volumes"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    if "apelidos" not in df.columns:
        df["apelidos"] = ""
    if "editora" not in df.columns:
        df["editora"] = ""

    df["generos"] = [
        "|".join(canon_genre(g, warnings, t) for g in split_list(v)) for v, t in zip(df["generos"], df["titulo"])
    ]
    m_pais = canon_map(PAIS_SIN)
    paises = []
    for v, t in zip(df["pais_origem"], df["titulo"]):
        vals = []
        for x in split_list(v):
            if normalize(x) in m_pais:
                vals.append(m_pais[normalize(x)])
            else:
                warnings.append(f"[{t}] país '{x}' NÃO está em PAIS_SIN (mantido; adicione lá se quiser sinônimos)")
                vals.append(x)
        paises.append("|".join(dict.fromkeys(vals)))
    df["pais_origem"] = paises
    df["roteirista"] = ["|".join(split_list(v)) for v in df["roteirista"]]
    df["ilustrador"] = ["|".join(split_list(v)) for v in df["ilustrador"]]
    df["temas"] = ["|".join(split_list(v)) for v in df["temas"]]
    df["autor"] = ["|".join(split_list(v)) for v in df["autor"]]
    alinhar_pessoas(df, warnings)
    unificar_pessoas(df, warnings)
    df["apelidos"] = ["|".join(split_list(v)) for v in df["apelidos"]]

    for r in df.itertuples():
        for campo in ("sinopse", "demografia", "editora", "temas", "autor", "roteirista", "ilustrador", "pais_origem"):
            if not getattr(r, campo):
                warnings.append(f"[{r.titulo}] campo '{campo}' está vazio")
        if len(r.sinopse) < 150:
            warnings.append(f"[{r.titulo}] sinopse curta ({len(r.sinopse)} caracteres): a recomendação fica mais fraca")
        if pd.isna(r.volumes) or pd.isna(r.ano_inicio):
            warnings.append(f"[{r.titulo}] volumes ou ano_inicio inválido")
        if r.status not in ("Finalizado", "Em andamento", "Hiato"):
            warnings.append(f"[{r.titulo}] status desconhecido: '{r.status}'")
    for t in df["titulo"][df["titulo"].duplicated()]:
        warnings.append(f"título duplicado: {t}")
    if verificar:
        temas = sorted({t for v in df["temas"] for t in v.split("|") if t})
        for i, a in enumerate(temas):
            for b in temas[i + 1:]:
                if fuzz.ratio(normalize(a), normalize(b)) >= 88:
                    warnings.append(f"temas muito parecidos: '{a}' e '{b}' (typo?)")
        if len(df) < 100:
            warnings.append(f"base com {len(df)} obras")
    for c in ("ano_inicio", "volumes"):
        df[c] = df[c].astype(str).replace("<NA>", "")
    return df, warnings


def split(v) -> list[str]:
    return [x for x in str(v).split("|") if x and x != "nan"]
