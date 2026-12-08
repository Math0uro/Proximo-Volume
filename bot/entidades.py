"""Extração de entidades: acha obras, pessoas, países, gêneros etc. numa frase e gera o texto mascarado
"""
import re
from collections import defaultdict
from dataclasses import dataclass, field

import pandas as pd
from rapidfuzz import fuzz, process

from .dados import pessoa_generica, split
from .vocabulario import (CONTEXTO_IDIOMA, CURTO, GENERO_SIN, LINGUAS, LONGO, PAIS_SIN, PUBLICO_SIN, STATUS_SIN,
                         TEMA_SIN, TIPO_SIN, normalize, papeis_da_frase)

KINDS = ["obra", "autor", "editora", "pais", "genero", "tema", "tipo", "publico", "status"]
MASK = {k: "x" + k for k in KINDS}
MAX_GRAM = 6


@dataclass
class Entities:
    found: dict = field(default_factory=lambda: {k: [] for k in KINDS})
    year_min: int | None = None
    year_max: int | None = None
    vol_min: int | None = None
    vol_max: int | None = None
    papel: str | None = None  # "roteirista" / "ilustrador" quando a frase especifica o papel da pessoa citada
    tokens: list = field(default_factory=list)
    masked: str = ""

    def __getitem__(self, kind):
        return self.found[kind]

    def has_filters(self) -> bool:
        return (any(self.found[k] for k in KINDS if k != "obra")
                or any(v is not None for v in (self.year_min, self.year_max, self.vol_min, self.vol_max)))

    def summary(self) -> dict:
        d = {k: v for k, v in self.found.items() if v}
        for name in ("year_min", "year_max", "vol_min", "vol_max", "papel"):
            if getattr(self, name) is not None:
                d[name] = getattr(self, name)
        return d


OPS = [
    ("ge", ["pelo menos", "no minimo", "a partir de", "desde", "maior ou igual a"]),
    ("gt", ["mais de", "acima de", "depois de", "apos", "maior que", "mais que"]),
    ("le", ["no maximo", "ate", "menor ou igual a"]),
    ("lt", ["menos de", "abaixo de", "antes de", "menor que", "menos que"]),
]


def _range(op, n):
    return {"ge": (n, None), "gt": (n + 1, None), "le": (None, n), "lt": (None, n - 1)}.get(op, (n, n))


class EntityExtractor:
    def __init__(self, obras: pd.DataFrame, vocab=()):
        self.vocab = set(vocab)  # palavras "de conversa": nunca viram fuzzy-match de títulos
        self.table: dict[str, list] = {}
        self.surface = {k: [] for k in KINDS}  # formas de escrever cada entidade (usadas no treino)
        self._build(obras)
        self.fuzzy_keys = [k for k in self.table if len(k) >= 6]
        self.title_keys = [k for k, hits in self.table.items() if any(h[0] == "obra" for h in hits)]

    @staticmethod
    def _alias_pessoa(nome):
        """'Sho Fumimura (Buronson)' -> ['Sho Fumimura (Buronson)', 'Sho Fumimura', 'Buronson']."""
        base = re.sub(r"\s*\(.*?\)", "", nome).strip()
        return [nome, *([base] if base and base != nome else []), *re.findall(r"\((.*?)\)", nome)]

    def _add(self, alias, kind, value):
        key = normalize(alias)
        if not key:
            return
        hits = self.table.setdefault(key, [])
        if (kind, value) not in hits:
            hits.append((kind, value))
        if alias not in self.surface[kind]:
            self.surface[kind].append(alias)

    def _build(self, obras):
        author_tokens = defaultdict(set)
        for r in obras.itertuples():
            apelidos = [a for a in str(r.apelidos).split("|") if a and a != "nan"]
            for t in [r.titulo, r.titulo_org, *apelidos]:
                self._add(t, "obra", r.titulo)
            # "autor" = qualquer pessoa da obra (autor, roteirista ou ilustrador); o papel é tratado em extract()
            for a in dict.fromkeys(split(r.autor) + split(r.roteirista) + split(r.ilustrador)):
                if pessoa_generica(a):
                    continue
                for alias in self._alias_pessoa(a):
                    self._add(alias, "autor", a)
                for tk in normalize(a).split():
                    if len(tk) >= 5:
                        author_tokens[tk].add(a)
            for pais in split(r.pais_origem):
                self._add(pais, "pais", pais)
            if r.editora and str(r.editora) != "nan":
                self._add(r.editora, "editora", r.editora)
                if "&" in r.editora:
                    self._add(r.editora.replace("&", "e"), "editora", r.editora)
        for canon, aliases in PAIS_SIN.items():
            for alias in [canon, *aliases]:
                self._add(alias, "pais", canon)
        for tk, autores in author_tokens.items():
            if len(autores) == 1 and tk not in self.vocab:
                self._add(tk, "autor", next(iter(autores)))

        temas_da_base = {t for v in obras.temas for t in str(v).split("|") if t and t != "nan"}
        generos_da_base = {g for v in obras.generos for g in str(v).split("|") if g and g != "nan"}
        for g in set(GENERO_SIN) | generos_da_base:
            for alias in [g, *GENERO_SIN.get(g, [])]:
                self._add(alias, "genero", g)
        for t in temas_da_base:
            for alias in [t, *TEMA_SIN.get(t, [])]:
                self._add(alias, "tema", t)
        for kind, tabela in (("tipo", TIPO_SIN), ("publico", PUBLICO_SIN), ("status", STATUS_SIN)):
            for canon, aliases in tabela.items():
                for alias in [canon, *aliases]:
                    self._add(alias, kind, canon)
        for kind, col in (("tipo", "tipo"), ("publico", "demografia")):
            for v in {x for cell in obras[col] for x in str(cell).split("|") if x}:
                self._add(v, kind, v)

    def _fuzzy(self, gram, toks):
        if len(gram) < 6 or sum(t in self.vocab for t in toks) * 2 > len(toks):
            return None
        for key, score, _ in process.extract(gram, self.fuzzy_keys, scorer=fuzz.ratio, score_cutoff=86, limit=3):
            if abs(len(key) - len(gram)) <= 2:  # evita casar "e berserk" com "berserk"
                return self.table[key]
        return None

    def suggest(self, tokens, k=3):
        """Sugere títulos parecidos quando o usuário escreveu algo que não achamos."""
        out = []
        for tk in tokens:
            if len(tk) < 4 or tk in self.vocab:
                continue
            for m in process.extract(tk, self.title_keys, scorer=fuzz.partial_ratio, score_cutoff=75, limit=k):
                for kind, val in self.table[m[0]]:
                    if kind == "obra" and val not in out:
                        out.append(val)
        return out[:k]

    def _numbers(self, tokens, ent):
        skip = set()
        for i, tk in enumerate(tokens):
            if not tk.isdigit() or i in skip:
                continue
            n = int(tk)
            ctx = " ".join(tokens[max(0, i - 3):i])
            if i > 0 and tokens[i - 1] == "anos" and n < 2100:  # "anos 90", "anos 2000"
                base = n if n >= 100 else (1900 + n if n >= 30 else 2000 + n)
                ent.year_min, ent.year_max = base, base + 9
                continue
            if ctx.endswith("entre") and i + 2 < len(tokens) and tokens[i + 1] == "e" and tokens[i + 2].isdigit():
                lo, hi = n, int(tokens[i + 2])
                skip.add(i + 2)
                if lo >= 1900:
                    ent.year_min, ent.year_max = lo, hi
                else:
                    ent.vol_min, ent.vol_max = lo, hi
                continue
            op = next((o for o, phrases in OPS if any(ctx.endswith(p) for p in phrases)), None)
            lo, hi = _range(op, n)
            if n >= 1900:
                ent.year_min = lo if lo is not None else ent.year_min
                ent.year_max = hi if hi is not None else ent.year_max
            else:
                ent.vol_min = lo if lo is not None else ent.vol_min
                ent.vol_max = hi if hi is not None else ent.vol_max
        if ent.vol_max is None and CURTO & set(tokens):
            ent.vol_max = 10
        if ent.vol_min is None and LONGO & set(tokens):
            ent.vol_min = 30

    def extract(self, text: str) -> Entities:
        tokens = normalize(text).split()
        n = len(tokens)
        used = [False] * n
        spans = {}
        for fuzzy in (False, True):  # 1ª passada: só correspondência exata; 2ª: aproximada nos tokens que sobraram
            for size in range(min(MAX_GRAM, n), 0, -1):
                for i in range(n - size + 1):
                    if any(used[i:i + size]):
                        continue
                    toks = tokens[i:i + size]
                    gram = " ".join(toks)
                    if size == 1 and gram in LINGUAS and i > 0 and tokens[i - 1] in CONTEXTO_IDIOMA:
                        continue  # "em inglês" é idioma, não país de origem
                    hits = self.table.get(gram) if not fuzzy else self._fuzzy(gram, toks)
                    if hits:
                        spans[i] = (size, hits)
                        for j in range(i, i + size):
                            used[j] = True
        ent = Entities(tokens=tokens)
        masked, i = [], 0
        while i < n:
            if i in spans:
                size, hits = spans[i]
                for kind, val in hits:
                    if val not in ent.found[kind]:
                        ent.found[kind].append(val)
                masked.append(MASK[hits[0][0]])
                i += size
            elif tokens[i].isdigit():
                masked.append("xnumero")
                i += 1
            else:
                masked.append(tokens[i])
                i += 1
        self._numbers(tokens, ent)
        rot, arte = papeis_da_frase(tokens, tem_contexto=bool(ent["obra"] or ent["autor"]))
        ent.papel = "roteirista" if rot and not arte else "ilustrador" if arte and not rot else None
        ent.masked = " ".join(masked)
        return ent
