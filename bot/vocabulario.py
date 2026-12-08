"""Texto e vocabulário: tudo que você edita para ensinar palavras novas ao bot.
"""
import re
import unicodedata


def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


GIRIAS = {"vc": "voce", "vcs": "voces", "oq": "o que", "pq": "porque", "tb": "tambem", "tbm": "tambem",
          "blz": "beleza", "pfv": "por favor", "pf": "por favor", "mt": "muito", "td": "tudo", "q": "que",
          "hj": "hoje", "msm": "mesmo", "qq": "qualquer", "ta": "esta", "to": "estou"}


def normalize(text: str) -> str:
    text = strip_accents(str(text).lower())
    text = re.sub(r"[^a-z0-9]+", " ", text).strip()
    return " ".join(GIRIAS.get(t, t) for t in text.split())


def slug(text: str) -> str:
    return normalize(text).replace(" ", "_")


GENERO_SIN = {
    "Ação": ["ação"], "Aventura": ["aventuras"], "Comédia": ["comedia", "humor", "engraçado", "engraçados"],
    "Drama": ["dramático", "dramas"], "Fantasia": ["fantasias"], "Horror": ["terror", "assustador"],
    "Mistério": ["misterio", "mistérios"], "Romance": ["romântico", "romântica", "romances"],
    "Ficção Científica": ["ficcao cientifica", "sci-fi", "scifi", "ficção", "ficcao"],
    "Esportes": ["esporte", "esportivo", "esportiva", "esportivos", "esportivas"],
    "Cotidiano": ["slice of life", "dia a dia"], "Espada e Feitiçaria": ["sword and sorcery"],
    "Suspense": ["thriller"], "Sobrenatural": ["paranormal"], "Ecchi": [],
    "Super-Herói": ["super heroi", "superheroi", "super herois"], "Policial": ["policia", "investigacao"],
    "Ocultismo": ["oculto", "ocultista"],
    "Ópera Espacial": ["opera espacial", "space opera"], "Faroeste": ["western", "bang bang"],
    "Sátira": ["satira", "satirico", "satirica"], "Pós-Apocalipse": ["pos apocalipse", "apocaliptico", "pos apocaliptico"],
}
TEMA_SIN = {
    "Psicológico": ["psicologica"], "Histórico": ["historica"], "Samurai": ["samurais"],
    "Escolar": ["escola", "colegial"], "Militar": ["guerra"], "Gore": ["sangrento", "sangrenta"],
    "Amizade": ["amigos"], "Família": ["familiar"], "Vingança": ["vinganca"], "Medieval": [],
}
TIPO_SIN = {
    "Mangá": ["manga", "mangas", "mangás"],
    "HQ": ["hq", "hqs", "quadrinho", "quadrinhos", "comic", "comics"],
    "Graphic Novel": ["graphic novels", "novela grafica", "novelas graficas"],
    "Manhwa": ["manhwa", "manhwas"], "Webtoon": ["webtoon", "webtoons"],
}
PUBLICO_SIN = {
    "Shounen": ["shonen", "shounen"], "Seinen": ["seinen"], "Shoujo": ["shojo", "shoujo"],
    "Josei": ["josei"], "Adulto": ["adultos", "publico adulto"], "Jovem Adulto": ["jovens adultos", "young adult"],
    "Infantil": ["infantil", "kodomo"],
}
PAIS_SIN = {
    "Japão": ["japones", "japonesa", "japoneses", "japonesas"],
    "França": ["frances", "francesa", "franceses", "francesas"],
    "Bélgica": ["belga", "belgas"],
    "Reino Unido": ["inglaterra", "britanico", "britanica", "britanicos", "britanicas", "ingles", "inglesa",
                    "ingleses", "inglesas", "uk", "gra bretanha"],
    "Estados Unidos": ["eua", "estados unidos da america", "americano", "americana", "americanos", "americanas",
                       "norte americano", "norte americana", "norte americanos"],
    "Brasil": ["brasileiro", "brasileira", "brasileiros", "brasileiras"],
    "Argentina": ["argentino", "argentinos", "argentinas"],
    "Itália": ["italiano", "italiana", "italianos", "italianas"],
    "Coreia do Sul": ["coreia", "coreano", "coreana", "coreanos", "coreanas"],
    "China": ["chines", "chinesa", "chineses", "chinesas"],
    "Espanha": ["espanhol", "espanhola", "espanhois"], "Alemanha": ["alemao", "alema", "alemaes"],
    "México": ["mexicano", "mexicana", "mexicanos"], "Canadá": ["canadense", "canadenses"],
    "Portugal": ["portugues", "portuguesa", "portugueses"],
}
STATUS_SIN = {
    "Finalizado": ["finalizado", "finalizados", "finalizada", "finalizadas", "completo", "completos",
                   "terminado", "terminados", "encerrado", "encerrados"],
    "Em andamento": ["em andamento", "ativo", "ativos", "ativa", "ativas", "ainda sendo lançado"],
    "Hiato": ["hiato", "pausado", "pausados"],
}

HUMOR = {
    "sombrio": ["horror", "psicologico", "gore", "drama"], "sombria": ["horror", "psicologico", "gore", "drama"],
    "sombrios": ["horror", "psicologico", "gore"], "dark": ["horror", "psicologico", "gore"],
    "pesado": ["horror", "gore", "drama"], "pesada": ["horror", "gore", "drama"],
    "denso": ["psicologico", "drama"], "densa": ["psicologico", "drama"],
    "triste": ["drama", "psicologico"], "melancolico": ["drama", "psicologico"],
    "epico": ["aventura", "fantasia", "acao"], "epica": ["aventura", "fantasia", "acao"],
    "emocionante": ["acao", "drama", "aventura"], "intenso": ["acao", "drama"], "intensa": ["acao", "drama"],
    "leve": ["comedia", "cotidiano", "amizade"], "divertido": ["comedia", "amizade"],
    "divertida": ["comedia", "amizade"], "descontraido": ["comedia", "cotidiano"],
    "reflexivo": ["psicologico", "drama", "simbolismo", "autoconhecimento"],
    "reflexiva": ["psicologico", "drama", "simbolismo", "autoconhecimento"],
    "filosofico": ["psicologico", "simbolismo", "autoconhecimento"],
    "violento": ["gore", "acao", "horror"], "violenta": ["gore", "acao", "horror"], "brutal": ["gore", "acao", "horror"],
    "misterioso": ["misterio", "psicologico"], "misteriosa": ["misterio", "psicologico"],
    "medieval": ["medieval", "historico", "fantasia"],
}

STOPWORDS = set("""a o as os um uma uns umas de do da dos das em no na nos nas por para com sem sob sobre entre e ou mas que se
 ao aos à às seu sua seus suas ele ela eles elas lhe lhes mais menos muito muita muitos muitas já ainda também como quando onde
 qual quais quem é são foi era ser está estão tem têm ter tinha há mesmo mesma só até depois antes então isso isto aquilo
 este esta esse essa aquele aquela num numa nem após cada outro outra outros outras seu""".split())

CURTO = {"curto", "curta", "curtos", "curtas"}
LONGO = {"longo", "longa", "longos", "longas"}
PRONOMES = {"ela", "ele", "dela", "dele", "essa", "esse", "dessa", "desse", "nela", "nele", "mesma", "mesmo", "dela", "disso"}

PAPEL_ROTEIRO = {"escreveu", "escrito", "escrita", "escritor", "escritora", "roteirista", "roteiristas", "roteiro",
                 "roteiros", "roteirizou", "roteirizado", "roteirizada", "roteirizados", "roteirizadas"}
PAPEL_ARTE = {"desenhou", "desenhista", "desenhistas", "desenho", "desenhado", "desenhada", "desenhados", "desenhadas",
              "ilustrador", "ilustradores", "ilustradora", "ilustrou", "ilustrado", "ilustrada", "ilustrados",
              "ilustradas", "arte", "artista", "artistas"}
PAPEL_AMBIGUO = {"arte", "artista", "artistas", "desenho"}   # "arte marcial", "desenho animado", "obra de arte"
NAO_E_PAPEL = {"marcial", "marciais", "animado", "animada", "animados", "animadas", "animacao", "moderna",
               "abstrata", "contemporanea", "urbana", "sacra"}
LINGUAS = {"ingles", "frances", "japones", "italiano", "espanhol", "alemao", "portugues", "coreano", "chines"}
CONTEXTO_IDIOMA = {"em", "idioma", "lingua", "traducao", "traduzido", "traduzida", "versao", "aprender",
                   "aprendendo", "falar"}  # "em inglês", "tradução em japonês": idioma, não país de origem


def papeis_da_frase(tokens, tem_contexto: bool) -> tuple[bool, bool]:
    rot = arte = False
    for i, t in enumerate(tokens):
        if t in PAPEL_ROTEIRO:
            rot = True
        elif t in PAPEL_ARTE:
            prox = tokens[i + 1] if i + 1 < len(tokens) else ""
            if t in PAPEL_AMBIGUO and (not tem_contexto or prox in NAO_E_PAPEL):
                continue
            arte = True
    return rot, arte


PALAVRAS_PAIS = {"pais", "paises", "origem", "nacionalidade", "originaria", "originario"}

ATRIBUTOS = {
    "autor": {"autor", "autora", "autores", "criador", "criou", "mangaka", "feito", "fez"},
    "roteirista": PAPEL_ROTEIRO,
    "ilustrador": PAPEL_ARTE,
    "pais": PALAVRAS_PAIS,  # "de onde é X?" também vale (ver h_detalhe_obra)
    "ano": {"quando", "ano", "lancado", "lancada", "comecou", "lancamento", "publicado", "publicada"},
    "volumes": {"volumes", "volume", "tomos", "tomo", "edicoes"},
    "editora": {"editora", "publica", "comprar", "brasil"},
    "status": {"terminou", "finalizado", "finalizada", "andamento", "acabou", "completo", "encerrado", "status", "hiato", "ativo", "ativa", "continua"},
    "generos": {"genero", "generos"},
    "temas": {"tema", "temas"},
    "publico": {"publico", "demografia"},
    "tipo": {"tipo", "formato"},
}
NAO_TENHO = {"preco", "custa", "custo", "valor", "nota", "avaliacao", "popularidade", "ranking", "vendas"}

# palavras de ligação que nunca devem virar "palavra-chave" na busca por texto
EXTRA_STOP = {"existe", "existem", "tenho", "temos", "algum", "alguma", "alguns", "algumas", "fala", "falando", "trata",
              "tratam", "envolve", "envolvendo", "mencione", "menciona", "sobre", "qualquer", "gostaria", "procuro",
              "queria", "quero", "preciso", "voces", "obras", "mangas", "quadrinhos", "historia", "historias"}
EXTRA_STOP |= PAPEL_ROTEIRO | PAPEL_ARTE | PALAVRAS_PAIS | LINGUAS | NAO_E_PAPEL | {"onde"}

# artigo de cada país, para montar "é do Japão", "é da França"
ARTIGO_PAIS = {"Japão": "o", "França": "a", "Bélgica": "a", "Reino Unido": "o", "Estados Unidos": "os", "Brasil": "o",
               "Argentina": "a", "Itália": "a", "Coreia do Sul": "a", "China": "a", "Espanha": "a", "Alemanha": "a",
               "México": "o", "Canadá": "o", "Portugal": "o"}
