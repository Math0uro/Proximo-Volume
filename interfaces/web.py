"""MangaBot - interface web (Streamlit).

    pip install -r requirements.txt
    streamlit run interfaces/web.py   (a partir da raiz do projeto)

Layout:
  - centro: chat; recomendações aparecem como CARTÕES com etiquetas que explicam o "por quê";
  - barra lateral: filtros (monta o pedido sem digitar), "parecidas com..." e exemplos.
Toda a lógica continua em bot.py; este arquivo só desenha.
"""
import html
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # raiz do projeto: permite "from bot.bot import ..."

from bot.bot import MangaBot
from bot.dados import split
from bot.entidades import KINDS, Entities

st.set_page_config(page_title="Próximo Volume", layout="wide")

CLIMAS = {"Sombrio": "sombrio", "Leve": "leve", "Épico": "epico", "Triste": "triste", "Reflexivo": "reflexivo",
          "Violento": "violento", "Misterioso": "misterioso", "Divertido": "divertido", "Denso": "denso",
          "Emocionante": "emocionante"}
EXEMPLOS = ["quero algo sombrio de fantasia", "indica um mangá seinen finalizado", "me recomende algo parecido com Berserk",
            "quem desenhou Death Note?", "obras do Japão finalizadas", "me surpreenda"]
COR_ETIQUETA = [("gênero", "#7c5cff"), ("tema", "#e8590c"), ("público", "#1c7ed6"), ("clima", "#e03131"),
                ("sinopse", "#5c7080"), ("status", "#2f9e44"), ("volume", "#2f9e44"), ("início", "#2f9e44"),
                ("origem", "#2f9e44"), ("formato", "#2f9e44"), ("editora", "#2f9e44"), ("época", "#2f9e44"),
                ("tamanho", "#2f9e44"), ("equipe", "#c2255c")]


# ---------------------------------------------------------------------- bot e estado
if "bot" not in st.session_state:
    try:
        with st.spinner("Carregando o bot..."):
            st.session_state.bot = MangaBot()
    except SystemExit as e:
        st.error(str(e) or "Não consegui iniciar o bot. Rode primeiro:  python scripts/train.py")
        st.stop()
bot: MangaBot = st.session_state.bot
if "msgs" not in st.session_state:
    st.session_state.msgs = [{"role": "assistant", "text": f"Olá! Tenho {len(bot.obras)} obras na base. Peça uma "
                              "recomendação, pergunte sobre uma obra ou use os filtros na barra lateral."}]


# ---------------------------------------------------------------------- helpers de desenho
def etiqueta(txt, cor, riscada=False):
    deco = "text-decoration:line-through;" if riscada else ""
    return (f'<span style="background:{cor}22;color:{cor};border:1px solid {cor}55;{deco}padding:2px 9px;'
            f'border-radius:12px;margin:2px 3px 2px 0;display:inline-block;font-size:0.82em">{html.escape(txt)}</span>')


def cor_da(razao: str) -> str:
    r = razao.lower()
    return next((c for chave, c in COR_ETIQUETA if chave in r), "#0c8599")


def html_razoes(razoes) -> str:
    out = []
    for r in razoes:
        cor = cor_da(r)
        if ": " in r and "(" not in r.split(": ", 1)[0]:
            campo, vals = r.split(": ", 1)
            out.append(f'<span style="opacity:.65;font-size:.8em;margin-right:3px">{html.escape(campo)}:</span>'
                       + "".join(etiqueta(v, cor) for v in vals.split(", ")))
        else:
            out.append(etiqueta(r, cor))
    return "<div>" + " ".join(out) + "</div>"


def montar_cartoes(est) -> list[dict]:
    cartoes = []
    for rec in est["recs"]:
        r = bot.rec.obras.iloc[rec.idx]
        razoes = list(rec.razoes)
        if rec.ref and len(est["refs"]) > 1:
            razoes.insert(0, f"parecida com {rec.ref}")
        cartoes.append({
            "titulo": r.titulo,
            "sub": " • ".join(x for x in (" / ".join(split(r.tipo)), ", ".join(split(r.pais_origem)),
                                          f"desde {r.ano_inicio}" if r.ano_inicio else "",
                                          f"{r.volumes} vol." if r.volumes else "", r.status) if x),
            "generos": split(r.generos), "publico": split(r.demografia), "sinopse": r.sinopse,
            "razoes": razoes, "faltas": rec.faltas, "atendidos": rec.atendidos, "total": rec.total,
            "cobertura": rec.cobertura, "afinidade": rec.score if est["tipo"] == "similar" else None,
        })
    return cartoes


def desenhar_cartao(c, chave):
    with st.container(border=True):
        st.markdown(f"**{c['titulo']}**  \n<span style='opacity:.7;font-size:.85em'>{html.escape(c['sub'])}</span>",
                    unsafe_allow_html=True)
        st.markdown('<span style="opacity:.65;font-size:.8em">Por que foi indicada</span>', unsafe_allow_html=True)
        st.markdown(html_razoes(c["razoes"] or ["perfil geral próximo"]), unsafe_allow_html=True)
        if c["faltas"]:
            st.markdown('<span style="opacity:.65;font-size:.8em">Não tem:</span> '
                        + "".join(etiqueta(f, "#868e96", riscada=True) for f in c["faltas"]), unsafe_allow_html=True)
        a, b = st.columns([1, 1])
        with a:
            with st.expander("Sinopse"):
                st.write(c["sinopse"])
        with b:
            st.button("Mais parecidas com esta", key=f"sim_{chave}", on_click=pedir, args=({"tipo": "similar", "titulo": c["titulo"]},))


def pedir(acao):
    st.session_state.pend = acao


def registrar(rotulo_usuario, resposta):
    est = bot.estruturado
    msg = {"role": "assistant", "text": resposta}
    if est and est["recs"]:
        msg["cab"], msg["cartoes"] = est["cab"], montar_cartoes(est)
    st.session_state.msgs += [{"role": "user", "text": rotulo_usuario}, msg]


def entidades_dos_filtros(f) -> Entities:
    found = {k: [] for k in KINDS}
    found.update(genero=f["gen"], tema=f["tem"], publico=f["pub"], status=f["sta"], pais=f["pai"], tipo=f["tip"])
    ent = Entities(found=found, tokens=[CLIMAS[c] for c in f["clima"]])
    if f["vol"] != f["vol_total"]:
        ent.vol_min, ent.vol_max = f["vol"]
    if f["ano"] != f["ano_total"]:
        ent.year_min, ent.year_max = f["ano"]
    return ent


# ---------------------------------------------------------------------- barra lateral
obras = bot.obras
uniq = lambda col: sorted({x for v in obras[col] for x in split(v)})
vmin, vmax = int(obras.volumes_n.min()), int(obras.volumes_n.max())
amin, amax = int(obras.ano_n.min()), int(obras.ano_n.max())

with st.sidebar:
    st.title("Próximo Volume")
    st.subheader("Filtros")
    f = {"gen": st.multiselect("Gênero", uniq("generos")), "tem": st.multiselect("Tema", uniq("temas")),
         "pub": st.multiselect("Público", uniq("demografia")), "clima": st.multiselect("Clima", list(CLIMAS)),
         "sta": st.multiselect("Status", uniq("status")), "pai": st.multiselect("País de origem", uniq("pais_origem")),
         "tip": st.multiselect("Formato", uniq("tipo")),
         "vol": st.slider("Volumes", vmin, vmax, (vmin, vmax)), "vol_total": (vmin, vmax),
         "ano": st.slider("Ano de início", amin, amax, (amin, amax)), "ano_total": (amin, amax)}
    usar_filtros = st.button("Recomendar com estes filtros", type="primary", use_container_width=True)
    st.divider()
    st.subheader("Parecidas com...")
    ref = st.selectbox("Obra", sorted(obras.titulo), index=None, placeholder="Digite para buscar", label_visibility="collapsed")
    if st.button("Buscar parecidas", use_container_width=True, disabled=ref is None):
        pedir({"tipo": "similar", "titulo": ref})
    st.divider()
    st.subheader("Exemplos")
    for ex in EXEMPLOS:
        st.button(ex, key=f"ex_{ex}", use_container_width=True, on_click=pedir, args=({"tipo": "texto", "texto": ex},))
    st.divider()
    if st.button("Limpar conversa", use_container_width=True):
        st.session_state.msgs = st.session_state.msgs[:1]
        bot.last_obra = None
        st.rerun()

# ---------------------------------------------------------------------- eventos
prompt = st.chat_input("Pergunte sobre uma obra ou peça uma recomendação...")
acao = st.session_state.pop("pend", None)
if prompt:
    resposta, _ = bot.reply(prompt)
    registrar(prompt, resposta)
elif acao and acao["tipo"] == "texto":
    resposta, _ = bot.reply(acao["texto"])
    registrar(acao["texto"], resposta)
elif acao and acao["tipo"] == "similar":
    ent = Entities(found={**{k: [] for k in KINDS}, "obra": [acao["titulo"]]}, tokens=[])
    bot.estruturado = None
    registrar(f"Obras parecidas com {acao['titulo']}", bot.h_recomendar_similar(ent, ""))
elif usar_filtros:
    ent = entidades_dos_filtros(f)
    bot.estruturado = None
    resumo = "; ".join(x for x in (", ".join(f["gen"] + f["tem"] + f["pub"] + f["clima"]),
                                   bot.descrever_filtros(ent)) if x) or "sem filtros"
    registrar(f"Recomende com os filtros: {resumo}", bot.h_recomendar_preferencia(ent, ""))

# ---------------------------------------------------------------------- conversa
for mi, m in enumerate(st.session_state.msgs):
    with st.chat_message(m["role"]):
        if m.get("cartoes"):
            st.write(m["cab"])
            for ci, c in enumerate(m["cartoes"]):
                desenhar_cartao(c, f"{mi}_{ci}")
        else:
            st.text(m["text"])
