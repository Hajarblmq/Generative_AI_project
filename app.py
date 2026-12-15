"""Interface CinéBot (Streamlit), direction « salle obscure ».

Lancement :  streamlit run app.py

L'interface ne contient aucune logique métier : elle appelle l'agent du niveau 3
(src/level3.py), qui gère la conversation, les sources et la liste « à voir ».
Les confirmations passent par le même chemin que dans le terminal : les boutons
envoient « oui » ou « non » à l'agent, et c'est le code qui exécute l'action.
"""
import streamlit as st

from src import level3
from src.watchlist import Watchlist

st.set_page_config(page_title="CinéBot", page_icon=":material/movie:", layout="wide")

STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,500;0,700;1,400&display=swap');
html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"], [data-testid="stMain"] { background: #1b1212; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"], .stDeployButton, [data-testid="stStatusWidget"] { display: none !important; }
[data-testid="stSidebar"] { background: #140d0d; border-right: 1px solid #d4a64a; }
h1, h2, h3, h4, p, label, span, div, li, button, textarea { font-family: 'Playfair Display', Georgia, serif; }
h1 { color: #d4a64a !important; font-size: 46px !important; letter-spacing: 1px; margin-top: 6px !important; }
h4 { color: #d4a64a !important; font-size: 16px !important; font-weight: 500 !important; margin: 18px 0 8px !important; }
.marquee { display: flex; justify-content: center; gap: 10px; padding: 8px 0 0; }
.bulb { width: 9px; height: 9px; border-radius: 50%; background: #d4a64a; }
.bulb.cream { background: #f3e9d2; }
.title { font-size: 46px; color: #d4a64a; margin: 6px 0 0; letter-spacing: 1px; }
.tagline { font-style: italic; color: #b9a88a; margin: 0 0 6px; font-size: 17px; }
.stub-line { border-top: 1px dashed #d4a64a; margin: 6px 0 18px; opacity: .6; }
.bubble { background: #7a1020; border: 1px solid #d4a64a; border-radius: 14px; padding: 12px 14px; color: #f3e9d2; }
.bubble b { color: #d4a64a; font-weight: 500; }
.section-title { color: #d4a64a; font-size: 16px; margin: 18px 0 8px; letter-spacing: .5px; }
.sidebar-line { border-top: 1px solid #d4a64a; opacity: .35; margin: 14px 0 0; }
.seat { border: 1px solid #d4a64a; border-radius: 8px; padding: 8px 10px; margin-bottom: 8px; color: #f3e9d2; background: #1f1515; }
.seat small { color: #b9a88a; }
.ticket { display: inline-block; border: 1px dashed #d4a64a; border-left: 5px solid #d4a64a; border-radius: 6px;
          padding: 6px 12px; font-size: 13px; color: #d4a64a; margin: 6px 8px 0 0; background: #211616; }
.ticket small { color: #b9a88a; display: block; }
.confirm { background: #7a1020; border-radius: 12px; padding: 12px 16px; color: #f3e9d2; margin: 12px 0 6px;
           border: 1px solid #d4a64a; }
.muted { color: #b9a88a; font-size: 13px; font-style: italic; }
[data-testid="stChatMessage"] { background: #2a1c1c; border-radius: 12px; border-left: 3px solid #d4a64a; }
[data-testid="stChatInput"] { background: #2a1c1c; border: 1px solid #d4a64a; }
[data-testid="stChatInput"] textarea { background: #2a1c1c; color: #f3e9d2; }
button[kind="primary"] { background: #d4a64a !important; color: #1b1212 !important; border: none !important; }
button[kind="secondary"] { background: transparent !important; color: #f3e9d2 !important; border: 1px solid #d4a64a !important; }
button[kind="secondary"]:hover { background: #2a1c1c !important; }
</style>
"""

EXAMPLES = [
    "Quel objet Cobb fait tourner à la fin d'Inception ?",
    "Qui a réalisé Parasite ?",
    "Parle-moi de Les Misérables de Ladj Ly.",
]


def get_agent() -> level3.Agent:
    """Une conversation par session de navigateur. La liste « à voir » est partagée (data/watchlist.json)."""
    if "agent" not in st.session_state:
        st.session_state.agent = level3.Agent(Watchlist())
        st.session_state.messages = []   # {"role", "content", "sources"}
    return st.session_state.agent


def send(text: str) -> None:
    """Envoie un message à l'agent et garde la réponse et ses sources."""
    out = get_agent().ask(text)
    st.session_state.messages.append({"role": "user", "content": text})
    st.session_state.messages.append({
        "role": "assistant",
        "content": out["answer"] or f"Une erreur est survenue : {out['trace']['error']}",
        "sources": out["sources"],
    })


def render_sources(sources: list[dict]) -> None:
    """Chaque source est un billet : rang et siège fictifs, pour l'ambiance."""
    if not sources:
        return
    seen, unique = set(), []
    for s in sources:   # une source par couple film et section : pas de billets en double
        key = (s["title"], s["section"])
        if key not in seen:
            seen.add(key)
            unique.append(s)
    tickets = "".join(
        f"<span class='ticket'>{s['title']} · {s['section']}"
        f"<small>Rang A · Siège {i}</small></span>"
        for i, s in enumerate(unique, start=1))
    st.markdown(f"<div>{tickets}</div>", unsafe_allow_html=True)


def render_sidebar(agent: level3.Agent) -> None:
    with st.sidebar:
        st.markdown("<div class='bubble'><b>Bonsoir !</b><br>Quel film cherchez-vous ce soir ?</div>",
                    unsafe_allow_html=True)
        st.markdown("#### :material/confirmation_number: Comment ça marche")
        st.markdown(
            ":material/looks_one: Posez votre question\n\n"
            ":material/looks_two: Lisez les sources citées\n\n"
            ":material/looks_3: Confirmez vos ajouts")
        st.markdown("<div class='sidebar-line'></div>", unsafe_allow_html=True)
        st.markdown("#### :material/event_seat: Ma liste « à voir »")
        items = agent.watchlist.items
        if not items:
            st.markdown("<span class='muted'>Aucun film pour l'instant.</span>", unsafe_allow_html=True)
        for i, film in enumerate(items, start=1):
            st.markdown(
                f"<div class='seat'>{film['title']}<br><small>{film.get('year', '')} · siège {i}</small></div>",
                unsafe_allow_html=True)
        st.markdown("<div class='sidebar-line'></div>", unsafe_allow_html=True)
        st.markdown("<span class='muted'>Chaque sortie est choisie avec soin.</span>", unsafe_allow_html=True)


def main() -> None:
    st.markdown(STYLE, unsafe_allow_html=True)
    agent = get_agent()
    render_sidebar(agent)

    bulbs = "".join(f"<div class='bulb{' cream' if i % 2 else ''}'></div>" for i in range(15))
    st.markdown(f"<div class='marquee'>{bulbs}</div>", unsafe_allow_html=True)
    st.markdown("# :material/movie: CinéBot")
    st.markdown("<p class='tagline'>Votre salle de projection personnelle</p>", unsafe_allow_html=True)
    st.markdown("<div class='stub-line'></div>", unsafe_allow_html=True)

    if not st.session_state.messages:
        st.markdown("<span class='muted'>Séance d'ouverture : essayez l'une de ces questions.</span>",
                    unsafe_allow_html=True)
        cols = st.columns(len(EXAMPLES))
        for col, example in zip(cols, EXAMPLES):
            if col.button(example, icon=":material/theaters:", key=f"ex-{example}"):
                send(example)
                st.rerun()

    for msg in st.session_state.messages:
        avatar = ":material/person:" if msg["role"] == "user" else ":material/local_activity:"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                render_sources(msg.get("sources", []))

    # Actions en attente : l'utilisateur confirme ou annule avec les boutons.
    if agent.pending:
        st.markdown("<div class='confirm'>Confirmez-vous cette modification ?</div>", unsafe_allow_html=True)
        col_oui, col_non, _ = st.columns([1, 1, 4])
        if col_oui.button("Oui", type="primary", icon=":material/check:"):
            send("oui")
            st.rerun()
        if col_non.button("Non", type="secondary", icon=":material/close:"):
            send("non")
            st.rerun()

    question = st.chat_input("Parlez-moi d'un film, d'une série, d'un réalisateur...")
    if question:
        send(question)
        st.rerun()


main()
