"""Interface CinéBot (Streamlit), direction « salle obscure ».

Lancement :  streamlit run app.py

L'interface ne contient aucune logique métier. Elle choisit un niveau (0 à 3), envoie la
question à ce niveau, puis affiche la réponse, ses sources, son coût (tokens, temps) et sa
trace (étapes et outils). Pour les niveaux 2 et 3, les confirmations passent par le code :
les boutons envoient « oui » ou « non » à l'agent.
"""
import streamlit as st

from src import level0, level1, level2, level3
from src.watchlist import Watchlist

st.set_page_config(page_title="CinéBot", page_icon=":material/movie:", layout="wide")

LEVELS = {
    0: "0 · sans documents",
    1: "1 · RAG",
    2: "2 · agent",
    3: "3 · RAG avancé",
}
AGENT_LEVELS = (2, 3)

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
.tagline { font-style: italic; color: #b9a88a; margin: 0 0 6px; font-size: 17px; }
.stub-line { border-top: 1px dashed #d4a64a; margin: 6px 0 18px; opacity: .6; }
.bubble { background: #7a1020; border: 1px solid #d4a64a; border-radius: 14px; padding: 12px 14px; color: #f3e9d2; }
.bubble b { color: #d4a64a; font-weight: 500; }
.sidebar-line { border-top: 1px solid #d4a64a; opacity: .35; margin: 14px 0 0; }
.seat { border: 1px solid #d4a64a; border-radius: 8px; padding: 8px 10px; margin-bottom: 8px; color: #f3e9d2; background: #1f1515; }
.seat small { color: #b9a88a; }
.ticket { display: inline-block; border: 1px dashed #d4a64a; border-left: 5px solid #d4a64a; border-radius: 6px;
          padding: 6px 12px; font-size: 13px; color: #d4a64a; margin: 6px 8px 0 0; background: #211616; }
.ticket small { color: #b9a88a; display: block; }
.confirm { background: #7a1020; border-radius: 12px; padding: 12px 16px; color: #f3e9d2; margin: 12px 0 6px;
           border: 1px solid #d4a64a; }
.muted { color: #b9a88a; font-size: 13px; font-style: italic; }
[data-testid="stCaptionContainer"] { color: #b9a88a !important; }
[data-testid="stChatMessage"] { background: #2a1c1c; border-radius: 12px; border-left: 3px solid #d4a64a; }
[data-testid="stChatInput"] { background: #2a1c1c; border: 1px solid #d4a64a; }
[data-testid="stChatInput"] textarea { background: #2a1c1c; color: #f3e9d2; }
[data-testid="stExpander"] { border: 1px solid #d4a64a; border-radius: 8px; background: #1f1515; }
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


def conv_state(level: int) -> dict:
    """Conversation propre à chaque niveau : messages et, pour les niveaux 2 et 3, l'agent."""
    convs = st.session_state.setdefault("convs", {})
    if level not in convs:
        convs[level] = {"messages": [], "agent": None}
    return convs[level]


def get_agent(level: int):
    state = conv_state(level)
    if state["agent"] is None:
        cls = level2.Agent if level == 2 else level3.Agent
        state["agent"] = cls(Watchlist())
    return state["agent"]


def send(level: int, text: str) -> None:
    """Envoie la question au niveau choisi et garde la réponse avec son coût et sa trace."""
    state = conv_state(level)
    if level in AGENT_LEVELS:
        out = get_agent(level).ask(text)
    else:
        history = [{"role": m["role"], "content": m["content"]} for m in state["messages"]]
        answer_fn = level0.answer if level == 0 else level1.answer
        out = answer_fn(text, history=history)
    state["messages"].append({"role": "user", "content": text})
    state["messages"].append({
        "role": "assistant",
        "content": out["answer"] or f"Une erreur est survenue : {out['trace']['error']}",
        "sources": out.get("sources", []),
        "trace": out["trace"],
    })


def render_sources(sources: list[dict]) -> None:
    """Une source par film et section, en billets."""
    if not sources:
        return
    seen, unique = set(), []
    for s in sources:
        key = (s["title"], s["section"])
        if key not in seen:
            seen.add(key)
            unique.append(s)
    tickets = "".join(
        f"<span class='ticket'>{s['title']} · {s['section']}"
        f"<small>Rang A · Siège {i}</small></span>"
        for i, s in enumerate(unique, start=1))
    st.markdown(f"<div>{tickets}</div>", unsafe_allow_html=True)


def cost_line(trace: dict) -> str:
    latency = trace.get("latency_s")
    temps = f"{latency:.1f} s" if isinstance(latency, (int, float)) else "temps inconnu"
    return (f"{trace.get('total_tokens', 0)} tokens · {trace.get('llm_calls', 0)} appels LLM · "
            f"{temps} · modèle {trace.get('model', '?')}")


def render_trace(trace: dict) -> None:
    """Volet dépliable : chaque étape, avec ses détails (outils, arguments, tokens, confirmations)."""
    with st.expander("Trace de la réponse"):
        steps = trace.get("steps", [])
        if not steps:
            st.caption("Aucune étape enregistrée.")
        for i, step in enumerate(steps, start=1):
            t = step.get("t")
            temps = f" · {t:.2f} s" if isinstance(t, (int, float)) else ""
            st.markdown(f"{i}. `{step.get('kind', '?')}`{temps}")
            details = {k: v for k, v in step.items() if k not in ("kind", "t")}
            if details:
                st.json(details, expanded=False)
        if trace.get("error"):
            st.error(trace["error"])


def render_sidebar(level: int) -> None:
    with st.sidebar:
        st.markdown("<div class='bubble'><b>Bonsoir !</b><br>Quel film cherchez-vous ce soir ?</div>",
                    unsafe_allow_html=True)
        st.radio("Niveau", options=list(LEVELS), format_func=lambda k: LEVELS[k], index=3, key="level")
        st.markdown("#### :material/confirmation_number: Comment ça marche")
        st.markdown(
            ":material/looks_one: Choisissez un niveau\n\n"
            ":material/looks_two: Posez votre question\n\n"
            ":material/looks_3: Lisez la trace et le coût")
        st.markdown("<div class='sidebar-line'></div>", unsafe_allow_html=True)
        st.markdown("#### :material/event_seat: Ma liste « à voir »")
        items = Watchlist().items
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
    level = st.session_state.get("level", 3)
    render_sidebar(level)
    state = conv_state(level)

    bulbs = "".join(f"<div class='bulb{' cream' if i % 2 else ''}'></div>" for i in range(15))
    st.markdown(f"<div class='marquee'>{bulbs}</div>", unsafe_allow_html=True)
    st.markdown("# :material/movie: CinéBot")
    st.markdown(f"<p class='tagline'>Votre salle de projection personnelle · niveau {LEVELS[level]}</p>",
                unsafe_allow_html=True)
    st.markdown("<div class='stub-line'></div>", unsafe_allow_html=True)

    if not state["messages"]:
        st.markdown("<span class='muted'>Séance d'ouverture : essayez l'une de ces questions.</span>",
                    unsafe_allow_html=True)
        cols = st.columns(len(EXAMPLES))
        for col, example in zip(cols, EXAMPLES):
            if col.button(example, icon=":material/theaters:", key=f"ex-{level}-{example}"):
                send(level, example)
                st.rerun()

    for msg in state["messages"]:
        if msg["role"] == "user":
            with st.chat_message("user", avatar=":material/person:"):
                st.markdown(msg["content"])
        else:
            with st.chat_message("assistant", avatar=":material/local_activity:"):
                st.markdown(msg["content"])
                render_sources(msg.get("sources", []))
                st.caption(cost_line(msg["trace"]))
                render_trace(msg["trace"])

    agent = state["agent"]
    if level in AGENT_LEVELS and agent is not None and agent.pending:
        st.markdown("<div class='confirm'>Confirmez-vous cette modification ?</div>", unsafe_allow_html=True)
        col_oui, col_non, _ = st.columns([1, 1, 4])
        if col_oui.button("Oui", type="primary", icon=":material/check:"):
            send(level, "oui")
            st.rerun()
        if col_non.button("Non", type="secondary", icon=":material/close:"):
            send(level, "non")
            st.rerun()

    question = st.chat_input("Parlez-moi d'un film, d'une série, d'un réalisateur...")
    if question:
        send(level, question)
        st.rerun()


main()
