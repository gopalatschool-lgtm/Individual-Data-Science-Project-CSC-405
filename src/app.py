"""Streamlit report with a Groq assistant (LangChain). Run: streamlit run src/app.py"""
import json
import os
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq

import analysis as a
import content as c

LOG = c.ROOT / "report" / "ai_log.json"
load_dotenv(c.ROOT / ".env")
st.set_page_config(page_title="Steam Game Popularity", layout="wide")


@st.cache_resource(show_spinner="Running the analysis (a few minutes the first time)...")
def get_sections():
    return c.build()


def read_log():
    return json.loads(LOG.read_text(encoding="utf-8")) if LOG.exists() else []


def model_name():
    return os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")


def ask_llm(prompt):
    return ChatGroq(model=model_name(), timeout=60, max_retries=1).invoke(prompt).content


@st.fragment
def ai_panel(topic, question, context):
    st.markdown(f"**AI assistant: {topic.replace('_', ' ')}**")
    prompt = st.text_area("Prompt (edit before sending)",
                          f"{c.PROJECT}\n\nTask: {question}\nGive three numbered, specific "
                          "recommendations so that each can be checked. Use only the numbers "
                          f"below; do not invent results. Be concise.\n\n{context}",
                          key=f"p_{topic}", height=170)
    if st.button("Ask Groq", key=f"b_{topic}"):
        try:
            with st.spinner("Waiting for Groq..."):
                st.session_state[f"r_{topic}"] = (prompt, ask_llm(prompt))
        except Exception as e:
            if "429" in str(e):
                st.error("Groq rate limit reached. Wait a minute and try again.")
            else:
                st.error(f"Groq call failed: {e}")
    if f"r_{topic}" in st.session_state:
        sent, answer = st.session_state[f"r_{topic}"]
        st.info(answer)
        st.markdown("**Your critical evaluation.** Check each recommendation against the "
                    "tables and figures before deciding. Do not simply accept the AI.")
        summary = st.text_area("1. What did Groq recommend? (your own words)",
                               key=f"u_{topic}")
        verdict = st.radio("2. Decision", ["Accepted", "Modified", "Rejected"],
                           index=None, key=f"v_{topic}", horizontal=True)
        evidence = st.text_area("3. What evidence did you check? (cite a number, table or "
                                "figure from this report)", key=f"e_{topic}")
        why = st.text_area("4. Why did you accept, modify or reject it? What is right or "
                           "wrong about the advice?", key=f"w_{topic}")
        action = st.text_area("5. What did you change in the project (or what did you keep, "
                              "and why)?", key=f"a_{topic}")
        if st.button("Save to AI log", key=f"s_{topic}"):
            entry = {"time": datetime.now().isoformat(timespec="minutes"),
                     "topic": topic, "model": model_name(), "prompt": sent,
                     "response": answer, "decision": verdict, "summary": summary,
                     "evidence": evidence, "justification": why, "action": action}
            problems = c.ai_problems(entry)
            if problems:
                st.warning("Not saved yet:\n\n" + "\n\n".join(f"- {p}" for p in problems))
            else:
                log = read_log()
                log.append(entry)
                LOG.parent.mkdir(exist_ok=True)
                LOG.write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
                st.success("Saved")
    saved = [e for e in read_log() if e["topic"] == topic]
    if saved:
        e = saved[-1]
        with st.expander(f"Latest saved: {e['decision']} · {e['time']}"):
            st.markdown(f"**Decision: {e['decision']}.**\n\n"
                        f"**Groq recommended:** {e.get('summary', '(not recorded)')}\n\n"
                        f"**Evidence:** {e.get('evidence', '(not recorded)')}\n\n"
                        f"**Reasoning:** {e['justification']}\n\n"
                        f"**Change made:** {e.get('action', '(not recorded)')}\n\n"
                        f"**Prompt**\n\n{e['prompt']}\n\n**Response**\n\n{e['response']}")


if not a.DATA_PATH.exists():
    st.error(f"Put games.csv at {a.DATA_PATH} (download link in README).")
    st.stop()

sections = get_sections()
st.title(c.TITLE)
page = st.sidebar.radio("Section", [title for title, _ in sections])
done = {e["topic"] for e in read_log() if not c.ai_problems(e)}
st.sidebar.markdown(f"**AI log:** {len(done & set(c.AI_TOPICS))} of {len(c.AI_TOPICS)} "
                    "topics complete")
st.header(page)
for block in dict(sections)[page]:
    kind = block[0]
    if kind == "p":
        st.markdown(block[1].replace("$", "\\$"))
    elif kind == "h":
        st.subheader(block[1])
    elif kind == "table":
        st.dataframe(block[1], hide_index=True)
    elif kind == "fig":
        st.image(block[1], caption=block[2])
        st.markdown("**Interpretation:** " + block[3].replace("$", "\\$"))
    elif kind == "ai":
        ai_panel(*block[1:])