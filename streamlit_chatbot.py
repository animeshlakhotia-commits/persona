"""
streamlit_chatbot.py
Streamlit chatbot with memory and multiple personas:
Neutral, RoastBot, ShakespeareBot, Emoji Translator, Bard + Roast, PoetBot

Run with:
    streamlit run streamlit_chatbot.py
"""

import streamlit as st
from datetime import datetime
import textwrap
import os

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch
except Exception as e:
    st.error(
        "Missing dependencies. Run:\n\npip install streamlit transformers torch sentencepiece"
    )
    raise

# ---------------------------
# Config / Model selection
# ---------------------------
MODEL_NAME = os.getenv("CHATBOT_MODEL", "microsoft/DialoGPT-small")


@st.cache_resource(show_spinner=False)
def load_model(model_name=MODEL_NAME):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    return tokenizer, model, device


tokenizer, model, device = load_model()

# ---------------------------
# Utility functions
# ---------------------------


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def build_prompt(history, persona_instruction, current_user_message):
    pieces = []
    if persona_instruction:
        pieces.append(persona_instruction.strip())
    for turn in history:
        pieces.append(f"User: {turn['user']}")
        pieces.append(f"Bot: {turn['bot']}")
    pieces.append(f"User: {current_user_message}")
    pieces.append("Bot:")
    prompt = "\n".join(pieces)
    # trim if too long
    if len(prompt) > 2500:
        trimmed = []
        for turn in history[-6:]:
            trimmed.append(f"User: {turn['user']}")
            trimmed.append(f"Bot: {turn['bot']}")
        if persona_instruction:
            trimmed.insert(0, persona_instruction.strip())
        trimmed.append(f"User: {current_user_message}")
        trimmed.append("Bot:")
        prompt = "\n".join(trimmed)
    return prompt


def generate_response(prompt, max_new_tokens=150, do_sample=True, temperature=0.7):
    inputs = tokenizer.encode(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(
            inputs,
            max_length=min(inputs.shape[1] + max_new_tokens, 2048),
            do_sample=do_sample,
            temperature=temperature,
            top_p=0.9,
            top_k=50,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    decoded = tokenizer.decode(out[0], skip_special_tokens=True)
    marker = "Bot:"
    if marker in decoded:
        last = decoded.rsplit(marker, 1)[-1].strip()
    else:
        if decoded.startswith(prompt):
            last = decoded[len(prompt) :].strip()
        else:
            last = decoded.strip()
    if "User:" in last:
        last = last.split("User:")[0].strip()
    return last


# ---------------------------
# Persona helpers
# ---------------------------


def persona_instruction_for(name):
    name = name.lower()
    if name == "roastbot":
        return (
            "You are RoastBot. Reply with short, witty, humorous, sarcastic roasts. "
            "Keep it playful, not abusive."
        )
    if name == "shakespearebot":
        return (
            "You are ShakespeareBot. Answer in Early Modern English (Shakespeare-style prose). "
            "Use 'thou', 'thee', and poetic phrasing."
        )
    if name == "emoji translator":
        return "You are Emoji Translator Bot. Convert the user's message into emoji-speak."
    if name == "bard + roast (fun)":
        return (
            "You are BardRoast: combine Shakespearean style with gentle roasts. "
            "Short, witty, and old-English."
        )
    if name == "poetbot":
        return (
            "You are PoetBot. Always reply in short poetic verses, "
            "with rhyme, rhythm, and beauty."
        )
    return "You are a helpful assistant."


EMOJI_MAP = {
    "happy": "😊",
    "sad": "😢",
    "love": "❤️",
    "food": "🍽️",
    "pizza": "🍕",
    "ok": "👌",
    "yes": "👍",
    "no": "👎",
    "hello": "👋",
    "thanks": "🙏",
    "lol": "😂",
    "money": "💰",
    "angry": "😠",
    "fire": "🔥",
    "cool": "😎",
    "study": "📚",
    "sleep": "😴",
    "party": "🎉",
    "dog": "🐶",
    "cat": "🐱",
    "work": "💼",
    "time": "⏰",
    "book": "📖",
    "music": "🎵",
    "run": "🏃",
}


def to_emoji_speak(text: str) -> str:
    words = text.strip().split()
    out = []
    for w in words:
        key = w.lower().strip(".,!?;:")
        emoji = EMOJI_MAP.get(key)
        if emoji:
            out.append(emoji)
        else:
            replaced = False
            for k in EMOJI_MAP:
                if k in key and len(key) > len(k):
                    out.append(EMOJI_MAP[k])
                    replaced = True
                    break
            if not replaced:
                out.append(w)
    return " ".join(out)


# ---------------------------
# Streamlit UI
# ---------------------------
st.set_page_config(page_title="Persona ChatBot", layout="wide")
st.title("🗣️ Persona ChatBot (Streamlit)")
st.write("Chatbot with memory and multiple personas.")

with st.sidebar:
    st.header("Settings")
    persona = st.selectbox(
        "Select persona",
        [
            "Neutral Assistant",
            "RoastBot",
            "ShakespeareBot",
            "Emoji Translator",
            "Bard + Roast (Fun)",
            "PoetBot",
        ],
        index=0,
    )
    temp = st.slider("Creativity (temperature)", 0.1, 1.2, 0.7, 0.05)
    max_tokens = st.slider("Max tokens", 50, 400, 150, 10)
    if st.button("Clear conversation"):
        st.session_state.clear()
        st.experimental_rerun()

if "history" not in st.session_state:
    st.session_state.history = []

st.subheader("Conversation")
if not st.session_state.history:
    st.info("No messages yet. Type below to start!")
else:
    for turn in st.session_state.history:
        st.markdown(f"**You ({turn['time_user']})**")
        st.markdown(f"> {turn['user']}")
        st.markdown(f"**{turn['persona_label']} ({turn['time_bot']})**")
        st.markdown(textwrap.indent(turn['bot'], "  "))
        st.markdown("---")

user_input = st.text_area("Your message", key="user_input", height=100)
if st.button("Send") and user_input.strip():
    user_text = user_input.strip()
    persona_instruction = persona_instruction_for(persona)
    if persona.lower() == "emoji translator":
        bot_reply = to_emoji_speak(user_text)
    else:
        prompt = build_prompt(
            [{"user": h["user"], "bot": h["bot"]} for h in st.session_state.history],
            persona_instruction,
            user_text,
        )
        with st.spinner("Thinking..."):
            generated = generate_response(
                prompt, max_new_tokens=max_tokens, do_sample=True, temperature=temp
            )
        bot_reply = generated.strip()

    st.session_state.history.append(
        {
            "user": user_text,
            "bot": bot_reply,
            "time_user": now_str(),
            "time_bot": now_str(),
            "persona_label": persona,
        }
    )
    st.session_state.user_input = ""
    st.experimental_rerun()

st.markdown("---")
st.caption("Chatbot demo with personas. Built using Streamlit + Hugging Face.")
