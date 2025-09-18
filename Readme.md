# 🎭 Persona ChatBot (Streamlit)

A simple chatbot built with **Streamlit** and **Hugging Face Transformers** that can switch between fun personas.  
The chatbot remembers previous conversation turns while the app is running.

---

## ✨ Features

- **Multiple Personas**:
  - 🤖 Neutral Assistant – a normal helpful chatbot
  - 🔥 RoastBot – gives witty, sarcastic roasts
  - 🎭 ShakespeareBot – replies in Shakespeare-style old English
  - 😎 Emoji Translator – converts text into emoji-speak
  - 🪷 PoetBot – replies in short poetic verses

- **Conversation memory** (uses `st.session_state`)
- **Clean UI** using Streamlit
- **Clear memory** button

---

## 🛠️ Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/<your-username>/persona-chatbot.git
cd persona-chatbot
pip install -r requirements.txt

🚀 Usage

Run the chatbot with:
streamlit run streamlit_chatbot.py

Project Structure
persona-chatbot/
│
├── streamlit_chatbot.py   # Main chatbot app
├── requirements.txt       # Dependencies
└── README.md              # Documentation

Requirements

Python 3.8+

Streamlit

Transformers

Torch

Sentencepiece

Install them via:
pip install -r requirements.txt

License

MIT License – free to use and modify.