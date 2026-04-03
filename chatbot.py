import streamlit as st
from groq import Groq
import PyPDF2
import time
import base64
import os

# Works both locally and on Streamlit Cloud
api_key = st.secrets["GROQ_API_KEY"]
client = Groq(api_key=api_key, timeout=60.0)
st.set_page_config(page_title="ChatAI", page_icon="🤖", layout="wide")

# ── Session State ────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pdf_text" not in st.session_state:
    st.session_state.pdf_text = ""
if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = ""
if "image_data" not in st.session_state:
    st.session_state.image_data = ""
if "image_type" not in st.session_state:
    st.session_state.image_type = ""
if "image_name" not in st.session_state:
    st.session_state.image_name = ""

# ── Sidebar ──────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🤖 ChatAI")
    st.markdown("---")

    uploaded_pdf = st.file_uploader("📄 Upload PDF", type="pdf")
    if uploaded_pdf:
        reader = PyPDF2.PdfReader(uploaded_pdf)
        pdf_text = ""
        for page in reader.pages:
            pdf_text += page.extract_text()
        st.session_state.pdf_text = pdf_text[:3000]
        st.session_state.pdf_name = uploaded_pdf.name
        st.success(f"✅ {uploaded_pdf.name}")

    uploaded_image = st.file_uploader("🖼️ Upload Image", type=["png", "jpg", "jpeg", "webp"])
    if uploaded_image:
        st.image(uploaded_image, width=200)
        image_bytes = uploaded_image.read()
        image_data = base64.b64encode(image_bytes).decode("utf-8")
        st.session_state.image_data = image_data
        st.session_state.image_type = uploaded_image.type
        st.session_state.image_name = uploaded_image.name
        st.success(f"✅ {uploaded_image.name}")

    st.markdown("---")

    if st.button("🗑️ Clear Chat", key="clear_chat_btn"):
        st.session_state.messages = []
        st.session_state.pdf_text = ""
        st.session_state.pdf_name = ""
        st.session_state.image_data = ""
        st.session_state.image_type = ""
        st.session_state.image_name = ""
        st.rerun()

    if st.session_state.messages:
        chat_export = ""
        for msg in st.session_state.messages:
            role = "You" if msg["role"] == "user" else "ChatAI"
            chat_export += f"{role}:\n{msg['content']}\n\n"
        st.download_button(
            label="💾 Download Chat",
            data=chat_export,
            file_name="chat_history.txt",
            mime="text/plain",
            key="download_chat_btn"
        )

    st.markdown("---")
    st.markdown("<small style='color:gray'>Powered by Groq + LLaMA 3</small>", unsafe_allow_html=True)

# ── Styles ───────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #212121; }
    .stChatMessage { background-color: #2d2d2d; border-radius: 12px; padding: 10px; margin: 5px 0; }
    section[data-testid="stSidebar"] { background-color: #171717; }
    section[data-testid="stSidebar"] * { color: #ffffff; }
</style>
""", unsafe_allow_html=True)

if not st.session_state.messages:
    st.markdown("""
    <div style='text-align:center; padding: 80px 0 40px 0;'>
        <h1 style='color:white; font-size: 2.5rem;'>🤖 ChatAI</h1>
        <p style='color: #888; font-size: 1.1rem;'>Your personal AI assistant</p>
        <p style='color: #555; font-size: 0.9rem;'>Upload a PDF or Image from the sidebar, or just start chatting!</p>
    </div>
    """, unsafe_allow_html=True)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Message ChatAI..."):

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):

            has_image = bool(st.session_state.image_data)
            has_pdf = bool(st.session_state.pdf_text)

            if has_image:
                api_messages = [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{st.session_state.image_type};base64,{st.session_state.image_data}"
                                }
                            },
                            {"type": "text", "text": prompt}
                        ]
                    }
                ]
                model = "meta-llama/llama-4-scout-17b-16e-instruct"

            elif has_pdf:
                system_msg = f"""You are a helpful AI assistant.
The user has uploaded a PDF. Answer questions based on it.
If the answer is not in the PDF, say 'I could not find this in the PDF.'

PDF CONTENT:
{st.session_state.pdf_text}"""
                api_messages = [
                    {"role": "system", "content": system_msg}
                ] + [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.messages
                ]
                model = "llama-3.1-8b-instant"

            else:
                api_messages = [
                    {"role": "system", "content": "You are a helpful AI assistant like ChatGPT. Be concise, clear and friendly."}
                ] + [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.messages
                ]
                model = "llama-3.1-8b-instant"

            for attempt in range(3):
                try:
                    response = client.chat.completions.create(
                        model=model,
                        messages=api_messages,
                        max_tokens=500
                    )
                    reply = response.choices[0].message.content
                    st.markdown(reply)
                    st.session_state.messages.append({"role": "assistant", "content": reply})
                    break
                except Exception as e:
                    if attempt < 2:
                        st.warning(f"Retrying... ({attempt + 2}/3)")
                        time.sleep(2)
                    else:
                        st.error(f"❌ Error: {str(e)}")