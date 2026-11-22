# app.py
import streamlit as st
import time
from src.agent.agent import SupportAgent
from src.voice.gnani_voice import VoiceAgent
from src.config import PATHS

st.set_page_config(page_title="ZentroMart VoiceOps", page_icon="🛒", layout="centered")
st.title("🛒 ZentroMart VoiceOps Assistant")
st.markdown("Speak or type your issue. I can handle order lookups, refunds, and policy questions.")

# --- Initialize Session State ---
# This ensures we don't reload the ML models on every interaction
if "messages" not in st.session_state:
    st.session_state.messages = []
    
if "agent" not in st.session_state:
    with st.spinner("Loading AI Agent..."):
        st.session_state.agent = SupportAgent()
        st.session_state.voice = VoiceAgent()

# --- Display Chat History ---
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "audio" in message and message["audio"]:
            st.audio(message["audio"], format="audio/wav")

# --- Helper Function to Process Messages ---
def process_message(user_text):
    # 1. Add user message to UI and state
    st.session_state.messages.append({"role": "user", "content": user_text})
    with st.chat_message("user"):
        st.markdown(user_text)

    # 2. Get Agent Response
    with st.spinner("Agent is thinking..."):
        reply = st.session_state.agent.chat(user_text)
        
        # 3. Generate TTS
        reply_audio_name = f"reply_{int(time.time())}.wav"
        reply_audio_path = st.session_state.voice.synthesize(reply, reply_audio_name)
        
    # 4. Add assistant message to UI and state
    st.session_state.messages.append({
        "role": "assistant", 
        "content": reply, 
        "audio": str(reply_audio_path) if reply_audio_path else None
    })
    with st.chat_message("assistant"):
        st.markdown(reply)
        if reply_audio_path:
            st.audio(str(reply_audio_path), format="audio/wav")

# --- Voice Input ---
# Note: st.audio_input returns a file-like object
audio_value = st.audio_input("Record a voice message")
if audio_value:
    # Save to a temp file
    temp_audio_path = PATHS.outputs / "temp_user_input.wav"
    with open(temp_audio_path, "wb") as f:
        f.write(audio_value.getbuffer())
        
    with st.spinner("Transcribing audio..."):
        user_text = st.session_state.voice.transcribe(str(temp_audio_path))
        
    if user_text:
        process_message(user_text)
    else:
        st.error("Could not understand the audio. Please try again.")

# --- Text Input (Fallback) ---
if prompt := st.chat_input("Or type your message here..."):
    process_message(prompt)
