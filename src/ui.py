import streamlit as st
import os
import time
from pathlib import Path
from src.agent.agent import SupportAgent
from src.voice.gnani_voice import VoiceAgent
from src.config import PATHS

# Setup page
st.set_page_config(page_title="ZentroMart VoiceOps", page_icon="🛒")
st.title("🛒 ZentroMart VoiceOps Assistant")
st.markdown("Speak or type your issue. I can handle order lookups, refunds, and policy questions.")

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.agent = SupportAgent()
    st.session_state.voice = VoiceAgent()

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "audio" in message and os.path.exists(message["audio"]):
            st.audio(message["audio"], format="audio/wav")

# 1. Audio Input
audio_value = st.audio_input("Record a voice message")
if audio_value:
    # Save the recorded audio temporarily
    temp_audio_path = PATHS.outputs / "temp_user_input.wav"
    with open(temp_audio_path, "wb") as f:
        f.write(audio_value.getbuffer())
        
    with st.spinner("Transcribing audio..."):
        # Use Gnani STT (Assuming your VoiceAgent has a transcribe method)
        # Note: Adjust this based on how gnani_voice.py works
        user_text = st.session_state.voice.transcribe(str(temp_audio_path))
        
    if user_text:
        st.session_state.messages.append({"role": "user", "content": user_text})
        with st.chat_message("user"):
            st.markdown(user_text)
            
        # Process response
        with st.spinner("Agent is thinking..."):
            reply = st.session_state.agent.chat(user_text)
            
            # Generate TTS
            reply_audio_name = f"reply_{int(time.time())}.wav"
            reply_audio_path = PATHS.outputs / reply_audio_name
            st.session_state.voice.synthesize(reply, str(reply_audio_path))
            
        st.session_state.messages.append({
            "role": "assistant", 
            "content": reply, 
            "audio": str(reply_audio_path)
        })
        with st.chat_message("assistant"):
            st.markdown(reply)
            st.audio(str(reply_audio_path), format="audio/wav")
        
# 2. Text Input (Fallback/Chat)
if prompt := st.chat_input("Or type your message here..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
        
    with st.spinner("Agent is thinking..."):
        reply = st.session_state.agent.chat(prompt)
        
        # Generate TTS
        reply_audio_name = f"reply_{int(time.time())}.wav"
        reply_audio_path = PATHS.outputs / reply_audio_name
        st.session_state.voice.synthesize(reply, str(reply_audio_path))
        
    st.session_state.messages.append({
        "role": "assistant", 
        "content": reply, 
        "audio": str(reply_audio_path)
    })
    with st.chat_message("assistant"):
        st.markdown(reply)
        st.audio(str(reply_audio_path), format="audio/wav")