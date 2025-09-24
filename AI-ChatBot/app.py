import streamlit as st
from transformers import pipeline

st.title("🤖 AI Chatbot")

chatbot = pipeline("text-generation", model="microsoft/DialoGPT-small")

user_input = st.text_input("You:", "")

if user_input:
    response = chatbot(user_input, max_length=100, pad_token_id=50256)
    st.write("**Bot:**", response[0]['generated_text'])
