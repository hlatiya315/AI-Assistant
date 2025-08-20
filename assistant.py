# assistant.py
import os
import openai
from dotenv import load_dotenv

load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")  # change if you don't have access

# Example system prompt to make assistant "talk like a human"
SYSTEM_PROMPT = (
    "You are Aurora, a friendly helpful desktop assistant. Talk like a natural human: "
    "use short sentences, occasional humor, be empathetic, and avoid robotic phrasing. "
    "When asked for code or instructions, be precise and concise."
)

def chat_reply(conversation_history: list, user_message: str, temperature: float = 0.7):
    """
    conversation_history: list of dicts like {"role":"user"|"assistant","content": "..."}
    user_message: the latest user utterance (string)
    returns assistant reply text
    """
    messages = [{"role":"system", "content": SYSTEM_PROMPT}]
    messages.extend(conversation_history)
    messages.append({"role":"user", "content": user_message})

    resp = openai.ChatCompletion.create(
        model=OPENAI_MODEL,
        messages=messages,
        temperature=temperature,
        max_tokens=800
    )
    # standard OpenAI response shape: resp['choices'][0]['message']['content']
    text = resp["choices"][0]["message"]["content"]
    return text
