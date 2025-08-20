import os
from fastapi import FastAPI
from pydantic import BaseModel
from chat_hf import chat_with_ai
from tts_hf import text_to_speech_hf
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
HF_TOKEN = os.getenv("HUGGINGFACE_API_TOKEN")
client = InferenceClient(token=HF_TOKEN)

# Store conversation history
conversation_history = []

# FastAPI app
app = FastAPI(title="AI Assistant API")

def format_history():
    """Convert conversation history to a string for context."""
    history_text = ""
    for speaker, text in conversation_history:
        history_text += f"{speaker}: {text}\n"
    return history_text


class UserMessage(BaseModel):
    message: str


@app.post("/chat")
async def chat_endpoint(user_message: UserMessage):
    user_input = user_message.message.strip()

    # Exit condition handled by API
    if user_input.lower() in ["quit", "exit"]:
        return {"response": "Goodbye! 👋"}

    # Save user input to history
    conversation_history.append(("User", user_input))

    # Prepare context with history
    context = format_history()

    # Get AI reply
    ai_reply = chat_with_ai(context)

    # Save AI reply to history
    conversation_history.append(("AI", ai_reply))

    # Speak reply aloud (non-blocking side-effect)
    text_to_speech_hf(ai_reply)

    return {"response": ai_reply, "history": conversation_history}
