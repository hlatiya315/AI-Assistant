from huggingface_hub import InferenceClient
import os
from dotenv import load_dotenv

# Get Hugging Face API token from environment variable
load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")  # set it before running: set HF_TOKEN=your_token
HF_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"

client = InferenceClient(token=HF_TOKEN)

# Keep track of chat history so model has context
chat_history = [
    {"role": "system", "content": "You are a helpful AI desktop assistant."}
]

def chat_with_ai(user_input: str) -> str:
    global chat_history

    # Add user message to history
    chat_history.append({"role": "user", "content": user_input})

    try:
        # Get model response
        response = client.chat_completion(
            model=HF_MODEL,
            messages=chat_history,
            max_tokens=200,
            temperature=0.7
        )

        # Extract reply text
        ai_reply = response.choices[0].message["content"]

        # Add assistant reply to history
        chat_history.append({"role": "assistant", "content": ai_reply})

        return ai_reply

    except Exception as e:
        return f"[Error: {e}]"
