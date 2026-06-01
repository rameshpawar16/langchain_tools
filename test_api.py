from dotenv import load_dotenv
import os

load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

print(f"API Key loaded: {groq_api_key}")
print(f"API Key length: {len(groq_api_key) if groq_api_key else 'None'}")
print(f"Starts with 'gsk_': {groq_api_key.startswith('gsk_') if groq_api_key else False}")

# Try direct API call
from groq import Groq

try:
    client = Groq(api_key=groq_api_key)
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=100
    )
    print("✓ API connection successful!")
    print(f"Response: {response.choices[0].message.content}")
except Exception as e:
    print(f"✗ API Error: {e}")
