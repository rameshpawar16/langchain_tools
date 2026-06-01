from dotenv import load_dotenv
from langchain_groq import ChatGroq
import os
from pathlib import Path
from langchain_core.messages import HumanMessage, AIMessage
import langchain


# Load .env from the exact file location
env_path = Path(__file__).parent / '.env'
load_dotenv(dotenv_path=env_path, override=True)
groq_api_key = os.getenv("GROQ_API_KEY")


llm = ChatGroq(groq_api_key=groq_api_key, model="llama-3.3-70b-versatile")

memory = []
while True:
    user_input = input("You: ")
    memory.append(HumanMessage(content=user_input))
    if user_input.lower() == "exit":
        break

    response = llm.invoke(memory)
    memory.append(AIMessage(content=response.content))
    print("Bot:", response.content)