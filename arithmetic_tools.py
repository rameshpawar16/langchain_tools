from dotenv import load_dotenv
from langchain_groq import ChatGroq
import os
from pathlib import Path
from langchain_core.messages import HumanMessage, AIMessage
import langchain
from langchain_core.tools import tool

@tool
def add_numbers(a: int, b: int) -> int:
    """Add two numbers together."""
    return a + b

@tool
def subtract_numbers(a: int, b: int) -> int:
    """Subtract the second number from the first."""
    return a - b

@tool
def multiply_numbers(a: int, b: int) -> int:
    """Multiply two numbers together."""
    return a * b

@tool
def divide_numbers(a: int, b: int) -> float:
    """Divide the first number by the second. Raises an error if the second number is zero."""
    if b == 0:
        raise ValueError("Cannot divide by zero.")
    return a / b


# Load .env from the exact file location
env_path = Path(__file__).parent / '.env'
load_dotenv(dotenv_path=env_path, override=True)
groq_api_key = os.getenv("GROQ_API_KEY")
llm = ChatGroq(groq_api_key=groq_api_key, model="llama-3.3-70b-versatile")

toolss = [add_numbers, subtract_numbers, multiply_numbers, divide_numbers]
llm_with_tools = llm.bind_tools(toolss)

# print(add_numbers.invoke({"a": a, "b": b}))  # Should print 8
while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        break

    response = llm_with_tools.invoke(user_input)
    if response.tool_calls:
        tool_call = response.tool_calls[0]

        tool_map = {
            "add_numbers": add_numbers,
            "subtract_numbers": subtract_numbers,
            "multiply_numbers": multiply_numbers,
            "divide_numbers": divide_numbers
        }

        tool_name = tool_call["name"]
        tool_args = tool_call["args"]

        result = tool_map[tool_name].invoke(tool_args)

        print("Bot-1:", result)

    else:
        print("Bot-2:", response.content)
        
        
        

# You: what is the final answer of adding 5 to 100 and subtracting 50 then dividing by 5?        