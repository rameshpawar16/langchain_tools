from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
import os
from pathlib import Path


env_path = Path(__file__).parent / '.env'
load_dotenv(dotenv_path=env_path, override=True)
# ---------------- TOOLS ---------------- #

@tool
def add_numbers(a: int, b: int) -> int:
    """Add two numbers together."""
    return a + b


@tool
def subtract_numbers(a: int, b: int) -> int:
    """Subtract second number from first."""
    return a - b


@tool
def multiply_numbers(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b


@tool
def divide_numbers(a: int, b: int) -> float:
    """Divide first number by second."""
    if b == 0:
        raise ValueError("Cannot divide by zero")
    return a / b


# ---------------- LLM ---------------- #

llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.3-70b-versatile"
)

tools = [
    add_numbers,
    subtract_numbers,
    multiply_numbers,
    divide_numbers
]

llm_with_tools = llm.bind_tools(tools)

tool_map = {
    "add_numbers": add_numbers,
    "subtract_numbers": subtract_numbers,
    "multiply_numbers": multiply_numbers,
    "divide_numbers": divide_numbers
}


# ---------------- CHAT LOOP ---------------- #

while True:

    user_input = input("You: ")

    if user_input.lower() == "exit":
        break

    response = llm_with_tools.invoke(user_input)

    # If tool call exists
    if response.tool_calls:

        tool_call = response.tool_calls[0]

        tool_name = tool_call["name"]
        tool_args = tool_call["args"]

        result = tool_map[tool_name].invoke(tool_args)

        verification_prompt = f"""
                    User Question:
                    {user_input}

                    Tool Used:
                    {tool_name}

                    Arguments:
                    {tool_args}

                    Calculated Result:
                    {result}

                    Check whether this result correctly answers
                    the user's question.

                    If correct, explain briefly.
                    If incorrect, provide the correct answer.
                    """

        final_response = llm.invoke(
            [HumanMessage(content=verification_prompt)]
        )

        print("Bot-1:", final_response.content)

    else:
        print("Bot-2:", response.content)