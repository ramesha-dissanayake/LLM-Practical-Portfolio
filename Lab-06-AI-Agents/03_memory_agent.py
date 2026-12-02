
import sqlite3
import subprocess
import time
from pathlib import Path

import pyautogui
import pygetwindow as gw

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    ToolMessage
)


# 1. Configure the language model and SQLite database.
llm = ChatOllama(model="llama3.2:3b", temperature=0)

# Store the database in the same folder as this Python file.
DB_PATH = Path(__file__).parent / "student_memory.db"


# 2. Create the memory database.
def initialize_database():
    # Create the table if it does not already exist.
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS student_memory (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
        """)


# 3. TOOL 1: Calculator
@tool
def open_calculator(expression: str) -> str:
    """Open Windows Calculator and enter a mathematical expression."""

    # Validate the mathematical expression.
    allowed = set("0123456789+-*/. ")

    if not expression or not all(c in allowed for c in expression):
        return "ERROR: Invalid mathematical expression."

    try:
        # Launch Windows Calculator.
        subprocess.Popen("calc.exe")

        # Find the Calculator window.
        window = None

        for attempt in range(10):
            windows = [
                w for w in gw.getWindowsWithTitle("Calculator")
                if w.title.strip() == "Calculator"
            ]

            if windows:
                window = windows[0]
                break

            time.sleep(0.5)

        if window is None:
            return "ERROR: Calculator window not found."

        # Restore and activate the window.
        if window.isMinimized:
            window.restore()

        window.activate()
        time.sleep(1)

        # Clear the previous calculation.
        clear_x = window.left + int(window.width * 0.625)
        clear_y = window.top + int(window.height * 0.45)

        pyautogui.click(clear_x, clear_y)
        time.sleep(0.5)

        # Enter and execute the expression.
        pyautogui.write(expression, interval=0.2)
        pyautogui.press("enter")
        time.sleep(1)

        return f"Expression entered into Calculator: {expression}"

    except Exception as error:
        return f"ERROR: {error}"


# 4. TOOL 2: Save Student Memory
@tool
def save_student_memory(key: str, value: str) -> str:
    """Save a user fact in long-term memory.
    Example: key='name', value='Alex'.
    """

    # Normalize the memory key for consistent searching.
    key = key.strip().lower()
    value = value.strip()

    if not key or not value:
        return "ERROR: Memory key and value cannot be empty."

    # Insert new information or update an existing fact.
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute("""
            INSERT INTO student_memory (key, value)
            VALUES (?, ?)
            ON CONFLICT(key)
            DO UPDATE SET value = excluded.value
        """, (key, value))

    return f"Saved memory: {key} = {value}"


# 5. TOOL 3: Search Student Memory
@tool
def search_student_memory(key: str) -> str:
    """Retrieve previously stored user information.
    Example: key='name' retrieves the user's name.
    """

    # Normalize the search key.
    key = key.strip().lower()

    # Search SQLite for the requested information.
    with sqlite3.connect(DB_PATH) as connection:
        cursor = connection.execute(
            "SELECT value FROM student_memory WHERE key = ?",
            (key,)
        )
        result = cursor.fetchone()

    # Return the saved value if it exists.
    if result:
        return f"{key}: {result[0]}"

    return f"No saved memory found for '{key}'."


# 6. Register the tools with the LLM.
tools = [
    open_calculator,
    save_student_memory,
    search_student_memory
]

tool_map = {tool.name: tool for tool in tools}
agent = llm.bind_tools(tools)


# 7. Define instructions for the memory-enabled agent.
system_prompt = """
You are a helpful student AI assistant with persistent memory.

Rules:
1. For mathematical calculations, use open_calculator.
2. When the user shares a personal fact to remember,
   use save_student_memory.
3. When the user asks about previously shared information,
   ALWAYS use search_student_memory.
4. Use short, consistent memory keys.
   Examples: name, course, university, preference.
5. Never invent information that is not stored.
6. Do not claim a memory was saved unless the tool confirms it.
7. Keep your answers short and clear.

Examples:
"My name is Alex" -> save_student_memory(key="name", value="Alex")
"What is my name?" -> search_student_memory(key="name")
"""


# 8. Implement the agent execution loop.
def run_agent(question, messages):

    # Add the new user message to conversation history.
    messages.append(HumanMessage(content=question))

    for step in range(4):
        # Ask the LLM to respond or select a tool.
        response = agent.invoke(messages)
        messages.append(response)

        # Return the final answer if no tool was selected.
        if not response.tool_calls:
            return response.content

        # Execute each requested tool.
        for call in response.tool_calls:
            tool_name = call["name"]

            print(f"\n[TOOL SELECTED] {tool_name}")

            selected_tool = tool_map.get(tool_name)

            if selected_tool is None:
                result = "ERROR: Unknown tool."

            else:
                try:
                    result = selected_tool.invoke(call["args"])
                except Exception as error:
                    result = f"ERROR: {error}"

            print(f"[TOOL RESULT] {result}")

            # Return the tool output to the LLM.
            messages.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=call["id"]
                )
            )

    return "Agent could not complete the request."


# 9. Start the memory-enabled agent.
if __name__ == "__main__":

    # Ensure the SQLite database exists.
    initialize_database()

    # Keep conversation history while the program is running.
    messages = [SystemMessage(content=system_prompt)]

    pyautogui.FAILSAFE = True

    print("===================================")
    print("       STUDENT AI MEMORY AGENT")
    print("===================================")
    print("SQLite Memory: Enabled")
    print("Type 'exit' to quit.")

    while True:
        question = input("\nYou: ").strip()

        if question.lower() in ["exit", "quit"]:
            break

        if not question:
            continue

        answer = run_agent(question, messages)
        print(f"\nAgent: {answer}")
