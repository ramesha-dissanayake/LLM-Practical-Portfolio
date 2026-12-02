
import sqlite3
import subprocess
import time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

import pyautogui
import pygetwindow as gw

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    ToolMessage
)

# Reuse our existing RAG retrieval function.
from rag_pipeline import search_university

# Import the Google Calendar tools.
from calendar_tools import get_today_events, create_calendar_event


# 1. Configure the LLM and database.
llm = ChatOllama(model="llama3.2:3b", temperature=0)

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "student_memory.db"

TIME_ZONE = ZoneInfo("Asia/Colombo")


# 2. TOOL 1: Windows Calculator
@tool
def open_calculator(expression: str) -> str:
    """Open Windows Calculator and execute a mathematical expression."""

    # Validate the calculation.
    allowed = set("0123456789+-*/. ")

    if not expression or not all(c in allowed for c in expression):
        return "ERROR: Invalid mathematical expression."

    try:
        # Open Calculator and find its window.
        subprocess.Popen(["calc.exe"])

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

        # Restore and activate Calculator.
        if window.isMinimized:
            window.restore()

        window.activate()
        time.sleep(1)

        # Clear previous calculations.
        clear_x = window.left + int(window.width * 0.625)
        clear_y = window.top + int(window.height * 0.45)

        pyautogui.click(clear_x, clear_y)
        time.sleep(0.5)

        # Enter the expression and execute it.
        pyautogui.write(expression, interval=0.2)
        pyautogui.press("enter")
        time.sleep(1)

        return f"Expression sent to Windows Calculator: {expression}"

    except Exception as error:
        return f"ERROR: Calculator failed: {error}"


# 3. TOOL 2: SQLite Memory Search
@tool
def search_student_memory(key: str) -> str:
    """Retrieve a previously saved student fact from SQLite."""

    # Check that the Part B memory database exists.
    if not DB_PATH.exists():
        return "ERROR: Student memory database not found."

    key = key.strip().lower()

    if not key:
        return "ERROR: Memory key cannot be empty."

    # Search for the requested memory.
    try:
        with sqlite3.connect(DB_PATH) as connection:
            cursor = connection.execute(
                "SELECT value FROM student_memory WHERE key = ?",
                (key,)
            )

            result = cursor.fetchone()

    except sqlite3.Error as error:
        return f"ERROR: Memory search failed: {error}"

    if result:
        return f"{key}: {result[0]}"

    return f"No saved memory found for '{key}'."


# 4. TOOL 3: University RAG Search
@tool
def search_university_documents(question: str) -> str:
    """Retrieve relevant university information from indexed PDFs."""

    # Validate the question before retrieval.
    if not question.strip():
        return "ERROR: Question cannot be empty."

    # Search the existing ChromaDB knowledge base.
    return search_university(question)


# 5. Register all five tools.
tools = [
    open_calculator,
    search_student_memory,
    search_university_documents,
    get_today_events,
    create_calendar_event
]

tool_map = {tool.name: tool for tool in tools}
agent = llm.bind_tools(tools)


# 6. Define the agent's instructions.
system_prompt = f"""
You are a helpful University AI Assistant.

Current local date and time:
{datetime.now(TIME_ZONE).strftime('%Y-%m-%d %H:%M')}
Timezone: Asia/Colombo

Available tools:
1. open_calculator - Perform mathematical calculations.
2. search_student_memory - Retrieve saved student information.
3. search_university_documents - Search university documents.
4. get_today_events - Retrieve today's Google Calendar events.
5. create_calendar_event - Create Google Calendar events.

Rules:
- Select the appropriate tool for the user's request.
- Use RAG for university questions and cite [Source N].
- Never invent university information or tool results.
- Use Google Calendar tools for calendar requests.
- Use Sri Lankan local time for calendar events.
- Event times must use YYYY-MM-DDTHH:MM.
- Ask for missing event details instead of inventing them.
- Creating an event requires user approval.
- Explain tool errors clearly.
- Keep responses short and helpful.
"""


# 7. Execute the agent's requested tools.
def run_agent(question, messages):

    # Add the user's message to conversation history.
    messages.append(HumanMessage(content=question))

    for step in range(6):

        # Ask the LLM to respond or select tools.
        response = agent.invoke(messages)
        messages.append(response)

        # Return the final answer when no tool is requested.
        if not response.tool_calls:
            return response.content

        for call in response.tool_calls:
            tool_name = call["name"]
            arguments = call["args"]

            print(f"\n[TOOL SELECTED] {tool_name}")

            selected_tool = tool_map.get(tool_name)

            if selected_tool is None:
                result = "ERROR: Unknown tool."

            else:
                # 8. Ask for approval before creating an event.
                if tool_name == "create_calendar_event":

                    print("\n[APPROVAL REQUIRED]")
                    print(f"Event: {arguments.get('title')}")
                    print(f"Start: {arguments.get('start_time')}")
                    print(f"End: {arguments.get('end_time')}")

                    approval = input(
                        "Create this calendar event? (yes/no): "
                    ).strip().lower()

                    if approval != "yes":
                        result = "Event creation cancelled by user."

                    else:
                        # Execute the requested tool after approval.
                        try:
                            result = selected_tool.invoke(arguments)
                        except Exception as error:
                            result = f"ERROR: {error}"

                else:
                    # Execute the other tools immediately.
                    try:
                        result = selected_tool.invoke(arguments)
                    except Exception as error:
                        result = f"ERROR: {error}"

            # Display the tool result.
            if result.startswith("ERROR:"):
                print(f"[FAILED] {result}")
            else:
                print(f"[TOOL RESULT] {result}")

            # Send the result back to the language model.
            messages.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=call["id"]
                )
            )

    return "Agent could not complete the request."


# 9. Start the interactive AI agent.
if __name__ == "__main__":

    pyautogui.FAILSAFE = True

    # Preserve conversation history for the current session.
    messages = [SystemMessage(content=system_prompt)]

    print("===================================")
    print("      UNIVERSITY AI AGENT")
    print("===================================")
    print("Calculator | Memory | RAG | Google Calendar")
    print("Type 'exit' to quit.")

    while True:
        question = input("\nYou: ").strip()

        if question.lower() in ["exit", "quit"]:
            break

        if not question:
            continue

        answer = run_agent(question, messages)
        print(f"\nAgent: {answer}")
