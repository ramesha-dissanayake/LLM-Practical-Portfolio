
import subprocess
import time
import platform
from datetime import datetime
from pathlib import Path

import pyautogui
import pygetwindow as gw

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage


# 1. Initialize the local language model.
llm = ChatOllama(model="llama3.2:3b", temperature=0)


# 2. TOOL 1: Windows Calculator
@tool
def open_calculator(expression: str) -> str:
    """Open Windows Calculator and enter a mathematical expression."""

    # Validate the expression.
    allowed = set("0123456789+-*/. ")

    if not expression or not all(c in allowed for c in expression):
        return "ERROR: Invalid mathematical expression."

    try:
        # Open Calculator and locate its window.
        subprocess.Popen("calc.exe")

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

        # Activate Calculator and clear previous calculations.
        if window.isMinimized:
            window.restore()

        window.activate()
        time.sleep(1)

        clear_x = window.left + int(window.width * 0.625)
        clear_y = window.top + int(window.height * 0.45)

        pyautogui.click(clear_x, clear_y)
        time.sleep(0.5)

        # Enter the expression and execute it.
        pyautogui.write(expression, interval=0.2)
        pyautogui.press("enter")
        time.sleep(1)

        return f"Expression entered into Calculator: {expression}"

    except Exception as error:
        return f"ERROR: {error}"


# 3. TOOL 2: Current Date and Time
@tool
def get_date_time() -> str:
    """Retrieve the current local date and time."""

    # Read and format the system's current date and time.
    now = datetime.now()
    return now.strftime("%Y-%m-%d %H:%M:%S")


# 4. TOOL 3: Windows Notepad
@tool
def write_notepad(text: str) -> str:
    """Open Windows Notepad and write user-provided text."""

    try:
        # Launch Notepad.
        subprocess.Popen(["notepad.exe"])
        time.sleep(2)

        # Find the Notepad application window.
        windows = gw.getWindowsWithTitle("Notepad")

        if not windows:
            return "ERROR: Notepad window not found."

        window = windows[0]

        # Activate Notepad before typing.
        if window.isMinimized:
            window.restore()

        window.activate()
        time.sleep(1)

        # Click inside the editor and type the text.
        pyautogui.click(
            window.left + window.width // 2,
            window.top + window.height // 3
        )

        pyautogui.write(text, interval=0.05)

        return f"Text entered into Notepad: {text}"

    except Exception as error:
        return f"ERROR: {error}"


# 5. TOOL 4: File Search
@tool
def search_files(directory: str, name: str = "",
                 extension: str = "") -> str:
    """Search files by name or extension in a specified directory."""

    # Check whether the directory exists.
    folder = Path(directory)

    if not folder.is_dir():
        return "ERROR: Directory not found."

    if not name and not extension:
        return "ERROR: Provide a filename or extension."

    # Normalize the extension for comparison.
    extension = extension.lower().lstrip(".")
    matches = []

    # Search files within the directory and its subfolders.
    for file in folder.rglob("*"):
        if not file.is_file():
            continue

        if name and name.lower() not in file.name.lower():
            continue

        if extension and file.suffix.lower() != f".{extension}":
            continue

        matches.append(str(file))

        # Limit the output to ten matching files.
        if len(matches) >= 10:
            break

    if not matches:
        return "No matching files found."

    return "\n".join(matches)


# 6. TOOL 5: File Creation
@tool
def create_text_file(directory: str, filename: str,
                     content: str) -> str:
    """Create a text file with the user's specified content."""

    # Validate the destination folder.
    folder = Path(directory)

    if not folder.is_dir():
        return "ERROR: Directory not found."

    # Accept a filename rather than a full path.
    if Path(filename).name != filename:
        return "ERROR: Invalid filename."

    if not filename.lower().endswith(".txt"):
        return "ERROR: Only .txt files are supported."

    file_path = folder / filename

    try:
        # Create the file without overwriting existing files.
        with open(file_path, "x", encoding="utf-8") as file:
            file.write(content)

        return f"File created successfully: {file_path}"

    except FileExistsError:
        return "ERROR: File already exists."

    except Exception as error:
        return f"ERROR: {error}"


# 7. TOOL 6: System Information
@tool
def get_system_info() -> str:
    """Retrieve operating system, processor and RAM information."""

    # Retrieve OS and processor details.
    os_name = platform.platform()
    processor = platform.processor()

    # Ask Windows for installed physical memory.
    command = (
        "(Get-CimInstance Win32_ComputerSystem)"
        ".TotalPhysicalMemory"
    )

    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-Command", command],
            capture_output=True,
            text=True,
            timeout=20
        )

        # Convert memory from bytes into gigabytes.
        memory_bytes = int(result.stdout.strip())
        memory_gb = memory_bytes / (1024 ** 3)
        memory = f"{memory_gb:.2f} GB"

    except (ValueError, OSError, subprocess.TimeoutExpired):
        memory = "Unavailable"

    return (
        f"Operating System: {os_name}\n"
        f"Processor: {processor}\n"
        f"RAM: {memory}"
    )


# 8. Register all six tools with the LLM.
tools = [
    open_calculator,
    get_date_time,
    write_notepad,
    search_files,
    create_text_file,
    get_system_info
]

tool_map = {tool.name: tool for tool in tools}
agent = llm.bind_tools(tools)


# 9. Define the agent's instructions.
system_prompt = """
You are a Windows desktop AI assistant.

You have six tools:
1. Windows Calculator
2. Current Date and Time
3. Windows Notepad
4. File Search
5. File Creation
6. System Information

Select the appropriate tool for the user's request.
Use tools for calculations and requested actions.
Do not invent tool results or claim actions succeeded without tool confirmation.
If a tool fails, explain the error.
Keep final responses concise.
"""


# 10. Implement the agent execution loop.
def run_agent(question):
    # Start the conversation with instructions and the user's request.
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=question)
    ]

    for step in range(4):
        # Ask the LLM to respond or select a tool.
        response = agent.invoke(messages)
        messages.append(response)

        # Return the final answer if no tool was selected.
        if not response.tool_calls:
            return response.content

        # Execute each requested tool.
        for call in response.tool_calls:
            print(f"\n[TOOL SELECTED] {call['name']}")
            print(f"[EXECUTING] {call['name']}")

            selected_tool = tool_map.get(call["name"])

            if selected_tool is None:
                result = "ERROR: Unknown tool."
            else:
                result = selected_tool.invoke(call["args"])

            print(f"[TOOL RESULT] {result}")

            # Send the result back to the language model.
            messages.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=call["id"]
                )
            )

    return "Agent could not complete the request."


# 11. Start the interactive agent.
if __name__ == "__main__":
    pyautogui.FAILSAFE = True

    print("===================================")
    print("       MULTI-TOOL AI AGENT")
    print("===================================")
    print("Type 'exit' to quit.")

    while True:
        question = input("\nYou: ").strip()

        if question.lower() in ["exit", "quit"]:
            break

        if not question:
            continue

        answer = run_agent(question)
        print(f"\nAgent: {answer}")
