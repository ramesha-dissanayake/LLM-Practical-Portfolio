
import subprocess
import time
import pyautogui
import pygetwindow as gw

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage


# 1. Initialize the local LLM.
llm = ChatOllama(model="llama3.2:3b", temperature=0)


# 2. Create the Windows Calculator tool.
@tool
def open_calculator(expression: str) -> str:
    """Open Windows Calculator and enter a mathematical expression."""

    # Allow only basic mathematical expressions.
    allowed = set("0123456789+-*/. ")

    if not expression or not all(c in allowed for c in expression):
        return "ERROR: Invalid mathematical expression."

    print("[EXECUTING] Opening Windows Calculator...")

    # Launch Windows Calculator.
    subprocess.Popen("calc.exe")

    # Find the Calculator window, allowing time for it to open.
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

    try:
        # Restore and activate the Calculator window.
        if window.isMinimized:
            window.restore()

        window.activate()
        time.sleep(1)

        # Click the C button to give Calculator focus and clear it.
        # These proportions are for Windows Calculator Standard mode.
        clear_x = window.left + int(window.width * 0.625)
        clear_y = window.top + int(window.height * 0.45)

        pyautogui.click(clear_x, clear_y)
        time.sleep(0.5)

        # Type the expression and press Enter.
        pyautogui.write(expression, interval=0.2)
        pyautogui.press("enter")
        time.sleep(1)

        print("[EXECUTED] Expression sent to Calculator.")
        return f"Entered {expression} into Windows Calculator."

    except Exception as error:
        return f"ERROR: Calculator automation failed: {error}"


# 3. Register the Calculator tool with the LLM.
tools = [open_calculator]
tool_map = {tool.name: tool for tool in tools}
agent = llm.bind_tools(tools)


# 4. Provide instructions for selecting and using the tool.
system_prompt = """
You are a desktop calculator assistant.

When the user requests a calculation:
1. Always call the open_calculator tool.
2. Pass the mathematical expression to the tool.
3. Wait for the tool result.
4. Briefly report the result of the tool execution.

Never calculate independently.
Never claim the calculation succeeded if the tool reports an error.
"""


# 5. Execute the agent and handle tool calls.
def run_agent(question):
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=question)
    ]

    for step in range(3):
        response = agent.invoke(messages)
        messages.append(response)

        # Return the final response when no tools are requested.
        if not response.tool_calls:
            return response.content

        # Execute each tool requested by the model.
        for call in response.tool_calls:
            print(f"[TOOL SELECTED] {call['name']}")
            print(f"[TOOL ARGUMENTS] {call['args']}")

            selected_tool = tool_map.get(call["name"])

            if selected_tool is None:
                result = "ERROR: Unknown tool."
            else:
                result = selected_tool.invoke(call["args"])

            print(f"[TOOL RESULT] {result}")

            # Send the tool's output back to the LLM.
            messages.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=call["id"]
                )
            )

    return "Agent could not complete the request."


# 6. Start the interactive agent.
if __name__ == "__main__":
    pyautogui.FAILSAFE = True

    print("================================")
    print("       CALCULATOR AI AGENT")
    print("================================")

    while True:
        question = input("\nYou: ").strip()

        if question.lower() in ["exit", "quit"]:
            break

        if not question:
            continue

        answer = run_agent(question)
        print(f"\nAgent: {answer}")
