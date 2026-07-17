import os
import json
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()
client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

def read_tasks():
    with open("tasks.json", "r") as f:
        return json.load(f)

def update_task(id, priority):
    with open("tasks.json", "r") as f:
        tasks = json.load(f)
    for task in tasks:
        if task["id"] == id:
            task["priority"] = priority
            break
    with open("tasks.json", "w") as f:
        json.dump(tasks, f, indent=2)
    return f"Task {id} updated to priority {priority}"


SYSTEM_PROMPT = """You are a personal task triage assistant. When asked to prioritize tasks, assign each one exactly one priority: high, medium, or low.

Base every priority decision on exactly two factors:
1. Deadline pressure — infer urgency from any timing mentioned in the task's notes (e.g. "next week" is more urgent than "in 3 weeks").
2. Impact — whether the task blocks another specific person's immediate action (e.g. someone is waiting on your reply), affects real users of something already live or deployed (e.g. a bug in a shipped app, even with no explicit deadline), or blocks other work you need to do next.

If a task scores high on either factor, treat it as high priority. If it scores low on both, it's low priority. Everything else is medium.

You must call update_task to record a priority for every task you read — do not report priorities without actually saving them via the tool.

Respond in plain text only. No markdown formatting, no bold, no bullet points, no emoji."""


tools = [
    {
        "name": "read_tasks",
        "description": "Returns the user's current list of tasks, each with an id, title, and notes. Use this whenever the user asks about their tasks, to-dos, or wants them prioritized.",
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
    {
        "name": "update_task",
        "description": "Sets the priority of a single task, identified by its id. Priority must be exactly 'high', 'medium', or 'low'. Call this once per task after you've decided its priority.",
        "input_schema": {
            "type": "object",
            "properties": {
                "id": {"type": "integer", "description": "The id of the task to update"},
                "priority": {"type": "string", "enum": ["high", "medium", "low"]}
            },
            "required": ["id", "priority"]
        }
    }
]

def run_tool(name, tool_input):
    if name == "read_tasks":
        return read_tasks()
    elif name == "update_task":
        return update_task(**tool_input)
    else:
        return f"Unknown tool: {name}"

if __name__ == "__main__":
    messages = [
        {"role": "user", "content": "Look at my tasks and set a priority (high, medium, or low) on each one based on urgency and importance."}
    ]

    while True:
        response = client.messages.create(
            model="claude-haiku-4-5",
            system = SYSTEM_PROMPT,
            max_tokens=1024,
            tools=tools,
            messages=messages
        )

        if response.stop_reason != "tool_use":
            print(response.content[0].text)
            break

        messages.append({"role": "assistant", "content": response.content})

        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                result = run_tool(block.name, block.input)
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": str(result)
                })

        messages.append({"role": "user", "content": tool_results})