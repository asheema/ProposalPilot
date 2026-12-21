
import json

from app.services.llm import llm
from app.config import settings
from app.services.qa_tools import TOOL_SCHEMAS, TOOL_IMPL
from app.db import store


def answer_question(session_id, question):
    session = store.get_session(session_id)

    if not session:
        return "Project session not found."

    if not llm.available:
        return "Groq is not configured. Please check GROQ_API_KEY."

    messages = [
        {
            "role": "system",
            "content": (
                "You are ProposalPilot's client intelligence agent. "
                "Answer the user's question using the uploaded client "
                "transcript and saved client profile. "
                "Use the available tools to retrieve evidence. "
                "Never invent client facts. If information is missing, "
                "clearly say it was not specified. "
                "You must provide the final answer yourself."
            )
        },
        {
            "role": "user",
            "content": (
                f"Project session ID: {session_id}\n"
                f"Question: {question}"
            )
        }
    ]

    try:
        # Allow Groq to select and call the available tools.
        for _ in range(5):
            response = llm.client.chat.completions.create(
                model=settings.groq_model,
                messages=messages,
                tools=TOOL_SCHEMAS,
                tool_choice="auto",
                temperature=0.1
            )

            message = response.choices[0].message

            if not message.tool_calls:
                return message.content or "Groq returned an empty answer."

            messages.append(message)

            for tool_call in message.tool_calls:
                tool_name = tool_call.function.name

                if tool_name not in TOOL_IMPL:
                    result = {"error": "Unknown tool"}
                else:
                    try:
                        arguments = json.loads(
                            tool_call.function.arguments or "{}"
                        )

                        arguments["session_id"] = session_id

                        result = TOOL_IMPL[tool_name](**arguments)

                    except Exception as tool_error:
                        result = {"error": str(tool_error)}

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": (
                        result if isinstance(result, str)
                        else json.dumps(result, ensure_ascii=False)
                    )
                })

        return "Groq could not complete the tool-calling sequence."

    except Exception as error:
        return f"Groq answer generation failed: {error}"

