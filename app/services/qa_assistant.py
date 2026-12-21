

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
        return "Groq is not configured. Check GROQ_API_KEY."

    messages = [
        {
            "role": "system",
            "content": (
                "You are ProposalPilot's client intelligence agent. "
                "Use the tools to search the uploaded client transcript "
                "and saved client profile. Answer using retrieved evidence. "
                "Never invent facts. If information is missing, say so."
            )
        },
        {
            "role": "user",
            "content": question
        }
    ]

    try:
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

                        # Always supply these values, even if Groq omits them.
                        arguments["session_id"] = session_id

                        if tool_name == "search_client_transcript":
                            arguments.setdefault("question", question)

                        result = TOOL_IMPL[tool_name](**arguments)

                    except Exception as error:
                        result = {"error": str(error)}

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

