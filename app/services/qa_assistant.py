import json
from app.services.llm import llm
from app.services.qa_tools import TOOL_SCHEMAS,TOOL_IMPL
from app.db import store
from app.services.vector_store import index

def answer_question(session_id,question):
    s=store.get_session(session_id)
    if not s:return 'I could not find the saved session. Upload a transcript to start one.'
    if llm.available:
        # Real function/tool calling: model selects semantic transcript search and/or profile lookup.
        messages=[{'role':'system','content':'Answer consultant questions using only the client transcript and saved profile. Call the available tools to retrieve evidence. If evidence is absent, say it is not specified; never guess.'},{'role':'user','content':question}]
        try:
            r=llm.client.chat.completions.create(model=llm.client and __import__('app.config',fromlist=['settings']).settings.openai_model,messages=messages,tools=TOOL_SCHEMAS,tool_choice='auto')
            msg=r.choices[0].message
            if msg.tool_calls:
                messages.append(msg)
                for call in msg.tool_calls:
                    args=json.loads(call.function.arguments); result=TOOL_IMPL[call.function.name](**args)
                    messages.append({'role':'tool','tool_call_id':call.id,'content':result})
                final=llm.client.chat.completions.create(model=__import__('app.config',fromlist=['settings']).settings.openai_model,messages=messages)
                return final.choices[0].message.content or 'No supported answer found.'
            return msg.content or 'No supported answer found.'
        except Exception as e: return f'I could not retrieve an evidence-backed answer: {e}'
    hits=index.search(question,source_type='transcript',top_k=3)
    return 'AI question answering requires OPENAI_API_KEY. Relevant transcript excerpts:\n'+'\n'.join(x['text'] for x in hits) if hits else 'The transcript does not contain a retrievable answer.'
