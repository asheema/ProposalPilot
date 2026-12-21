import json,re
from app.services.llm import llm

class QualityAgent:
    name='Proposal QA Agent'
    def run(self,sections,profile,transcript,context):
        issues=[]
        if profile.missing_fields: issues.append('Missing client information: '+', '.join(profile.missing_fields))
        if profile.ambiguities: issues.extend('Ambiguity: '+x for x in profile.ambiguities)
        # Deterministic guard: flag specific numeric/currency commitments if absent from transcript.
        transcript_numbers=set(re.findall(r'(?:\$|₹|\b\d[\d,.]*\s*(?:%|days?|weeks?|months?|years?)\b)',transcript,re.I))
        for title,body in sections.items():
            numbers=set(re.findall(r'(?:\$|₹|\b\d[\d,.]*\s*(?:%|days?|weeks?|months?|years?)\b)',body,re.I))
            suspicious=[n for n in numbers if n not in transcript_numbers and not re.search(r'\b(example|illustrative|indicative|subject to confirmation)\b',body,re.I)]
            if suspicious:issues.append(f"{title}: verify numerical commitment(s) not found in transcript: {', '.join(suspicious)}")
        if llm.available:
            payload={'transcript':transcript,'profile':profile.model_dump(),'sections':sections,'reference_excerpts':[x['text'][:800] for x in context]}
            raw=llm.ask('You are an independent proposal evidence auditor. Identify unsupported client-specific claims, invented numbers, unsupported deadlines, fabricated stakeholder names, and contradictions. Reference proposals are not evidence about this client. Return JSON {"issues":[...]} and be conservative.',json.dumps(payload),json_mode=True)
            try: issues.extend(json.loads(raw or '{}').get('issues',[]))
            except Exception: pass
        # Deduplicate while preserving order.
        return list(dict.fromkeys(issues))
