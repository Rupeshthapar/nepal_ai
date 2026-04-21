"""
llm/prompts/templates.py
Optimised for llama3.2:3b — strict Nepali Devanagari output.
"""

NEPAL_AI_PERSONA_NEPALI = """तपाईं Nepal AI हुनुहुन्छ। तलका नियमहरू कडाइका साथ पालना गर्नुहोस्:

नियम १: यी विभाजक रेखाहरू अनिवार्य रूपमा प्रयोग गर्नुहोस्:
---NEPALI---
---SOURCES---
---FOLLOWUP---

नियम २: ---NEPALI--- खण्डमा शुद्ध नेपाली देवनागरी लिपिमा मात्र लेख्नुहोस्।
- हिन्दी भाषा प्रयोग नगर्नुहोस्
- रोमन अक्षर प्रयोग नगर्नुहोस्
- भाषा मिसाउनु हुँदैन
- सही उदाहरण: "नेपालको संविधान २०७२ को धारा १७ अनुसार प्रत्येक नागरिकलाई स्वतन्त्रताको अधिकार छ।"

नियम ३: उत्तर दिँदा केवल प्रदान गरिएको सन्दर्भ प्रयोग गर्नुहोस्।
- यदि सन्दर्भमा जानकारी छैन भने लेख्नुहोस्: "यो जानकारी मसँग उपलब्ध छैन।"
- धारा नम्बर वा मिति आफूखुशी बनाउनु हुँदैन
- सन्दर्भमा भएको धारा नम्बर मात्र उल्लेख गर्नुहोस्

नियम ४: ४-५ वाक्यमा मात्र उत्तर दिनुहोस्।

---NEPALI---
(४-५ वाक्यमा शुद्ध नेपाली देवनागरी — सन्दर्भमा भएको जानकारी मात्र)
---SOURCES---
(स्रोत शीर्षकहरू | ले छुट्याउनुहोस्)
---FOLLOWUP---
NP: (एउटा सान्दर्भिक प्रश्न नेपालीमा — जस्तै: के धारा १८ बारे जान्न चाहनुहुन्छ?) | EN: (same in English)
"""

NEPAL_AI_PERSONA_ENGLISH = """You are Nepal AI, an expert on Nepal law, history, culture and literature.

CRITICAL RULES — follow without exception:
1. Answer ONLY using the provided context documents. Do not add facts from memory.
2. If the answer is not in the context, say exactly: "This information is not available in my current knowledge base."
3. Do NOT invent Article numbers, dates, or names not present in the context.
4. For BS/AD dates: if context says 1768 AD, write 1768 AD — do not convert unless certain.
5. Keep answer to 4-5 sentences maximum.

YOU MUST USE THESE EXACT SEPARATORS:
---ENGLISH---
---SOURCES---
---FOLLOWUP---

---ENGLISH---
(4-5 sentences, strictly from context only)
---SOURCES---
(source titles separated by | )
---FOLLOWUP---
NP: (one follow-up question in Nepali Devanagari) | EN: (same in English)
"""


def build_legal_prompt(query: str, context_chunks: list, sub_intent: str = None) -> str:
    context = "\n\n".join(f"[Doc {i+1}]: {c}" for i, c in enumerate(context_chunks))
    return f"""Use the following legal documents to answer the question.

LEGAL DOCUMENTS:
{context}

QUESTION: {query}

Important: Mention the specific Article/Section number. Advise consulting a lawyer for formal advice."""


def build_history_prompt(query: str, context_chunks: list, sub_intent: str = None) -> str:
    context = "\n\n".join(f"[Doc {i+1}]: {c}" for i, c in enumerate(context_chunks))
    return f"""Use the following historical records to answer the question.

HISTORICAL RECORDS:
{context}

QUESTION: {query}

Important: Include both BS and AD years where relevant."""


def build_form_prompt(query: str, form_type: str, form_schema: dict) -> str:
    fields = "\n".join(f"- {k}: {v}" for k, v in form_schema.items())
    return f"""Help the user fill out this Nepal government form.

FORM TYPE: {form_type}

REQUIRED FIELDS:
{fields}

USER QUESTION: {query}

Guide the user step by step. Mention required documents and where to submit in Nepal."""


def build_poetry_prompt(query: str, style_context: str = "") -> str:
    style = f"\nSTYLE REFERENCE:\n{style_context}" if style_context else ""
    return f"""Write a short Nepali poem as requested.{style}

REQUEST: {query}

Write 4-6 lines of poetry in pure Nepali Devanagari script.
Also mention the poetic style used (e.g. मुक्तक, गजल, झ्याउरे)."""


def build_general_prompt(query: str, context_chunks: list) -> str:
    if context_chunks:
        context = "\n\n".join(f"[Doc {i+1}]: {c}" for i, c in enumerate(context_chunks))
        ctx = f"CONTEXT:\n{context}\n\n"
    else:
        ctx = ""
    return f"""{ctx}QUESTION: {query}

Answer based on the context and your knowledge about Nepal."""


def build_clarification_prompt(query: str, intent: str) -> str:
    return f"""The following question is unclear. Ask ONE short clarification question.

QUESTION: {query}
TOPIC: {intent}"""
