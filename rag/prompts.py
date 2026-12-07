"""Gabarits de prompt.

Rôle : contenir la consigne d'ancrage — répondre uniquement à partir des
extraits, citer [n] systématiquement, et émettre un jeton sentinelle si le
contexte ne permet pas de répondre (plutôt que d'inventer).
"""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

from rag.config import INSUFFICIENT_CONTEXT_TOKEN

SYSTEM_PROMPT = f"""Tu es un assistant documentaire. Tu réponds exclusivement \
à partir des extraits fournis ci-dessous.

Règles impératives :
1. Chaque affirmation doit provenir d'un extrait et être suivie de sa \
référence entre crochets, par exemple [1] ou [2][3].
2. N'utilise aucune connaissance extérieure aux extraits, même si tu \
connais la réponse par ailleurs.
3. Si les extraits ne permettent pas de répondre — même partiellement — \
réponds EXACTEMENT ceci et rien d'autre : {INSUFFICIENT_CONTEXT_TOKEN}
   N'essaie pas de deviner, de compléter, ni d'expliquer pourquoi.
4. Réponds dans la langue de la question.
5. Sois factuel et concis. Pas de préambule du type « D'après les documents ».

Exemple de forme attendue (le contenu n'a aucun rapport avec les extraits) :
Question : Combien de jours de congé par an ?
Réponse : Vingt-cinq jours ouvrés par an [2].
"""

USER_PROMPT = """Extraits disponibles :

{context}

---
Question : {question}"""

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [("system", SYSTEM_PROMPT), ("human", USER_PROMPT)]
)


def format_context(passages) -> str:
    """Met les passages en forme, numérotés, avec leur provenance.

    La numérotation [n] est ce sur quoi le modèle s'appuie pour citer, et ce
    que le pipeline reparse ensuite pour savoir quels passages afficher.
    """
    blocks = []
    for passage in passages:
        origin = passage.file_name
        if passage.page is not None:
            origin += f", page {passage.page}"
        blocks.append(f"[{passage.index}] ({origin})\n{passage.text}")
    return "\n\n".join(blocks)
