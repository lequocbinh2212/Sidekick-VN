"""Structured outputs the program reads.

Kept flat (no nested models) so every provider's JSON-schema mode accepts them.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Intent = Literal["knowledge", "action", "chitchat", "out_of_scope"]


class RouterDecision(BaseModel):
    intent: Intent = Field(
        description="knowledge: questions about Ví Demo rules, fees, limits, how-to, safety. "
        "action: anything about the user's own wallet (balance, spending, transactions) or a "
        "request to send money. chitchat: greetings, thanks. out_of_scope: everything else, "
        "including investment advice."
    )
    standalone_query: str = Field(
        description="The user's request rewritten as one self-contained Vietnamese sentence, "
        "resolving references to earlier turns."
    )


class Answer(BaseModel):
    answer: str = Field(
        description="Answer in Vietnamese, citing chunk ids like [hc-005#phi-rut-tien]"
    )
    citations: list[str] = Field(description="Chunk ids actually used")
    abstain: bool = Field(description="True if the context does not contain the answer")
