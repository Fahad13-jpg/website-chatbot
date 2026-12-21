"""The AI models: Gemini first, then Groq when Gemini fails or its free daily limit is used up."""
import os

from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable

GEMINI = "gemini-3.5-flash-lite"
GROQ = ("openai/gpt-oss-120b", "openai/gpt-oss-20b")  # each has its own free limit
# Groq's models use special spaces, hyphens and brackets, which break dates and links.
PLAIN = str.maketrans({"\u202f": " ", "\u00a0": " ", "\u2011": "-", "\u3010": "[", "\u3011": "]"})


def build_model(tools: list | None = None) -> Runnable:
    found = []  # short waits: when one model is slow, the next one is quicker than waiting
    if os.getenv("GEMINI_API_KEY"):
        from langchain_google_genai import ChatGoogleGenerativeAI

        found.append(ChatGoogleGenerativeAI(model=GEMINI, api_key=os.environ["GEMINI_API_KEY"], timeout=12, max_retries=1))
    if os.getenv("GROQ_API_KEY"):
        from langchain_groq import ChatGroq

        found += [ChatGroq(model=name, reasoning_effort="low", max_tokens=1000, timeout=25, max_retries=1) for name in GROQ]
    if not found:
        raise RuntimeError("No AI key found. Copy .env.example to .env and add a free key.")
    if tools:
        found = [model.bind_tools(tools) for model in found]
    return found[0].with_fallbacks(found[1:]) if found[1:] else found[0]


def plain(text: str) -> str:
    return text.translate(PLAIN).replace("**", "").strip()


def clean(reply: AIMessage) -> AIMessage:
    """Plain text and plain tool arguments, whichever model wrote them."""
    calls = [
        {**call, "args": {key: plain(value) if isinstance(value, str) else value for key, value in call["args"].items()}}
        for call in reply.tool_calls
    ]
    # One model's private reasoning means nothing to the next one.
    extra = {key: value for key, value in reply.additional_kwargs.items() if key != "reasoning_content"}
    return reply.model_copy(update={"content": plain(reply.text), "tool_calls": calls, "additional_kwargs": extra})
