import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv(Path(__file__).with_name(".env"))


def get_llm(temperature: float = 0.1) -> ChatGoogleGenerativeAI:
    """Return the configured Gemini model."""
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Set GOOGLE_API_KEY in .env before starting the pipeline.")

    return ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite",
        temperature=temperature,
        api_key=api_key,
    )
