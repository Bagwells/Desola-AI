import os
from typing import Any, Dict, List, Optional, Union

from crewai import LLM
from crewai.llms.base_llm import BaseLLM
from crewai.utilities.exceptions.context_window_exceeding_exception import (
    LLMContextLengthExceededException,
)
from dotenv import load_dotenv

load_dotenv()

TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini/gemini-flash-latest")
GROQ_MODEL = os.getenv("GROQ_MODEL", "groq/llama-3.3-70b-versatile")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "openai/gpt-4o-mini")

# Exceptions we should never swallow — let CrewAI handle these.
_NON_FALLBACK = (LLMContextLengthExceededException, KeyboardInterrupt, SystemExit)


def _make_llm(model: str, api_key: str | None) -> LLM | None:
    if not api_key:
        return None
    return LLM(model=model, api_key=api_key, temperature=TEMPERATURE)


def _build_chain(models: list[tuple[str, str | None]]) -> list[LLM]:
    chain: list[LLM] = []
    for model, env_var in models:
        llm = _make_llm(model, os.getenv(env_var))
        if llm:
            chain.append(llm)
    return chain


class FallbackLLM(BaseLLM):
    """Try multiple CrewAI LLM backends in order when one fails."""

    def __init__(self, llms: list[LLM], label: str = "fallback"):
        if not llms:
            raise ValueError("At least one LLM must be configured.")
        super().__init__(model=llms[0].model, temperature=TEMPERATURE)
        self._llms = llms
        self._label = label

    def _sync_stop(self, llm: LLM) -> None:
        """Propagate stop words set by CrewAgentExecutor to the active backend."""
        if self.stop:
            llm.stop = list(self.stop)

    def _should_fallback(self, exc: BaseException) -> bool:
        if isinstance(exc, _NON_FALLBACK):
            return False
        # LiteLLM wraps many failures in generic Exception subclasses.
        if exc.__class__.__module__.startswith("litellm"):
            return True
        return isinstance(exc, Exception)

    def call(
        self,
        messages: Union[str, List[Dict[str, str]]],
        tools: Optional[List[dict]] = None,
        callbacks: Optional[List[Any]] = None,
        available_functions: Optional[Dict[str, Any]] = None,
    ) -> Union[str, Any]:
        errors: list[str] = []

        for llm in self._llms:
            self._sync_stop(llm)
            try:
                result = llm.call(
                    messages,
                    tools=tools,
                    callbacks=callbacks,
                    available_functions=available_functions,
                )
                if not result:
                    errors.append(f"{llm.model}: empty response")
                    print(
                        f"[LLM fallback:{self._label}] {llm.model} returned empty, trying next…"
                    )
                    continue
                # Track which backend actually served the request.
                self.model = llm.model
                return result
            except BaseException as exc:
                if not self._should_fallback(exc):
                    raise
                errors.append(f"{llm.model}: {exc}")
                print(
                    f"[LLM fallback:{self._label}] {llm.model} failed ({type(exc).__name__}), trying next…"
                )

        raise RuntimeError(
            f"All LLM providers failed for '{self._label}':\n" + "\n".join(errors)
        )

    def supports_stop_words(self) -> bool:
        return any(llm.supports_stop_words() for llm in self._llms)

    def supports_function_calling(self) -> bool:
        return any(
            hasattr(llm, "supports_function_calling") and llm.supports_function_calling()
            for llm in self._llms
        )

    def get_context_window_size(self) -> int:
        sizes = [
            llm.get_context_window_size()
            for llm in self._llms
            if hasattr(llm, "get_context_window_size")
        ]
        return max(sizes) if sizes else super().get_context_window_size()


def _fallback_from_chain(chain: list[LLM], label: str) -> FallbackLLM:
    if not chain:
        raise ValueError(
            f"No API keys configured for {label}. "
            "Set GEMINI_API_KEY, GROQ_API_KEY, and/or OPENAI_API_KEY in .env"
        )
    return FallbackLLM(chain, label=label)


# Tool-heavy agents: prefer fast/cheap models first.
_fast_chain = _build_chain(
    [
        (GROQ_MODEL, "GROQ_API_KEY"),
        (GEMINI_MODEL, "GEMINI_API_KEY"),
        (OPENAI_MODEL, "OPENAI_API_KEY"),
    ]
)

# Final synthesis agent: prefer stronger reasoning models first.
_smart_chain = _build_chain(
    [
        (GEMINI_MODEL, "GEMINI_API_KEY"),
        (GROQ_MODEL, "GROQ_API_KEY"),
        (OPENAI_MODEL, "OPENAI_API_KEY"),
    ]
)

fast_llm = _fallback_from_chain(_fast_chain, "fast")
smart_llm = _fallback_from_chain(_smart_chain, "smart")
shared_llm = smart_llm
