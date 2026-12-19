"""Track 1: PromptRenderer and System 1 / System 2 backend adapters with capability fallback."""

from .http_decision_backend import HttpDecisionBackend
from .local_d3_backend import LocalD3TransformersBackend
from .mock_backend import DeterministicMockDecisionBackend
from .openai_reflection_backend import (
    DeterministicMockReflectionBackend,
    OpenAICompatReflectionBackend,
)
from .renderers import (
    D3_SYSTEM_MESSAGE,
    AnswerCodePromptRenderer,
    OptionSpanPromptRenderer,
    answer_code_for_index,
)

__all__ = [
    "AnswerCodePromptRenderer",
    "DeterministicMockDecisionBackend",
    "DeterministicMockReflectionBackend",
    "D3_SYSTEM_MESSAGE",
    "HttpDecisionBackend",
    "LocalD3TransformersBackend",
    "OpenAICompatReflectionBackend",
    "OptionSpanPromptRenderer",
    "answer_code_for_index",
]
