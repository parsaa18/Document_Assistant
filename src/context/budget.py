from dataclasses import dataclass


@dataclass(frozen=True)
class ContextBudget:
    max_context_tokens: int = 8192
    max_response_tokens: int = 1200
    max_history_tokens: int = 2500
    max_document_tokens: int = 3000
    safety_margin: int = 492

    @property
    def available_input_tokens(self) -> int:
        return self.max_context_tokens - self.max_response_tokens - self.safety_margin
