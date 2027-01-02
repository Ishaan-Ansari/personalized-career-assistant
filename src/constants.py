from enum import Enum


class GPT_Model(str, Enum):
    """OpenAI chat models accepted by the generators in utilities/ai_generator.py."""

    GPT_4O = "gpt-4o"
    GPT_4O_MINI = "gpt-4o-mini"
    GPT_4_1 = "gpt-4.1"
    GPT_4_1_MINI = "gpt-4.1-mini"
    GPT_4_1_NANO = "gpt-4.1-nano"

    @classmethod
    def values(cls) -> list[str]:
        return [model.value for model in cls]


DEFAULT_OPENAI_SEED_VALUE = 42
