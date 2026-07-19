"""Public token2token package API."""

from .extend import adapt_tokenizer
from .token2token import Token2token
from .tokenizer_extension.adaptation import (
    AdaptationManifest,
    AdaptationResult,
    TokenAssignment,
    append_tokens,
    recycle_tokens,
)
from .tokenizer_extension.composition import (
    BilingualCandidate,
    CompositionPlan,
    build_composition_plan,
)
from .tokenizer_extension.models import (
    EmbeddingAudit,
    EmbeddingOperation,
    initialize_embedding_row,
    modify_embeddings,
)
from .weights import TransformationResult, reinitialize_weights
from .word2word import Word2word

__all__ = [
    "AdaptationManifest",
    "AdaptationResult",
    "BilingualCandidate",
    "CompositionPlan",
    "EmbeddingAudit",
    "EmbeddingOperation",
    "Token2token",
    "TokenAssignment",
    "TransformationResult",
    "Word2word",
    "adapt_tokenizer",
    "append_tokens",
    "build_composition_plan",
    "initialize_embedding_row",
    "modify_embeddings",
    "recycle_tokens",
    "reinitialize_weights",
]
