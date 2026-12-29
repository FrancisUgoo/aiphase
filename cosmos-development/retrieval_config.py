from dataclasses import dataclass
import math


@dataclass(frozen=True)
class RetrievalConfig:

    max_vector_candidates: int = 60
    vector_lookahead: int = 1
    min_vector_similarity: float = 0.35
    full_text_top_k: int = 5

    # __post_init__ is called immediately after class is intiated to validate if the standard/correctness of the values above or that given during intialization eg (config = RetrievalConfig( max_vector_candidates=30, vector_lookahead=1, min_vector_similarity=0.45, full_text_top_k=10))
    #@dataclass(frozen=True) is used so that after intialization the values cannot be changed for instance config = RetrievalConfig()  config.max_vector_candidates = 80 is a NO NO
    #You must create a new instance if you want different configuration values, else FrozenInstanceError
    def __post_init__(self):

        integer_fields = (
            "max_vector_candidates",
            "vector_lookahead",
            "full_text_top_k"
        )

        for field_name in integer_fields:

            value = getattr(self, field_name)

            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 1
            ):
                raise ValueError(
                    f"{field_name} must be a positive integer."
                )

        if self.vector_top_k > 100:
            raise ValueError(
                "Combined vector retrieval limit cannot exceed 100."
            )

        if self.full_text_top_k > 100:
            raise ValueError(
                "Full-text retrieval limit cannot exceed 100."
            )

        similarity = self.min_vector_similarity

        if (
            not isinstance(similarity, (int, float))
            or isinstance(similarity, bool)
            or not math.isfinite(similarity)
            or not -1.0 <= similarity <= 1.0
        ):
            raise ValueError(
                "Similarity threshold must be between -1 and 1."
            )

    @property
    def vector_top_k(self) -> int:

        return (
            self.max_vector_candidates
            + self.vector_lookahead
        )
