from __future__ import annotations

from dataclasses import dataclass

from portfolio_agent.models import EvidenceClaim, SemanticPlan
from portfolio_agent.semantic.response_registry import ResponseCapability


class ClaimResolutionError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class ResolvedClaims:
    primary: EvidenceClaim
    required_supporting: tuple[EvidenceClaim, ...]
    optional_supporting: tuple[EvidenceClaim, ...]
    omitted: tuple[EvidenceClaim, ...]

    @property
    def supporting(self) -> tuple[EvidenceClaim, ...]:
        return (*self.optional_supporting, *self.required_supporting)


class ClaimResolver:
    """Selects and orders already-computed claims; it never infers new facts."""

    def resolve(
        self,
        plan: SemanticPlan,
        claims: list[EvidenceClaim],
        capability: ResponseCapability,
    ) -> ResolvedClaims:
        keyed: dict[str, EvidenceClaim] = {}
        for claim in claims:
            if claim.key in keyed:
                raise ClaimResolutionError(f"Duplicate evidence claim key: {claim.key}.")
            keyed[claim.key] = claim

        target = capability.answer_target.value
        if plan.answer_target is None or plan.answer_target.value != target:
            raise ClaimResolutionError("Semantic plan target does not match its response capability.")
        if target not in keyed:
            raise ClaimResolutionError(
                f"Evidence bundle does not contain answer target {target}."
            )
        primary = keyed[target]
        if capability.expected_level is not None and primary.level != capability.expected_level:
            raise ClaimResolutionError(
                f"Primary claim {target} has level {primary.level.value}; expected "
                f"{capability.expected_level.value}."
            )

        def select(targets: tuple) -> tuple[EvidenceClaim, ...]:
            selected_claims: list[EvidenceClaim] = []
            for supporting_target in targets:
                key = supporting_target.value
                if key not in keyed:
                    raise ClaimResolutionError(
                        f"Evidence bundle does not contain supporting target {key}."
                    )
                selected_claims.append(keyed[key])
            return tuple(selected_claims)

        required_supporting = select(capability.required_supporting_targets)
        optional_supporting = select(capability.optional_supporting_targets)
        supporting = (*required_supporting, *optional_supporting)
        selected = {primary.key, *(claim.key for claim in supporting)}
        omitted = tuple(claim for claim in claims if claim.key not in selected)
        return ResolvedClaims(
            primary,
            required_supporting,
            optional_supporting,
            omitted,
        )


CLAIM_RESOLVER = ClaimResolver()
