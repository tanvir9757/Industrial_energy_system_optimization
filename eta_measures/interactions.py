"""Modeling helpers for interactions between transformation measures.

The main measure classes in :mod:`eta_measures.model` describe individual
transformation measures. This module adds a lightweight, solver-agnostic layer
for reasoning about dependencies, overlaps, and synergies between measures.

The interaction objects in this module are intentionally descriptive. They do
not encode solver equations directly. Instead, they document and classify known
relationships between measure types so that later mapping code can interpret
them consistently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from eta_measures.model import (
    CentralizedSupply,
    EductPreheating,
    PassiveCoolingInsteadOfActive,
    PressureOrTemperatureLevelReduction,
    ThermalInsulation,
    TransformationMeasure,
    WasteHeatRecovery,
)


class InteractionKind(StrEnum):
    """Classification of how two measures influence each other."""

    SYNERGY = "synergy"
    OVERLAP = "overlap"
    REQUIRES = "requires"
    EXCLUDES = "excludes"


class InteractionScope(StrEnum):
    """Perspective from which an interaction is interpreted."""

    TECHNICAL = "technical"
    TOPOLOGICAL = "topological"
    DECISION = "decision"


class InteractionEvidenceLevel(StrEnum):
    """Confidence level for the documented interaction statement."""

    HYPOTHESIS = "hypothesis"
    PLAUSIBLE = "plausible"
    VALIDATED = "validated"


class InteractionImplementationIntent(StrEnum):
    """Intended downstream handling of an interaction in the model workflow."""

    DOCUMENTATION = "documentation"
    VALIDATION = "validation"
    EFFECT_MAPPING = "effect_mapping"
    CONSTRAINT = "constraint"


_EVIDENCE_LEVEL_ORDER: dict[InteractionEvidenceLevel, int] = {
    InteractionEvidenceLevel.HYPOTHESIS: 0,
    InteractionEvidenceLevel.PLAUSIBLE: 1,
    InteractionEvidenceLevel.VALIDATED: 2,
}


@dataclass(frozen=True, slots=True, kw_only=True)
class InteractionContext:
    """Context information for deciding whether an interaction should apply.

    Parameters
    ----------
    target_id:
        Optional graph attachment point of the modeled application, for example
        a sink identifier. This is useful for distinguishing whether two
        measures act on the same demand or network location.
    commodity:
        Optional commodity string associated with the application, for example
        ``"steam_13bar"`` or ``"electricity"``.
    location_tag:
        Optional coarse grouping label for shared infrastructure or planning
        scope, for example a process line, hall, or subnet.
    notes:
        Free-text explanation of why this context was assigned.
    """

    target_id: str = ""
    commodity: str = ""
    location_tag: str = ""
    notes: str = ""

    def overlaps_with(self, other: "InteractionContext") -> bool:
        """Return whether two contexts describe the same relevant application.

        The helper intentionally uses a permissive rule set:

        - matching ``target_id`` is considered a direct match
        - otherwise matching non-empty ``location_tag`` values are treated as a
          shared planning or topology scope
        - if both ``commodity`` fields are given, they must match as well
        """

        same_target = bool(self.target_id and other.target_id and self.target_id == other.target_id)
        same_location = bool(self.location_tag and other.location_tag and self.location_tag == other.location_tag)
        if not (same_target or same_location):
            return False
        if self.commodity and other.commodity and self.commodity != other.commodity:
            return False
        return True


@dataclass(frozen=True, slots=True, kw_only=True)
class MeasureInteraction:
    """Describe a solver-agnostic interaction between two measure types.

    Parameters
    ----------
    left, right:
        The participating measure types. For ``requires`` interactions the
        declaration order is directional: ``left`` is the prerequisite and
        ``right`` is the dependent measure.
    kind:
        High-level classification of the interaction.
    scope:
        Perspective from which the interaction is interpreted, for example
        technical, topological, or decision-related.
    description:
        Short human-readable explanation of the relationship.
    implications:
        Additional modeling notes that can later be used in notebooks, Sphinx
        documentation, or mapping logic.
    evidence_level:
        Confidence level of the documented interaction statement.
    implementation_intent:
        Intended downstream handling, for example documentation only,
        validation logic, effect mapping, or a dedicated model constraint.
    """

    left: type[TransformationMeasure]
    right: type[TransformationMeasure]
    kind: InteractionKind
    scope: InteractionScope
    description: str
    implications: tuple[str, ...] = field(default_factory=tuple)
    evidence_level: InteractionEvidenceLevel = InteractionEvidenceLevel.PLAUSIBLE
    implementation_intent: InteractionImplementationIntent = InteractionImplementationIntent.DOCUMENTATION

    @property
    def prerequisite(self) -> type[TransformationMeasure] | None:
        """Return the prerequisite measure type for directional requirements."""

        if self.kind != InteractionKind.REQUIRES:
            return None
        return self.left

    @property
    def dependent(self) -> type[TransformationMeasure] | None:
        """Return the dependent measure type for directional requirements."""

        if self.kind != InteractionKind.REQUIRES:
            return None
        return self.right

    def __post_init__(self) -> None:
        for side_name, side in (("left", self.left), ("right", self.right)):
            if not isinstance(side, type) or not issubclass(side, TransformationMeasure):
                raise TypeError(f"{side_name} must be a TransformationMeasure subclass.")
        if self.left is self.right:
            raise ValueError("MeasureInteraction must reference two distinct measure types.")
        if not self.description.strip():
            raise ValueError("description must not be blank.")

    @property
    def measure_types(self) -> tuple[type[TransformationMeasure], type[TransformationMeasure]]:
        """Return the participating measure types in declaration order."""

        return (self.left, self.right)

    def involves(self, measure_type: type[TransformationMeasure]) -> bool:
        """Return whether the interaction mentions the given measure type."""

        return measure_type in self.measure_types

    def matches_pair(
        self,
        first: type[TransformationMeasure],
        second: type[TransformationMeasure],
    ) -> bool:
        """Return whether the interaction links the given pair, regardless of order."""

        return {self.left, self.right} == {first, second}

    def describe(self) -> dict[str, object]:
        """Return a JSON-like description for export or notebook inspection."""

        return {
            "left": self.left.__name__,
            "right": self.right.__name__,
            "kind": self.kind.value,
            "scope": self.scope.value,
            "description": self.description,
            "implications": list(self.implications),
            "evidence_level": self.evidence_level.value,
            "implementation_intent": self.implementation_intent.value,
        }


MEASURE_INTERACTION_CATALOG: tuple[MeasureInteraction, ...] = (
    MeasureInteraction(
        left=WasteHeatRecovery,
        right=EductPreheating,
        kind=InteractionKind.SYNERGY,
        scope=InteractionScope.TECHNICAL,
        description="Recovered heat can become a useful source for preheating process inputs.",
        implications=(
            "The combined case may unlock additional feasible heat-sink matches.",
            "Joint implementation may require a coupling efficiency parameter beyond the single-measure mappings.",
        ),
        evidence_level=InteractionEvidenceLevel.PLAUSIBLE,
        implementation_intent=InteractionImplementationIntent.EFFECT_MAPPING,
    ),
    MeasureInteraction(
        left=ThermalInsulation,
        right=WasteHeatRecovery,
        kind=InteractionKind.OVERLAP,
        scope=InteractionScope.TECHNICAL,
        description="Lower thermal losses can also reduce the remaining waste-heat potential.",
        implications=(
            "The recoverable load should not be calibrated independently from the insulated baseline.",
            "Sequential effect application matters because one measure changes the baseline of the other.",
        ),
        evidence_level=InteractionEvidenceLevel.PLAUSIBLE,
        implementation_intent=InteractionImplementationIntent.EFFECT_MAPPING,
    ),
    MeasureInteraction(
        left=CentralizedSupply,
        right=WasteHeatRecovery,
        kind=InteractionKind.REQUIRES,
        scope=InteractionScope.TOPOLOGICAL,
        description="Site-wide coupling infrastructure can be a prerequisite for using distributed waste-heat sources.",
        implications=(
            "The recovery option may only be feasible after network connectivity is introduced.",
            "The interaction is often tied to source-sink topology, not only to measure selection.",
        ),
        evidence_level=InteractionEvidenceLevel.PLAUSIBLE,
        implementation_intent=InteractionImplementationIntent.VALIDATION,
    ),
    MeasureInteraction(
        left=PassiveCoolingInsteadOfActive,
        right=WasteHeatRecovery,
        kind=InteractionKind.EXCLUDES,
        scope=InteractionScope.DECISION,
        description="Using passive cooling for the same sink can remove the cooling demand that would otherwise absorb recovered heat.",
        implications=(
            "The pair may be mutually exclusive only for a shared sink or time window.",
            "A future optimization model may implement this as a contextual exclusivity constraint.",
        ),
        evidence_level=InteractionEvidenceLevel.HYPOTHESIS,
        implementation_intent=InteractionImplementationIntent.CONSTRAINT,
    ),
    MeasureInteraction(
        left=ThermalInsulation,
        right=PressureOrTemperatureLevelReduction,
        kind=InteractionKind.OVERLAP,
        scope=InteractionScope.TECHNICAL,
        description="Both measures can act on the same thermal demand path and should not be added independently.",
        implications=(
            "Combined savings should be computed against an updated baseline instead of summing separate percentages.",
        ),
        evidence_level=InteractionEvidenceLevel.PLAUSIBLE,
        implementation_intent=InteractionImplementationIntent.EFFECT_MAPPING,
    ),
)


def interactions_for_measure(
    measure_type: type[TransformationMeasure],
    interactions: tuple[MeasureInteraction, ...] = MEASURE_INTERACTION_CATALOG,
) -> tuple[MeasureInteraction, ...]:
    """Return all cataloged interactions involving the given measure type.

    Parameters
    ----------
    measure_type:
        Measure class whose documented interactions should be returned.
    interactions:
        Optional interaction catalog to query. The default is the curated
        package-level catalog.
    """

    return tuple(interaction for interaction in interactions if interaction.involves(measure_type))


def interactions_by_kind(
    kind: InteractionKind,
    interactions: tuple[MeasureInteraction, ...] = MEASURE_INTERACTION_CATALOG,
) -> tuple[MeasureInteraction, ...]:
    """Return all cataloged interactions of the given kind.

    Parameters
    ----------
    kind:
        Interaction category to filter for.
    interactions:
        Optional interaction catalog to query. The default is the curated
        package-level catalog.
    """

    return tuple(interaction for interaction in interactions if interaction.kind == kind)


def interactions_by_scope(
    scope: InteractionScope,
    interactions: tuple[MeasureInteraction, ...] = MEASURE_INTERACTION_CATALOG,
) -> tuple[MeasureInteraction, ...]:
    """Return all cataloged interactions of the given scope.

    Parameters
    ----------
    scope:
        Interaction scope to filter for.
    interactions:
        Optional interaction catalog to query. The default is the curated
        package-level catalog.
    """

    return tuple(interaction for interaction in interactions if interaction.scope == scope)


def interactions_by_evidence_level(
    evidence_level: InteractionEvidenceLevel,
    interactions: tuple[MeasureInteraction, ...] = MEASURE_INTERACTION_CATALOG,
) -> tuple[MeasureInteraction, ...]:
    """Return all cataloged interactions of the given evidence level."""

    return tuple(interaction for interaction in interactions if interaction.evidence_level == evidence_level)


def interactions_by_implementation_intent(
    implementation_intent: InteractionImplementationIntent,
    interactions: tuple[MeasureInteraction, ...] = MEASURE_INTERACTION_CATALOG,
) -> tuple[MeasureInteraction, ...]:
    """Return all cataloged interactions of the given implementation intent."""

    return tuple(
        interaction for interaction in interactions if interaction.implementation_intent == implementation_intent
    )


def interactions_with_minimum_evidence(
    minimum_evidence_level: InteractionEvidenceLevel,
    interactions: tuple[MeasureInteraction, ...] = MEASURE_INTERACTION_CATALOG,
) -> tuple[MeasureInteraction, ...]:
    """Return interactions whose evidence level meets or exceeds a threshold."""

    minimum_rank = _EVIDENCE_LEVEL_ORDER[minimum_evidence_level]
    return tuple(
        interaction for interaction in interactions if _EVIDENCE_LEVEL_ORDER[interaction.evidence_level] >= minimum_rank
    )


def interactions_ready_for_implementation(
    implementation_intent: InteractionImplementationIntent,
    *,
    minimum_evidence_level: InteractionEvidenceLevel = InteractionEvidenceLevel.PLAUSIBLE,
    interactions: tuple[MeasureInteraction, ...] = MEASURE_INTERACTION_CATALOG,
) -> tuple[MeasureInteraction, ...]:
    """Return interactions that are ready for a specific downstream use.

    This helper is intended for incremental planning. It can be used to answer
    questions such as which interactions are already plausible enough to be
    mapped into combined effects or enforced as validation rules.
    """

    return tuple(
        interaction
        for interaction in interactions_by_implementation_intent(
            implementation_intent,
            interactions=interactions,
        )
        if _EVIDENCE_LEVEL_ORDER[interaction.evidence_level] >= _EVIDENCE_LEVEL_ORDER[minimum_evidence_level]
    )


def contexts_overlap(
    left: InteractionContext | None,
    right: InteractionContext | None,
) -> bool:
    """Return whether two optional contexts should be treated as overlapping.

    This helper uses the same conservative default as the current combination
    mapping logic: if one side has no explicit context, the interaction is
    treated as applicable.
    """

    if left is None or right is None:
        return True
    return left.overlaps_with(right)


def interaction_applies(
    interaction: MeasureInteraction,
    *,
    left_context: InteractionContext | None = None,
    right_context: InteractionContext | None = None,
) -> bool:
    """Return whether an interaction should be considered active in context.

    The current interaction model does not yet distinguish context logic by
    scope. For now, any explicit pair of contexts must overlap; otherwise the
    interaction is treated as applicable by default.
    """

    del interaction
    return contexts_overlap(left_context, right_context)


def find_interaction(
    first: type[TransformationMeasure],
    second: type[TransformationMeasure],
    interactions: tuple[MeasureInteraction, ...] = MEASURE_INTERACTION_CATALOG,
) -> MeasureInteraction | None:
    """Return the cataloged interaction for a pair of measure types, if present.

    The lookup is order-independent so callers can treat the pair as an
    undirected question for discovery purposes. For directional semantics such
    as ``requires``, inspect :attr:`MeasureInteraction.prerequisite` and
    :attr:`MeasureInteraction.dependent` on the returned object.
    """

    for interaction in interactions:
        if interaction.matches_pair(first, second):
            return interaction
    return None


def find_applicable_interaction(
    first: type[TransformationMeasure],
    second: type[TransformationMeasure],
    *,
    left_context: InteractionContext | None = None,
    right_context: InteractionContext | None = None,
    interactions: tuple[MeasureInteraction, ...] = MEASURE_INTERACTION_CATALOG,
) -> MeasureInteraction | None:
    """Return the pair interaction only if it is applicable in context.

    Parameters
    ----------
    first, second:
        Measure classes whose interaction should be looked up.
    left_context, right_context:
        Optional application contexts for both measures.
    interactions:
        Optional interaction catalog to query. The default is the curated
        package-level catalog.
    """

    interaction = find_interaction(first, second, interactions=interactions)
    if interaction is None:
        return None
    if not interaction_applies(interaction, left_context=left_context, right_context=right_context):
        return None
    return interaction
