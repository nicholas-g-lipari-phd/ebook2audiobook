from dataclasses import asdict, dataclass
from typing import Any, Callable, Sequence
import math
import numpy as np

@dataclass(frozen=True)
class NeighborSettings:
    edge_threshold:float = 0.60
    bridge_threshold:float = 0.80
    reference_threshold:float = 0.50
    anchor_interval:int = 50

def contiguous_groups(groups:Sequence[str])->list[tuple[int, int]]:
    runs = []
    start = 0
    for index in range(1, len(groups)):
        if groups[index] != groups[index - 1]:
            runs.append((start, index))
            start = index
    if groups:
        runs.append((start, len(groups)))
    return runs

def analyze_neighbors(embeddings:np.ndarray, check_reference:Callable[[int], float|None], groups:Sequence[str]|None=None, eligible:Sequence[bool]|None=None, settings:NeighborSettings|None=None)->dict[str, Any]:
    vectors = np.asarray(embeddings, dtype=np.float64)
    if vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise ValueError('voice_review_invalid_embeddings')
    count = len(vectors)
    eligible = list(eligible) if eligible is not None else [True] * count
    if len(eligible) != count:
        raise ValueError('voice_review_mismatched_inputs')
    norms = np.linalg.norm(vectors, axis=1)
    usable = [bool(eligible[index] and norms[index] > 1e-12) for index in range(count)]
    vectors = vectors / np.maximum(norms[:, None], 1e-12)

    def similarity(left:int, right:int)->float|None:
        if norms[left] <= 0 or norms[right] <= 0:
            return None
        return float(np.clip(vectors[left] @ vectors[right], -1.0, 1.0))

    return analyze_pairwise(count, similarity, check_reference, groups, usable, settings)

def analyze_pairwise(count:int, compare:Callable[[int, int], float|None], check_reference:Callable[[int], float|None], groups:Sequence[str]|None=None, eligible:Sequence[bool]|None=None, settings:NeighborSettings|None=None)->dict[str, Any]:
    settings = settings or NeighborSettings()
    for value in (settings.edge_threshold, settings.bridge_threshold, settings.reference_threshold):
        if not 0 <= value <= 1:
            raise ValueError('voice_review_invalid_thresholds')
    if settings.anchor_interval < 1:
        raise ValueError('voice_review_invalid_interval')
    if count < 0:
        raise ValueError('voice_review_mismatched_inputs')
    groups = list(groups) if groups is not None else ['default'] * count
    eligible = list(eligible) if eligible is not None else [True] * count
    if len(groups) != count or len(eligible) != count:
        raise ValueError('voice_review_mismatched_inputs')
    usable = [bool(value) for value in eligible]
    pairs:dict[tuple[int, int], float|None] = {}
    edges:list[float|None] = [None] * max(0, count - 1)
    bridges:list[float|None] = [None] * count
    reasons:list[set[str]] = [set() for _ in range(count)]
    cautions:list[set[str]] = [set() for _ in range(count)]
    reference:dict[int, float|None] = {}
    reference_reasons:dict[int, set[str]] = {}
    trusted_scores:list[float|None] = [None] * count
    trusted_indices:list[int|None] = [None] * count
    runs = contiguous_groups(groups)

    def similarity(left:int, right:int)->float|None:
        key = (left, right)
        if key not in pairs:
            score = compare(left, right)
            if score is not None and (not math.isfinite(score) or not -1 <= score <= 1):
                raise ValueError('voice_review_invalid_pair_score')
            pairs[key] = score
        return pairs[key]

    def probe(index:int, reason:str)->float|None:
        if not usable[index]:
            return None
        reference_reasons.setdefault(index, set()).add(reason)
        if index not in reference:
            score = check_reference(index)
            if score is not None and (not math.isfinite(score) or not -1 <= score <= 1):
                raise ValueError('voice_review_invalid_reference_score')
            reference[index] = score
        return reference[index]

    def reference_bad(index:int)->bool:
        score = reference.get(index)
        return score is not None and score < settings.reference_threshold

    for index in range(count - 1):
        if groups[index] == groups[index + 1]:
            edges[index] = similarity(index, index + 1)
    for index in range(1, count - 1):
        if groups[index - 1] == groups[index] == groups[index + 1]:
            bridges[index] = similarity(index - 1, index + 1)
    for start, stop in runs:
        members = [index for index in range(start, stop) if usable[index]]
        if not members:
            continue
        for index in sorted(set(members[::settings.anchor_interval] + [members[-1]])):
            probe(index, 'periodic_or_endpoint_anchor')
        for index in range(start, stop - 1):
            score = edges[index]
            if usable[index] and usable[index + 1] and score is not None and score < settings.edge_threshold:
                for neighbor in range(max(start, index - 1), min(stop, index + 3)):
                    probe(neighbor, 'neighbor_transition')
                cautions[index].add('relative_voice_transition')
                cautions[index + 1].add('relative_voice_transition')
        for index in range(start + 1, stop - 1):
            previous, following, bridge = edges[index - 1], edges[index], bridges[index]
            if all(usable[neighbor] for neighbor in (index - 1, index, index + 1)):
                if previous is not None and following is not None and bridge is not None:
                    if previous < settings.edge_threshold and following < settings.edge_threshold and bridge >= settings.bridge_threshold:
                        reasons[index].add('both_neighbors_agree_on_another_voice')
                        for neighbor in (index - 1, index, index + 1):
                            probe(neighbor, 'isolated_neighbor_outlier')
        trusted = None
        for index in members:
            if trusted is not None:
                trusted_scores[index] = similarity(trusted, index)
                trusted_indices[index] = trusted
                if trusted_scores[index] is not None and trusted_scores[index] < settings.edge_threshold:
                    for neighbor in range(max(start, index - 1), min(stop, index + 2)):
                        probe(neighbor, 'departure_from_trusted_context')
            score = reference.get(index)
            if score is not None and score >= settings.reference_threshold:
                trusted = index
        failed = [index for index in members if reference_bad(index)]
        for index in failed:
            for neighbor in range(max(start, index - 1), min(stop, index + 2)):
                probe(neighbor, 'context_for_failed_anchor')
        supported = [index for index in members if reference_bad(index) and any(
            reference_bad(neighbor) for neighbor in (index - 1, index + 1) if start <= neighbor < stop and usable[neighbor])]
        passed = [index for index in members if reference.get(index) is not None and not reference_bad(index)]
        spans = set()
        for index in supported:
            left = max((neighbor for neighbor in passed if neighbor < index), default=start - 1) + 1
            right = min((neighbor for neighbor in passed if neighbor > index), default=stop)
            spans.add((left, right))
        for left, right in sorted(spans):
            for index in range(left, right):
                probe(index, 'localize_reference_supported_drift')
        for index in members:
            if not reference_bad(index):
                continue
            adjacent_bad = any(reference_bad(neighbor) for neighbor in (index - 1, index + 1)
                if start <= neighbor < stop and usable[neighbor])
            if adjacent_bad:
                reasons[index].add('reference_supported_voice_drift')
            elif trusted_scores[index] is not None and trusted_scores[index] < settings.edge_threshold:
                reasons[index].add('reference_and_trusted_context_mismatch')
            elif index in (start, stop - 1):
                neighbor = index + 1 if index == start else index - 1
                edge_index = min(index, neighbor)
                if start <= neighbor < stop and usable[neighbor] and edges[edge_index] is not None:
                    if edges[edge_index] < settings.edge_threshold:
                        reasons[index].add('one_sided_endpoint_outlier')
            if not reasons[index]:
                cautions[index].add('reference_only_mismatch_with_stable_context')
    rows = []
    for index in range(count):
        if not usable[index]:
            cautions[index].add('insufficient_reliable_speech')
        if index in reference and reference[index] is None:
            cautions[index].add('reference_unavailable_for_expected_voice')
        rows.append(dict(index=index, previous_score=edges[index - 1] if index else None,
            next_score=edges[index] if index < count - 1 else None, bridge_score=bridges[index],
            reference_score=reference.get(index), reference_checked=index in reference and reference[index] is not None,
            reference_check_reasons=sorted(reference_reasons.get(index, set())),
            trusted_context_index=trusted_indices[index], trusted_context_score=trusted_scores[index],
            eligible=usable[index], candidate=bool(reasons[index]), reasons=sorted(reasons[index]),
            cautions=sorted(cautions[index])))
    return dict(settings=asdict(settings), sentences=rows, candidates=sum(row['candidate'] for row in rows),
        reference_checks=sum(score is not None for score in reference.values()),
        reference_attempts=len(reference), neighbor_comparisons=sum(score is not None for score in edges),
        bridge_comparisons=sum(score is not None for score in bridges), pair_comparisons=len(pairs), groups=len(runs))
