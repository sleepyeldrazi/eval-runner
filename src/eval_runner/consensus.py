from __future__ import annotations

from collections import Counter
import math
import re

from eval_runner.models import CandidateResponse, ConsensusResult


class ConsensusEngine:
    STRATEGIES = ("similarity", "quality", "fastest", "majority")

    def __init__(self, strategy: str = "quality") -> None:
        if strategy not in self.STRATEGIES:
            raise ValueError(f"unknown strategy: {strategy}")
        self.strategy = strategy

    def select_best(self, responses: list[CandidateResponse]) -> ConsensusResult:
        if not responses:
            raise ValueError("no responses to score")
        if len(responses) == 1:
            return ConsensusResult(
                selected_response=responses[0],
                strategy=self.strategy,
                confidence=1.0,
                all_responses=responses,
                reasoning="only one response available",
            )
        if self.strategy == "quality":
            return self._quality_vote(responses)
        if self.strategy == "fastest":
            return self._fastest_vote(responses)
        if self.strategy == "majority":
            return self._majority_vote(responses)
        return self._similarity_vote(responses)

    def score_breakdown(self, responses: list[CandidateResponse]) -> list[tuple[str, float]]:
        return [(response.name, self._quality_score(response)) for response in responses]

    def _similarity_vote(self, responses: list[CandidateResponse]) -> ConsensusResult:
        groups: list[list[int]] = []
        used: set[int] = set()
        threshold = 0.55

        for i in range(len(responses)):
            if i in used:
                continue
            group = [i]
            used.add(i)
            for j in range(i + 1, len(responses)):
                if j in used:
                    continue
                similarity = self._token_similarity(responses[i].text, responses[j].text)
                if similarity >= threshold:
                    group.append(j)
                    used.add(j)
            groups.append(group)

        largest_group = max(
            groups,
            key=lambda group: (
                len(group),
                max(self._quality_score(responses[index]) for index in group),
            ),
        )
        best_index = max(largest_group, key=lambda index: self._quality_score(responses[index]))
        confidence = len(largest_group) / len(responses)
        return ConsensusResult(
            selected_response=responses[best_index],
            strategy="similarity",
            confidence=confidence,
            all_responses=responses,
            reasoning=f"selected from the largest similarity group ({len(largest_group)}/{len(responses)} responses)",
        )

    def _quality_vote(self, responses: list[CandidateResponse]) -> ConsensusResult:
        scores = [self._quality_score(response) for response in responses]
        best_index = max(range(len(scores)), key=scores.__getitem__)
        sorted_scores = sorted(scores, reverse=True)
        if len(sorted_scores) > 1 and sorted_scores[0] > 0:
            confidence = (sorted_scores[0] - sorted_scores[1]) / sorted_scores[0]
        else:
            confidence = 1.0
        return ConsensusResult(
            selected_response=responses[best_index],
            strategy="quality",
            confidence=confidence,
            all_responses=responses,
            reasoning=f"highest quality score: {scores[best_index]:.2f}",
        )

    def _fastest_vote(self, responses: list[CandidateResponse]) -> ConsensusResult:
        best_index = min(range(len(responses)), key=lambda index: responses[index].latency_ms)
        latencies = [response.latency_ms for response in responses]
        min_latency = min(latencies)
        avg_latency = sum(latencies) / len(latencies)
        confidence = (avg_latency - min_latency) / avg_latency if avg_latency else 1.0
        return ConsensusResult(
            selected_response=responses[best_index],
            strategy="fastest",
            confidence=confidence,
            all_responses=responses,
            reasoning=f"fastest response: {responses[best_index].latency_ms:.1f}ms",
        )

    def _majority_vote(self, responses: list[CandidateResponse]) -> ConsensusResult:
        normalized = [self._normalize_text(response.text) for response in responses]
        counts = Counter(normalized)
        winner_text, winner_count = counts.most_common(1)[0]
        selected = next(
            response for response in responses if self._normalize_text(response.text) == winner_text
        )
        return ConsensusResult(
            selected_response=selected,
            strategy="majority",
            confidence=winner_count / len(responses),
            all_responses=responses,
            reasoning=f"most common response ({winner_count}/{len(responses)} votes)",
        )

    def _quality_score(self, response: CandidateResponse) -> float:
        text = response.text
        score = 0.0
        length = len(text)

        if 100 <= length <= 2000:
            score += 1.0
        elif 50 <= length <= 3000:
            score += 0.5
        else:
            score += 0.1

        if "```" in text:
            score += 1.0
        if "`" in text:
            score += 0.5
        if "\n\n" in text:
            score += 0.5
        if text.count("\n") > 2:
            score += 0.5
        if re.search(r"^\s*[-*]\s", text, re.MULTILINE) or re.search(r"^\s*\d+\.\s", text, re.MULTILINE):
            score += 0.5

        speed_score = min(response.tokens_per_second / 50.0, 1.0)
        score += speed_score * 0.5
        return score

    def _token_similarity(self, left: str, right: str) -> float:
        left_tokens = set(re.findall(r"[a-z0-9]+", left.lower()))
        right_tokens = set(re.findall(r"[a-z0-9]+", right.lower()))
        if not left_tokens or not right_tokens:
            return 0.0
        intersection = len(left_tokens & right_tokens)
        union = len(left_tokens | right_tokens)
        if union == 0:
            return 0.0
        return intersection / union

    def _normalize_text(self, value: str) -> str:
        return " ".join(value.strip().lower().split())


def round_confidence(value: float) -> float:
    if math.isnan(value) or math.isinf(value):
        return 0.0
    return round(value, 4)
