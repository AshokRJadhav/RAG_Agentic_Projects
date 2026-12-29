from typing import Any, Dict

from app.evaluation import (
    cosine_similarity,
    derive_answer_metrics,
    fuzzy_partial_ratio,
    fuzzy_ratio,
    normalize_combined_judgment,
    rouge_scores,
)

from app.graph import GraphState


class AnswerEvaluator:

    def __init__(
        self,
        judge,
        thresholds,
        evaluation_config,
        embeddings=None,
    ):
        self.judge = judge
        self.thresholds = thresholds
        self.evaluation_config = evaluation_config
        self.embeddings = embeddings

    # ------------------------------------------
    # Reference-based answer metrics
    # ------------------------------------------

    def _reference_metrics(
        self,
        answer: str,
        reference: str,
    ) -> Dict[str, Any]:

        metrics = {
            **rouge_scores(reference, answer),

            "fuzzy_ratio": fuzzy_ratio(
                reference,
                answer,
            ),

            "fuzzy_partial_ratio": fuzzy_partial_ratio(
                reference,
                answer,
            ),

            "semantic_similarity": None,
        }

        if self.embeddings is not None:

            try:

                reference_vector, answer_vector = (
                    self.embeddings.embed_documents(
                        [reference, answer]
                    )
                )

                metrics["semantic_similarity"] = (
                    cosine_similarity(
                        reference_vector,
                        answer_vector,
                    )
                )

            except Exception as exc:

                metrics["semantic_similarity_error"] = str(exc)

        return metrics

    # ------------------------------------------
    # Answer quality thresholds
    # ------------------------------------------

    def _answer_passed(
        self,
        metrics: Dict[str, Any],
    ) -> bool:

        return (
            metrics.get("grounding_percent", 0.0)
            >= float(
                self.thresholds.get(
                    "grounding_percent",
                    80
                )
            )

            and metrics.get("supported_claims_percent", 0.0)
            >= float(
                self.thresholds.get(
                    "supported_claims_percent",
                    90
                )
            )

            and metrics.get("hallucinated_claims_percent", 100.0)
            <= float(
                self.thresholds.get(
                    "hallucinated_claims_percent",
                    10
                )
            )

            and metrics.get("relevancy", 0)
            >= int(
                self.thresholds.get(
                    "relevancy",
                    1
                )
            )
        )

    # ------------------------------------------
    # Answer evaluation LangGraph node
    # ------------------------------------------

    def evaluate_answer_node(
        self,
        state: GraphState,
    ) -> GraphState:

        retry_count = int(
            state.get("answer_retries", 0)
        )

        state["needs_answer_retry"] = False

        # Evaluation disabled
        if not state.get("evaluation_enabled", True):

            state["answer_evaluation"] = {
                "status": "disabled",
                "mode": "disabled",
                "passed": None,
                "metrics": {},
                "reference_metrics": {},
                "retries": retry_count,
                "attempts": [],
            }

            return state

        context = state.get("approved_context", [])

        # ------------------------------------------
        # LLM answer judge
        # ------------------------------------------

        raw_judgment = self.judge.evaluate_answer(
            state["question"],
            state.get("answer", ""),
            context,
        )

        if raw_judgment.get("error"):

            reference = state.get("reference_answer")

            evaluation = {
                "status": "error",
                "mode": "llm_judge",
                "passed": None,
                "metrics": {},

                "reference_metrics": (
                    self._reference_metrics(
                        state.get("answer", ""),
                        reference,
                    )
                    if reference
                    else {}
                ),

                "summary": raw_judgment["error"],
                "retries": retry_count,
            }

            history = list(
                state.get("answer_history", [])
            )

            history.append(dict(evaluation))

            evaluation["attempts"] = history

            state["answer_history"] = history
            state["answer_evaluation"] = evaluation

            return state

        # ------------------------------------------
        # Normalize judge output
        # ------------------------------------------

        normalized = normalize_combined_judgment(
            raw_judgment
        )["answer"]

        derived = derive_answer_metrics(
            raw_judgment
        )

        support_by_id = {
            item["source_id"]: item
            for item in normalized["source_support"]
        }

        complete_source_support = [
            support_by_id.get(
                f"S{rank}",
                {
                    "source_id": f"S{rank}",
                    "supports_answer": False,
                    "reason": "Judge omitted this source.",
                },
            )
            for rank in range(1, len(context) + 1)
        ]

        supporting_source_count = sum(
            bool(item["supports_answer"])
            for item in complete_source_support
        )

        grounding_percent = (
            100.0
            * supporting_source_count
            / len(complete_source_support)
            if complete_source_support
            else 0.0
        )

        # ------------------------------------------
        # Calculate answer metrics
        # ------------------------------------------

        metrics = {
            "grounding_percent": grounding_percent,

            "supported_claims_percent": derived[
                "tp_percent"
            ],

            "hallucinated_claims_percent": derived[
                "fp_percent"
            ],

            "claim_completeness_percent": derived[
                "claim_completeness_percent"
            ],

            "relevancy": derived["relevancy"],

            "source_count": len(
                complete_source_support
            ),

            "supporting_source_count": supporting_source_count,

            "claim_counts": derived["claim_counts"],
        }

        # ------------------------------------------
        # ROUGE, Fuzzy and semantic similarity
        # ------------------------------------------

        reference = state.get("reference_answer")

        reference_metrics = (
            self._reference_metrics(
                state.get("answer", ""),
                reference,
            )
            if reference
            else {}
        )

        passed = self._answer_passed(metrics)

        evaluation = {
            "status": "complete",
            "mode": "llm_judge",
            "passed": passed,
            "metrics": metrics,
            "reference_metrics": reference_metrics,
            "source_support": complete_source_support,
            "claims": normalized["claims"],

            "answerable_from_sources": normalized[
                "answerable_from_sources"
            ],

            "summary": (
                normalized.get("reason")
                or (
                    "Answer met the configured teaching thresholds."
                    if passed
                    else "Answer is below one or more teaching thresholds."
                )
            ),

            "retries": retry_count,
        }

        history = list(
            state.get("answer_history", [])
        )

        history.append(dict(evaluation))

        evaluation["attempts"] = history

        state["answer_history"] = history
        state["answer_evaluation"] = evaluation

        # ------------------------------------------
        # Retry answer generation
        # ------------------------------------------

        max_retries = int(
            self.evaluation_config.get(
                "max_answer_retries",
                1
            )
        )

        if not passed and retry_count < max_retries:

            state["answer_retries"] = retry_count + 1

            state["strict_generation"] = True

            state["needs_answer_retry"] = True

        return state

    # ------------------------------------------
    # Conditional routing
    # ------------------------------------------

    @staticmethod
    def route_after_answer(
        state: GraphState,
    ) -> str:

        if state.get("needs_answer_retry"):
            return "retry"

        return "finish"