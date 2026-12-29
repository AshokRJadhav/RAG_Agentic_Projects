from typing import Any, Dict, Optional

from app.benchmarks import metadata_document_id, relevant_document_ids
from app.evaluation import evaluate_search_metrics, normalize_combined_judgment
from app.graph import GraphState


class SearchEvaluator:

    def __init__(
        self,
        judge,
        thresholds,
        evaluation_config,
        relevance_grade=2.0,
    ):
        self.judge = judge
        self.thresholds = thresholds
        self.evaluation_config = evaluation_config
        self.relevance_grade = relevance_grade

    def _search_passed(self, metrics: Dict[str, Any]) -> bool:

        return (
            metrics.get("precision_at_k", 0.0)
            >= float(self.thresholds.get("precision_at_k", 0.8))

            and metrics.get("reciprocal_rank", 0.0)
            >= float(self.thresholds.get("reciprocal_rank", 0.8))

            and metrics.get("ndcg_at_k", 0.0)
            >= float(self.thresholds.get("ndcg_at_k", 0.8))
        )

    def evaluate_search_node(self, state: GraphState) -> GraphState:

        context = state.get("context", [])
        sources = [dict(source) for source in state.get("sources", [])]

        retry_count = int(state.get("search_retries", 0))
        state["needs_search_retry"] = False

        # Evaluation disabled
        if not state.get("evaluation_enabled", True):

            for source in sources:
                source["used_for_answer"] = True

            state["approved_context"] = context
            state["sources"] = sources

            state["search_evaluation"] = {
                "status": "disabled",
                "mode": "disabled",
                "passed": None,
                "metrics": {},
                "items": [],
                "retries": retry_count,
                "attempts": [],
            }

            return state

        relevant_documents = state.get("relevant_documents")
        total_relevant: Optional[int] = None

        # ------------------------------------------
        # Benchmark evaluation
        # ------------------------------------------

        if relevant_documents is not None:

            mode = "benchmark_labels"

            gold_ids = relevant_document_ids(relevant_documents)
            total_relevant = len(gold_ids)

            grades = [
                3.0
                if metadata_document_id(doc.metadata) in gold_ids
                else 0.0
                for doc in context
            ]

            items = [
                {
                    "source_id": f"S{rank}",
                    "rank": rank,
                    "grade": grade,
                    "reason": (
                        "Matches a labeled relevant source page."
                        if grade >= self.relevance_grade
                        else "Not in the labeled relevant source-page set."
                    ),
                }
                for rank, grade in enumerate(grades, start=1)
            ]

            rewritten_query = state["question"]

            answerable_from_sources = any(
                grade >= self.relevance_grade
                for grade in grades
            )

        # ------------------------------------------
        # LLM judge evaluation
        # ------------------------------------------

        else:

            mode = "llm_judge_estimate"

            raw_judgment = self.judge.evaluate_search(
                state["question"],
                context,
            )

            if raw_judgment.get("error"):

                for source in sources:
                    source["used_for_answer"] = True

                state["approved_context"] = context
                state["sources"] = sources

                evaluation = {
                    "status": "error",
                    "mode": mode,
                    "passed": None,
                    "metrics": {},
                    "items": [],
                    "summary": raw_judgment["error"],
                    "retries": retry_count,
                }

                history = list(state.get("search_history", []))
                history.append(dict(evaluation))

                evaluation["attempts"] = history

                state["search_history"] = history
                state["search_evaluation"] = evaluation

                return state

            normalized = normalize_combined_judgment(
                raw_judgment
            )["search"]

            judgment_by_id = {
                item["source_id"]: item
                for item in normalized["documents"]
            }

            items = []
            grades = []

            for rank in range(1, len(context) + 1):

                source_id = f"S{rank}"
                item = judgment_by_id.get(source_id, {})

                grade = float(
                    item.get("relevance_grade", 0.0)
                )

                grades.append(grade)

                items.append({
                    "source_id": source_id,
                    "rank": rank,
                    "grade": grade,
                    "reason": item.get(
                        "reason",
                        "No judge reason returned."
                    ),
                })

            rewritten_query = (
                normalized.get("rewritten_query")
                or state["question"]
            )

            judged_answerable = normalized.get(
                "answerable_from_sources"
            )

            answerable_from_sources = (
                bool(judged_answerable)
                if judged_answerable is not None
                else any(
                    grade >= self.relevance_grade
                    for grade in grades
                )
            )

        # ------------------------------------------
        # Calculate search metrics
        # ------------------------------------------

        metrics = evaluate_search_metrics(
            grades,
            total_relevant=total_relevant,
            threshold=self.relevance_grade,
            graded_ndcg=True,
        )

        if mode == "benchmark_labels" and total_relevant == 0:
            metrics["average_precision_at_k"] = None
            metrics["ndcg_at_k"] = None

        relevant_positions = {
            item["rank"]
            for item in items
            if item["grade"] >= self.relevance_grade
        }

        approved_context = [
            document
            for rank, document in enumerate(context, start=1)
            if rank in relevant_positions
        ]

        for source, item in zip(sources, items):

            source.update({
                "relevance_grade": item["grade"],
                "relevance_reason": item["reason"],
                "used_for_answer": (
                    item["rank"] in relevant_positions
                ),
            })

        # ------------------------------------------
        # Search decision
        # ------------------------------------------

        correct_rejection = (
            (mode == "benchmark_labels" and total_relevant == 0)
            or (
                mode == "llm_judge_estimate"
                and not answerable_from_sources
                and not relevant_positions
            )
        )

        passed = (
            True
            if correct_rejection
            else self._search_passed(metrics)
        )

        evaluation = {
            "status": "complete",
            "mode": mode,
            "passed": passed,
            "metrics": metrics,
            "items": [
                {**source, **item}
                for source, item in zip(sources, items)
            ],
            "answerable_from_sources": answerable_from_sources,
            "summary": (
                "Correctly found no supporting document."
                if correct_rejection
                else "Search met the configured teaching thresholds."
                if passed
                else "Search is below one or more teaching thresholds."
            ),
            "retries": retry_count,
        }

        history_item = dict(evaluation)

        history = list(state.get("search_history", []))
        history.append(history_item)

        evaluation["attempts"] = history

        approved_sources = [
            source
            for source in sources
            if source["used_for_answer"]
        ]

        for answer_rank, source in enumerate(
            approved_sources,
            start=1
        ):
            source["retrieval_source_id"] = source["source_id"]
            source["source_id"] = f"S{answer_rank}"

        state["approved_context"] = approved_context
        state["sources"] = approved_sources

        state["search_history"] = history
        state["search_evaluation"] = evaluation

        # ------------------------------------------
        # Retry search if required
        # ------------------------------------------

        max_retries = int(
            self.evaluation_config.get(
                "max_search_retries",
                1
            )
        )

        if not passed and retry_count < max_retries:

            state["search_retries"] = retry_count + 1

            state["retrieval_query"] = (
                str(rewritten_query).strip()
                or state["question"]
            )

            state["needs_search_retry"] = True

        return state

    @staticmethod
    def route_after_search(state: GraphState) -> str:

        if state.get("needs_search_retry"):
            return "retry"

        if state.get("approved_context"):
            return "generate"

        return "abstain"