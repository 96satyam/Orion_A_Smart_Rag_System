# libs/eval/harness.py
import json
import time
import pandas as pd
from typing import Any, Dict
from langchain_openai import ChatOpenAI
from langchain_community.callbacks.manager import get_openai_callback

class EvaluationHarness:
    """
    A harness to evaluate a RAG pipeline's performance on a golden dataset.
    It measures latency, cost (for OpenAI models), and correctness using an LLM judge.
    """
    def __init__(self, rag_chain: Any, judge_llm: ChatOpenAI):
        self.rag_chain = rag_chain
        self.judge_llm = judge_llm
        print("Evaluation Harness initialized.")

    def _score_correctness(self, question: str, generated_answer: str, ground_truth_answer: str) -> Dict[str, Any]:
        """Uses an LLM judge to score the generated answer against the ground truth."""
        prompt = f"""
        You are an impartial judge evaluating an answer from a RAG system.
        Score the generated answer on a scale of 1 to 5 based on its factual consistency with the ground-truth answer.
        5 means completely faithful and accurate. 1 means completely incorrect.
        Provide your reasoning, then the score in the format "SCORE: [score]".

        Question: {question}
        Ground-Truth Answer: {ground_truth_answer}
        Generated Answer: {generated_answer}

        Reasoning:
        """
        try:
            response = self.judge_llm.invoke(prompt)
            score_text = response.content.split("SCORE:")[-1].strip()
            score = int(score_text)
            reasoning = response.content.split("SCORE:")[0].strip()
            return {"score": score, "reasoning": reasoning}
        except Exception:
            return {"score": 0, "reasoning": "Failed to parse judge's score."}

    def run(self, dataset_path: str, llm_provider: str) -> pd.DataFrame:
        """Runs the evaluation against the entire dataset."""
        results = []
        with open(dataset_path, 'r') as f:
            for line in f:
                item = json.loads(line)
                question = item["question"]
                ground_truth = item["ground_truth_answer"]

                print(f"\nEvaluating question: {question}")

                start_time = time.time()
                # Use a context manager to track token usage and cost for OpenAI models
                if llm_provider == "openai":
                    with get_openai_callback() as cb:
                        generated_answer = self.rag_chain.invoke(question)
                        cost = cb.total_cost
                else:
                    generated_answer = self.rag_chain.invoke(question)
                    cost = 0.0 # Cost tracking for other providers is not yet implemented

                latency = time.time() - start_time
                correctness = self._score_correctness(question, generated_answer, ground_truth)

                results.append({
                    "question": question,
                    "generated_answer": generated_answer,
                    "latency_s": round(latency, 2),
                    "cost_usd": round(cost, 6),
                    "correctness_score": correctness["score"],
                    "judge_reasoning": correctness["reasoning"]
                })
        return pd.DataFrame(results)