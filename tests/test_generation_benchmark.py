import pytest

from app.generation_benchmark import (
    build_judge_messages,
    citation_flags,
    parse_judge_verdict,
    strip_think,
    summarize_generation,
)


class TestStripThink:
    def test_removes_closed_think_block(self):
        cleaned, had_think = strip_think("<think>reasoning here</think>\nFinal answer.")
        assert cleaned == "Final answer."
        assert had_think is True

    def test_leaves_plain_text_unchanged(self):
        cleaned, had_think = strip_think("Just an answer.")
        assert cleaned == "Just an answer."
        assert had_think is False

    def test_removes_unclosed_think_block(self):
        cleaned, had_think = strip_think("Prefix <think>cut off mid-thought")
        assert cleaned == "Prefix"
        assert had_think is True


class TestCitationFlags:
    def test_detects_full_filename_and_ignores_bare_stem_words(self):
        ctx = {"01_monobert_reranking_2019.pdf"}
        corpus = ctx | {"02_dpr_dense_retrieval_2020.pdf", "bert.pdf"}

        assert citation_flags("See 01_monobert_reranking_2019.pdf.", ctx, corpus) == {
            "cites_context_source": True,
            "cites_outside_source": False,
        }
        assert citation_flags(
            "In 01_monobert_reranking_2019.pdf, BERT is used as a reranker.", ctx, corpus
        ) == {
            "cites_context_source": True,
            "cites_outside_source": False,
        }

    def test_detects_outside_source_and_no_citations(self):
        ctx = {"01_monobert_reranking_2019.pdf"}
        corpus = ctx | {"02_dpr_dense_retrieval_2020.pdf"}

        assert citation_flags("From 02_dpr_dense_retrieval_2020.pdf.", ctx, corpus) == {
            "cites_context_source": False,
            "cites_outside_source": True,
        }
        assert citation_flags("No paper mentioned.", ctx, corpus) == {
            "cites_context_source": False,
            "cites_outside_source": False,
        }


class TestParseJudgeVerdict:
    def test_parses_valid_json(self):
        verdict = parse_judge_verdict(
            '{"supported": "yes", "answers_question": "partial", '
            '"abstained": false, "rationale": "Missing second part."}'
        )
        assert verdict == {
            "supported": "yes",
            "answers_question": "partial",
            "abstained": False,
            "rationale": "Missing second part.",
        }

    def test_parses_json_wrapped_in_think_and_prose(self):
        raw = (
            "<think>checking...</think>\nHere is the evaluation:\n"
            '{"supported": "no", "answers_question": "no", '
            '"abstained": true, "rationale": "Abstained."}\nDone.'
        )
        verdict = parse_judge_verdict(raw)
        assert verdict is not None
        assert verdict["supported"] == "no"
        assert verdict["abstained"] is True

    def test_rejects_invalid_label_or_garbage(self):
        assert (
            parse_judge_verdict(
                '{"supported": "maybe", "answers_question": "yes", "abstained": false}'
            )
            is None
        )
        assert parse_judge_verdict("not json at all") is None


class TestBuildJudgeMessages:
    def test_formats_question_context_and_answer(self):
        msgs = build_judge_messages(
            "What is DPR?",
            [{"source": "dpr.pdf", "content": "Dense Passage Retrieval."}],
            "It is Dense Passage Retrieval (dpr.pdf).",
        )
        assert msgs[0]["role"] == "system"
        assert "QUESTION:\nWhat is DPR?" in msgs[1]["content"]
        assert "[Source: dpr.pdf]\nDense Passage Retrieval." in msgs[1]["content"]
        assert "ANSWER:\nIt is Dense Passage Retrieval (dpr.pdf)." in msgs[1]["content"]


class TestSummarizeGeneration:
    def test_computes_cross_judge_agreement_and_excludes_errors_from_latency(self):
        v_yes = {"supported": "yes", "answers_question": "yes", "abstained": False}
        v_part = {"supported": "partial", "answers_question": "yes", "abstained": False}
        records = [
            {
                "query_id": "q1",
                "generations": {
                    "groq": {
                        "error": None,
                        "latency_ms": 100.0,
                        "prompt_tokens": 50,
                        "completion_tokens": 20,
                        "had_think_block": True,
                        "citations": {"cites_context_source": True, "cites_outside_source": False},
                        "judgments": {
                            "groq": {"verdict": v_yes},
                            "deepseek": {"verdict": v_part},
                        },
                    },
                    "deepseek": {
                        "error": None,
                        "latency_ms": 500.0,
                        "prompt_tokens": 60,
                        "completion_tokens": 30,
                        "had_think_block": False,
                        "citations": {"cites_context_source": True, "cites_outside_source": True},
                        "judgments": {
                            "groq": {"verdict": v_yes},
                            "deepseek": {"verdict": v_yes},
                        },
                    },
                },
            },
            {
                "query_id": "q2",
                "generations": {
                    "groq": {
                        "error": "RateLimitError: 429",
                        "latency_ms": 9999.0,
                        "prompt_tokens": None,
                        "completion_tokens": None,
                        "had_think_block": False,
                        "citations": {},
                        "judgments": {},
                    },
                    "deepseek": {
                        "error": None,
                        "latency_ms": 700.0,
                        "prompt_tokens": 40,
                        "completion_tokens": 25,
                        "had_think_block": False,
                        "citations": {"cites_context_source": False, "cites_outside_source": False},
                        "judgments": {
                            "groq": {"verdict": v_part},
                            "deepseek": {"verdict": v_part},
                        },
                    },
                },
            },
        ]

        summary = summarize_generation(records, ["groq", "deepseek"])

        assert summary["groq"]["n"] == 2
        assert summary["groq"]["errors"] == 1
        assert summary["groq"]["latency_ms"] == {"p50": 100.0, "p95": 100.0}
        assert summary["groq"]["think_block_rate"] == pytest.approx(1.0)
        assert summary["groq"]["cross_judge"]["supported_mean"] == pytest.approx(0.5)
        assert summary["groq"]["judge_agreement"] == {
            "supported": 0.0,
            "answers_question": 1.0,
            "n_compared": 1,
        }

        assert summary["deepseek"]["errors"] == 0
        assert summary["deepseek"]["tokens"] == {"prompt": 100, "completion": 55}
        assert summary["deepseek"]["cross_judge"]["supported_mean"] == pytest.approx(0.75)
        assert summary["deepseek"]["judge_agreement"] == {
            "supported": 1.0,
            "answers_question": 1.0,
            "n_compared": 2,
        }
