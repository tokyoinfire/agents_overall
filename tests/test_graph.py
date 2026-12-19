import json
import unittest
from unittest.mock import Mock, patch

import httpx
from langchain_openai import ChatOpenAI
from langsmith import tracing_context

from graph import research
from schemas import Decision, Review


def scripted(*actions, minimum=1, satisfied=True):
    model = Mock()
    model.with_structured_output.return_value.invoke.side_effect = [
        Decision(plan="Поиск", done_criteria="Есть материалы" if i == 0 else "Другой критерий",
                 min_sources=minimum if i == 0 else 1, action=a, argument=b)
        for i, (a, b) in enumerate(actions)
    ] + [Review(satisfied=satisfied, reason="Проверка материалов")]
    model.invoke.return_value.text = "Ответ [1]"
    return model


class ResearchTests(unittest.TestCase):
    def test_minimum_cannot_be_lowered(self):
        model = scripted(("read_note", "rag.md"), ("finish", ""), minimum=2)
        state = research("Нужны два источника", model=model)
        self.assertEqual(state.min_sources, 2)
        self.assertEqual(state.done_criteria, "Есть материалы")
        self.assertEqual(state.status, "partial")
        self.assertIn("1/2", state.stop_reason)

    def test_qualitative_review(self):
        model = scripted(("read_note", "rag.md"), ("finish", ""), satisfied=False)
        state = research("Сравни RAG и BM25", model=model)
        self.assertEqual(state.status, "partial")
        self.assertIn("Критерий не выполнен", state.stop_reason)

    def test_review_error(self):
        model = scripted(("read_note", "rag.md"), ("finish", ""))
        model.with_structured_output.return_value.invoke.side_effect = [
            Decision(plan="Поиск", done_criteria="Есть материал", min_sources=1,
                     action="read_note", argument="rag.md"), RuntimeError()
        ]
        state = research("RAG", max_steps=1, model=model)
        self.assertEqual(state.status, "partial")
        self.assertIn("Ошибка проверки", state.stop_reason)

    def test_citations(self):
        for text in ("Вывод [2]", "Вывод [1] [0]", "Вывод", "Вывод [1, 2]", "Вывод [1] ["):
            with self.subTest(text=text):
                model = scripted(("read_note", "rag.md"), ("finish", ""))
                model.invoke.return_value.text = text
                state = research("RAG", model=model)
                self.assertEqual(state.status, "partial")
                self.assertIn("Ошибка ссылок", state.stop_reason)
                self.assertNotIn("Вывод", state.final_answer)
                self.assertIn("RAG подбирает", state.final_answer)

    def test_finish_without_evidence(self):
        model = scripted(("finish", ""))
        state = research("RAG", model=model)
        self.assertEqual(state.status, "empty")
        self.assertIn("0/1", state.stop_reason)
        model.invoke.assert_not_called()

    def test_last_step_can_complete(self):
        state = research("RAG", max_steps=2)
        self.assertEqual(state.status, "complete")
        self.assertIsNone(state.pending_result)
        self.assertEqual(state.tool_results[-1].references, ["rag.md"])
        self.assertNotIn("RAG подбирает", state.tool_results[-1].model_dump_json())

    @patch("tools.httpx.get")
    def test_repeated_source_counts_once(self, get):
        get.return_value.json.return_value = {
            "query": {"pages": [{"title": "Python", "extract": "Язык программирования"}]}
        }
        model = scripted(("search_wikipedia", "Python"), ("search_wikipedia", "Питон"),
                         ("finish", ""), minimum=2)
        state = research("Два источника", model=model)
        self.assertEqual(len(state.notes), 1)
        self.assertEqual(state.status, "partial")

    def test_trace(self):
        with self.assertLogs("research", level="INFO") as captured:
            research("RAG")
        nodes = [record.getMessage().split(" | ")[0] for record in captured.records]
        self.assertEqual(nodes[:7], ["planner", "actor", "observation"] * 2 + ["planner"])
        self.assertEqual(nodes[-2:], ["check", "finalization"])

    def test_langsmith_events(self):
        client = Mock()
        with tracing_context(enabled=True, client=client, project_name="test-research"):
            research("RAG")
        names = {call.kwargs["name"] for call in client.create_run.call_args_list}
        self.assertTrue({"research-assistant", "planner", "actor", "observation",
                         "check", "finalization", "search_notes", "read_note"} <= names, names)
        self.assertTrue(client.update_run.called)

    def test_too_few_distinct_citations(self):
        model = scripted(("read_note", "rag.md"), ("read_note", "bm25.md"),
                         ("finish", ""), minimum=2)
        model.invoke.return_value.text = "Вывод [1] [1]"
        state = research("Два источника", model=model)
        self.assertEqual(state.status, "partial")
        self.assertIn("Ошибка ссылок", state.stop_reason)

    def test_local(self):
        state = research("Сравни BM25 и векторный поиск")
        self.assertEqual([s.reference for s in state.notes], ["bm25.md", "semantic.md"])
        self.assertEqual(state.current_step, 3)
        self.assertIn("[2] semantic.md", state.final_answer)

    def test_limit(self):
        state = research("BM25 и эмбеддинги", 2)
        self.assertEqual(state.stop_reason, "Лимит шагов")
        self.assertEqual(len(state.notes), 1)

    def test_empty(self):
        state = research("Астрономия")
        self.assertFalse(state.notes)
        self.assertEqual(state.current_step, 1)

    def test_repeat(self):
        model = scripted(("search_notes", "RAG"), ("search_notes", " rag "))
        state = research("RAG", model=model)
        self.assertTrue(state.stop_reason.startswith("Повтор действия"))
        self.assertEqual(state.current_step, 1)
        self.assertFalse(state.notes)

    @patch("tools.httpx.get", side_effect=httpx.TimeoutException("timeout"))
    def test_errors(self, get):
        model = scripted(("read_note", "../tasks.md"), ("search_wikipedia", "Python"))
        state = research("Python", model=model)
        self.assertTrue(state.stop_reason.startswith("Две ошибки"))
        self.assertIn("Некорректный", state.observations[0])
        self.assertIn("TimeoutException", state.observations[1])

    def test_model_error_preserves_notes(self):
        model = scripted(("read_note", "rag.md"), ("finish", ""))
        model.invoke.side_effect = RuntimeError()
        state = research("RAG", model=model)
        self.assertIn("Ошибка синтеза", state.stop_reason)
        self.assertIn("RAG подбирает", state.final_answer)

    @patch("tools.httpx.get")
    def test_openai_protocol(self, get):
        get.return_value.json.return_value = {
            "query": {"pages": [{"title": "Python", "extract": "Язык программирования"}]}
        }
        requests = []

        def respond(request):
            payload = json.loads(request.content)
            requests.append(payload)
            message = {"role": "assistant", "content": "Язык программирования [1]"}
            if "tools" in payload:
                action = "search_wikipedia" if len(requests) == 1 else "finish"
                name = payload["tools"][0]["function"]["name"]
                args = dict(plan="Найти определение", done_criteria="Есть определение", min_sources=1,
                            action=action, argument="Python")
                if name == "Review":
                    args = dict(satisfied=True, reason="Определение найдено")
                message = {"role": "assistant", "content": None, "tool_calls": [{
                    "id": "call_1", "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)}
                }]}
            return httpx.Response(200, json={
                "id": "test", "model": "gpt-4o-mini", "object": "chat.completion",
                "created": 1, "choices": [{"index": 0, "message": message,
                                           "finish_reason": "stop"}]
            })

        with httpx.Client(transport=httpx.MockTransport(respond)) as client:
            model = ChatOpenAI(api_key="fake", model="gpt-4o-mini", http_client=client,
                               max_retries=0)
            state = research("Python", model=model)
        self.assertEqual(len(requests), 4, state.stop_reason)
        self.assertEqual(state.status, "complete")
        self.assertIn("Язык программирования", requests[1]["messages"][-1]["content"])
        self.assertIn("https://ru.wikipedia.org/wiki/Python", state.final_answer)
        self.assertTrue(state.final_answer.startswith("Язык программирования [1]"))
