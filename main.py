import argparse
import logging
import os
from pathlib import Path

from dotenv import load_dotenv


def main():
    load_dotenv(Path(__file__).with_name(".env"))
    from graph import research
    parser = argparse.ArgumentParser(description="Research assistant")
    parser.add_argument("goal", help="Вопрос для исследования")
    parser.add_argument("--max-steps", type=int, choices=range(1, 11), default=5)
    parser.add_argument("--llm", action="store_true", help="Включить модель и доступ к Википедии")
    parser.add_argument("--trace", action="store_true", help="Показать шаги графа")
    args = parser.parse_args()
    if not 1 <= len(args.goal.strip()) <= 300:
        parser.error("Введите вопрос длиной от 1 до 300 символов")
    if args.trace:
        logging.basicConfig(format="%(message)s")
        logging.getLogger("research").setLevel(logging.INFO)


    model = None
    if args.llm:
        if not os.getenv("OPENAI_API_KEY"):
            parser.error("Для --llm задайте OPENAI_API_KEY в .env")
        from langchain_openai import ChatOpenAI

        model = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                           timeout=30, max_retries=1)

    state = research(args.goal, args.max_steps, model)
    print(state.final_answer)
    print(f"\nЗавершение: {state.stop_reason} ({state.status})")
    return {"complete": 0, "partial": 3, "empty": 1}[state.status]


if __name__ == "__main__":
    raise SystemExit(main())
