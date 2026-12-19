import re
from pathlib import Path
from urllib.parse import quote

import httpx
from langchain.tools import tool

from schemas import ReadInput, Result, SearchInput, Source

NOTES = Path(__file__).resolve().parent / "notes"


def documents():
    for path in sorted(NOTES.glob("*.md")):
        if path.is_file() and not path.is_symlink() and path.resolve().parent == NOTES:
            with path.open(encoding="utf-8-sig") as file:
                yield path.name, file.read(4000).strip()


def tokens(text: str) -> set[str]:
    return set(re.findall(r"\w{3,}", text.casefold())) - {
        "как", "что", "для", "чем", "при", "или", "это", "the", "and", "with"
    }


@tool(args_schema=SearchInput)
def search_notes(query: str) -> Result:
    """Find up to three local Markdown notes by keywords."""
    words = tokens(query)
    hits = []
    for name, body in documents():
        score = len(words & tokens(name + " " + body))
        if body:
            score += len(words & tokens(body.splitlines()[0]))
        if score and body:
            hits.append((score, name, body.splitlines()[0][:120]))
    hits.sort(key=lambda hit: -hit[0])
    return Result(sources=[Source(reference=n, text=t) for score, n, t in hits[:3]
                           if score * 2 > hits[0][0]])


@tool(args_schema=ReadInput)
def read_note(filename: str) -> Result:
    """Read a Markdown file selected from search_notes."""
    for name, body in documents():
        if name == filename and body:
            return Result(sources=[Source(reference=name, text=body)])
    return Result(error="Заметка отсутствует или пуста")


@tool(args_schema=SearchInput)
def search_wikipedia(query: str) -> Result:
    """Find introductory extracts from Russian Wikipedia by topic."""
    response = httpx.get(
        "https://ru.wikipedia.org/w/api.php",
        params={
            "action": "query", "generator": "search", "gsrsearch": query,
            "gsrlimit": 3, "prop": "extracts", "exintro": 1, "explaintext": 1,
            "exchars": 900, "exlimit": 3, "format": "json", "formatversion": 2,
        },
        headers={"User-Agent": "ResearchAssistantDemo/1.0 (educational CLI; httpx)"},
        timeout=10,
    )
    response.raise_for_status()
    data = response.json()
    if "error" in data:
        return Result(error="Ошибка API Википедии")
    pages = data.get("query", {}).get("pages", [])
    return Result(sources=[
        Source(reference="https://ru.wikipedia.org/wiki/" + quote(page["title"].replace(" ", "_")),
               text=page["extract"][:900])
        for page in pages if page.get("extract")
    ])


TOOLS = {item.name: item for item in (search_notes, read_note, search_wikipedia)}
