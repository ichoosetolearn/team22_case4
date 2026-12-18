import httpx

class WikipediaAdapter:
    """Адаптер к MediaWiki API (ru.wikipedia.org)."""

    def __init__(self, base_url: str, timeout: float, enabled: bool):
        self.base_url = base_url
        self.timeout = timeout
        self.enabled = enabled

    async def search(self, query: str, top_k: int = 3) -> tuple[list[dict], str]:
        if not self.enabled:
            return [], "disabled"
        params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "format": "json",
            "utf8": 1,
            "srlimit": top_k,
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.get(
                    self.base_url,
                    params=params,
                    headers={"User-Agent": "RAG-Prototype/1.0"},
                )
                resp.raise_for_status()
                data = resp.json()
        except httpx.TimeoutException:
            return [], "timeout"
        except httpx.HTTPStatusError:
            return [], "error"
        except httpx.RequestError:
            return [], "unavailable"

        items = data.get("query", {}).get("search", [])
        results: list[dict] = []
        for rank, item in enumerate(items, start=1):
            title = item["title"]
            results.append(
                {
                    "doc_id": title,
                    "source_type": "external",
                    "rank": rank,
                    "score": 0.0,
                    "excerpt": item.get("snippet", "")[:400],
                    "url": f"https://ru.wikipedia.org/wiki/{title.replace(' ', '_')}",
                }
            )
        return results, "ok"
