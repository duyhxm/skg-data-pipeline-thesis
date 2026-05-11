import re

import arxiv


def clean_title(title: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z ]+", " ", title)
    return re.sub(r"\s+", " ", cleaned).strip()


def search_and_print(query_str: str, *, max_results: int = 3) -> None:
    print(f"\n--- Testing Query: {query_str} ---")
    search = arxiv.Search(query=query_str, max_results=max_results)
    client = arxiv.Client()
    try:
        results = list(client.results(search))
        print(f"Found {len(results)} results.")
        for idx, result in enumerate(results, 1):
            short_id = result.get_short_id() if hasattr(result, "get_short_id") else "unknown"
            print(f"{idx}. {result.title} ({short_id})")
    except Exception as exc:
        print(f"Error: {exc}")


if __name__ == "__main__":
    source_title = "Attention Is All You Need"
    source_authors = ["Ashish Vaswani", "Noam Shazeer", "Niki Parmar"]
    cleaned = clean_title(source_title)
    first_author_last = source_authors[0].split()[-1]
    all_author_lasts = [name.split()[-1] for name in source_authors[:3]]

    strategy_queries = [
        ("exact_title_and_first_author", f'title:"{cleaned}" AND author:"{first_author_last}"'),
        ("fuzzy_title_and_first_author", f'title:{cleaned} AND author:"{first_author_last}"'),
        ("exact_title_only", f'title:"{cleaned}"'),
        (
            "all_authors",
            " AND ".join(f'author:"{last}"' for last in all_author_lasts),
        ),
    ]

    print("Running ArXiv strategy smoke test with T-02 query shapes")
    for strategy_name, query in strategy_queries:
        print(f"\n=== Strategy: {strategy_name} ===")
        search_and_print(query)
