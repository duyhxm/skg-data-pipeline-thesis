# ArXiv Library Exploration

**Purpose**: Document the `arxiv` Python library's API interface, parameters, response schema, and behavior for use in implementing the `arxiv_enrichment` module.

**Status**: ✅ COMPLETE
**Generated**: 2026-04-20

---

## Key Findings

### 1. API Design

The `arxiv` library provides two main entry points:

| Component | Usage | Status |
|-----------|-------|--------|
| `arxiv.Search` | Define a search query | ✅ Current API |
| `arxiv.Client` | Execute searches and iterate results | ✅ Current API |
| `Search.results()` | Execute search (deprecated) | ⚠️ Deprecated |

**Recommendation**: Use `Client.results(search)` instead of `Search.results()` to avoid deprecation warnings.

### 2. Search Parameters

The `arxiv.Search` class accepts:

```python
arxiv.Search(
    query: str = '',                                    # Query string (e.g., 'title:"attention"')
    id_list: list[str] | None = None,                 # Specific arXiv IDs to fetch
    max_results: int | None = None,                   # Max number of results (None = all)
    sort_by: arxiv.SortCriterion = Relevance,         # Sort by enum (NOT string)
    sort_order: arxiv.SortOrder = Descending           # Order by enum
)
```

**Critical Note**: `sort_by` and `sort_order` accept **enum values**, not strings:
- Valid: `arxiv.SortCriterion.SubmittedDate`, `arxiv.SortCriterion.Relevance`
- Invalid: `"submittedDate"`, `"relevance"` (will cause `.value` attribute error)

### 3. Query Syntax Examples

The library supports various query patterns:

```python
# By title
arxiv.Search(query='title:"attention is all you need"')

# By author
arxiv.Search(query='author:"Vaswani"')

# Combined (boolean)
arxiv.Search(query='title:"attention" AND author:"Vaswani"')

# By category
arxiv.Search(query='cat:cs.LG AND submittedDate:[202301010000 TO 202312312359]')

# Free text (all fields)
arxiv.Search(query='machine learning')
```

### 4. Response Schema (arxiv.Result)

Each paper returned is an `arxiv.Result` object with these fields:

| Field | Type | Optional | Notes |
|-------|------|----------|-------|
| `entry_id` | str | ❌ | Full arXiv URL, e.g., `http://arxiv.org/abs/1706.03762v7` |
| `arxiv_id` | str | ❌ | Short ID extracted from entry_id |
| `title` | str | ❌ | Paper title |
| `authors` | list[Author] | ❌ | Author objects with `.name` attribute |
| `summary` | str | ❌ | Abstract (truncated to ~300 chars in full text) |
| `published` | datetime | ❌ | Submission date |
| `updated` | datetime | ❌ | Last update date |
| `pdf_url` | str | ❌ | Direct PDF download URL |
| `primary_category` | str | ❌ | First category, e.g., `cs.CL` |
| `categories` | list[str] | ❌ | All assigned categories |
| `comment` | str | ✅ | Optional paper notes or page count |
| `journal_ref` | str | ✅ | Optional journal publication reference |
| `doi` | str | ✅ | Optional DOI link |
| `links` | list[Link] | ❌ | URLs (abstract, PDF, etc.) as Link objects |

### 5. Test Coverage

The exploration script tested:

✅ **5 search scenarios** (all passing):
- Search by title
- Search by author
- Combined title + author search
- All-fields free text search
- Sorting by SubmittedDate

✅ **3 detailed sample collections** (9 papers total):
- Attention paper search (3 papers)
- Vaswani author search (3 papers)
- Category + date range search (3 papers)

✅ **13 schema fields** documented from live `arxiv.Result` object

### 6. Output Files Generated

```
scripts/quality/experiments/arxiv_library_exploration/results/
├── arxiv_api_schema.json           # Compact schema + enum defaults
├── arxiv_api_exploration_full.json # Detailed inspection with docstrings
└── arxiv_sample_results.json       # 9 real papers for testing/reference
```

Each file is **JSON-serializable** for easy parsing by agents/tools.

---

## Implementation Guidelines for arxiv_enrichment

### Do ✅

- Use `arxiv.Client().results(search)` for current, non-deprecated API
- Pass `sort_by=arxiv.SortCriterion.<ENUM>` (use enum, not string)
- Iterate through `results()` generator to respect API rate limits and memory
- Capture `entry_id`, `arxiv_id`, `title`, `authors`, `summary`, `pdf_url`, `categories` fields
- Handle optional fields (`doi`, `journal_ref`, `comment`) gracefully with fallbacks
- Batch API calls in micro-batches to avoid RAM explosion (similar to OpenReview module)

### Don't ❌

- Use `Search.results()` (deprecated, will warn)
- Pass string values to `sort_by` parameter (causes `.value` attribute error)
- Assume all fields are always populated (use Optional[] types)
- Forget to extract `arxiv_id` from `entry_id` for deterministic paper IDs

---

## Schema Consistency Observation

All search patterns returned **consistent schema**. The `arxiv.Result` class is stable across:
- Free-text queries ("machine learning")
- Boolean queries ('title:"X" AND author:"Y"')
- Category + date filters ('cat:cs.LG AND ...')
- Sorting options (Relevance, SubmittedDate)

This means mapper logic can be **simple and non-branching**—no need for conditional schema handling per query type.

---

## Next Steps

1. ✅ Share schema files with agent during `arxiv_enrichment` implementation
2. ✅ Use enum definitions from `arxiv.SortCriterion` and `arxiv.SortOrder` in config/code
3. ✅ Test with multi-author papers and category filtering in unit tests
4. ✅ Follow the micro-batching pattern from `openreview_collection` for API efficiency

---

## Commands to Regenerate

```bash
# Rerun the exploration to update schema documentation
uv run python scripts/quality/experiments/arxiv_library_exploration/explore_arxiv.py

# The results are human-readable JSON files suitable for agent reference
cat scripts/quality/experiments/arxiv_library_exploration/results/arxiv_api_schema.json | jq .
```
