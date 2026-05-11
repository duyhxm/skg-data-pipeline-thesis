# ArXiv Quick Reference - For Agent Implementation

**Location**: `scripts/quality/experiments/arxiv_library_exploration/`
**Status**: ✅ READY FOR USE
**Sample Data**: 9 real papers in `results/arxiv_sample_results.json`

---

## 30-Second API Summary

```python
import arxiv

# Create search
search = arxiv.Search(
    query='author:"Vaswani"',           # Query string (any arxiv query syntax)
    max_results=100,                    # Optional limit
    sort_by=arxiv.SortCriterion.SubmittedDate  # ⚠️ Use enum, NOT string
)

# Execute with Client (not deprecated)
client = arxiv.Client()
for paper in client.results(search):
    print(paper.title)
    print(paper.arxiv_id)
    print([a.name for a in paper.authors])
    print(paper.pdf_url)
```

---

## Field Reference (arxiv.Result)

| Field | Type | Always Present | Example |
|-------|------|---|---------|
| `entry_id` | str | ✅ | `http://arxiv.org/abs/1706.03762v7` |
| `arxiv_id` | str | ✅ | `1706.03762v7` |
| `title` | str | ✅ | `"Attention Is All You Need"` |
| `authors` | list[Author] | ✅ | Objects with `.name` attribute |
| `summary` | str | ✅ | Paper abstract |
| `published` | datetime | ✅ | Submission date |
| `updated` | datetime | ✅ | Last update date |
| `pdf_url` | str | ✅ | Direct link to PDF |
| `primary_category` | str | ✅ | `"cs.CL"` |
| `categories` | list[str] | ✅ | `["cs.CL", "cs.LG"]` |
| `comment` | str | ❌ | Page count, venue info |
| `journal_ref` | str | ❌ | Published journal ref |
| `doi` | str | ❌ | Digital Object ID |

---

## Query Patterns (All Tested ✅)

```python
# By title
arxiv.Search(query='title:"attention is all you need"')

# By author
arxiv.Search(query='author:"Vaswani"')

# By multiple authors
arxiv.Search(query='author:"Vaswani" AND author:"Shazeer"')

# By title AND author
arxiv.Search(query='title:"transformer" AND author:"Vaswani"')

# Free text (all fields)
arxiv.Search(query='neural networks')

# By category
arxiv.Search(query='cat:cs.LG')

# By category AND date range
arxiv.Search(query='cat:cs.LG AND submittedDate:[202301010000 TO 202312312359]')

# Avoid these (will error):
# arxiv.Search(query='author:Vaswani')  # Missing quotes for multi-word
# arxiv.Search(sort_by="submittedDate")  # String instead of enum
```

---

## Sort Options

```python
# Available SortCriterion enums:
arxiv.SortCriterion.Relevance        # Default, ranked by query relevance
arxiv.SortCriterion.SubmittedDate    # By submission date
arxiv.SortCriterion.UpdatedDate      # By last update date

# Available SortOrder enums:
arxiv.SortOrder.Ascending            # Oldest first
arxiv.SortOrder.Descending           # Newest first (default)
```

---

## Common Implementation Patterns

### Extract Authors Safely
```python
# Works even if authors list is incomplete
author_names = [author.name for author in paper.authors]
author_string = ", ".join(author_names)
```

### Handle Optional Fields
```python
# Safe defaults for optional fields
comment = paper.comment or "(no comment)"
doi = paper.doi or "N/A"
journal_ref = paper.journal_ref or "Unpublished"
```

### Batch Processing
```python
# Generator supports streaming without RAM explosion
search = arxiv.Search(query="...", max_results=100000)
client = arxiv.Client()

for i, paper in enumerate(client.results(search)):
    process(paper)
    if (i + 1) % 100 == 0:
        print(f"Processed {i + 1} papers...")
```

---

## Sample Data for Testing

**Location**: `results/arxiv_sample_results.json`

Contains 9 real papers:
- 3 from title:"attention is all you need"
- 3 by author:"Vaswani"
- 3 from category cs.LG (2023)

Each paper has all 13 fields populated. Use for:
- Unit test fixtures
- Schema validation
- Data type inference
- Mapper testing

---

## Artifacts Available

| Artifact | Use Case | Location |
|----------|----------|----------|
| `explore_arxiv.py` | Regenerate schema if library updates | Same folder |
| `README.md` | Full guidelines + implementation tips | Same folder |
| `DELIVERABLES.md` | Summary of findings | Same folder |
| `arxiv_api_schema.json` | Enum defaults, field types | results/ |
| `arxiv_api_exploration_full.json` | Full introspection data | results/ |
| `arxiv_sample_results.json` | Real test data (9 papers) | results/ |

---

## Gotchas ⚠️

| Gotcha | Solution |
|--------|----------|
| `sort_by="submittedDate"` → `.value` error | Use `sort_by=arxiv.SortCriterion.SubmittedDate` |
| `Search.results()` → Deprecation warning | Use `Client().results(search)` |
| `authors` is list of objects, not strings | Extract `.name` attribute: `[a.name for a in authors]` |
| `comment`, `doi`, `journal_ref` can be None | Check before use or provide defaults |
| `entry_id` is full URL, not just ID | Extract with: `paper.arxiv_id` (clean format) |

---

## Commands

```bash
# Regenerate schema (e.g., after arxiv library update)
uv run python scripts/quality/experiments/arxiv_library_exploration/explore_arxiv.py

# View schema reference
cat scripts/quality/experiments/arxiv_library_exploration/results/arxiv_api_schema.json | jq .

# View sample papers
cat scripts/quality/experiments/arxiv_library_exploration/results/arxiv_sample_results.json | jq '.samples.detailed_samples | keys'

# Read implementation guidelines
cat scripts/quality/experiments/arxiv_library_exploration/README.md
```

---

## Ready to Code? 

Copy any of the 9 sample papers from `arxiv_sample_results.json` into test fixtures and start implementing the mapper! All schema information you need is documented above.
