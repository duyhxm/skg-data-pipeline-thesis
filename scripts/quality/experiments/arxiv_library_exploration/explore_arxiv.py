"""
Purpose: Explore arxiv library API to understand parameters, response schema, and behavior.
Lifecycle: PERMANENT

This script discovers:
1. Query parameters and their effects (title, author, sort_by, max_results, etc.)
2. Response data structure and field types
3. Consistency of schema across different query types
4. Data field availability and optionality

Results are saved to JSON for agent reference during arxiv_enrichment module implementation.
"""

import inspect
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict


def explore_arxiv_library() -> Dict[str, Any]:
    """Explore the arxiv library API and document its interface."""

    print("=" * 80)
    print("ArXiv Library Exploration")
    print("=" * 80)

    try:
        import arxiv

        print("✓ arxiv library imported successfully")
        print(
            f"  Version: {arxiv.__version__ if hasattr(arxiv, '__version__') else 'unknown'}"
        )
    except ImportError as e:
        print(f"✗ Failed to import arxiv: {e}")
        return {"error": str(e)}

    exploration_results = {
        "timestamp": datetime.now().isoformat(),
        "arxiv_version": getattr(arxiv, "__version__", "unknown"),
        "api_inspection": {},
        "parameter_exploration": {},
        "schema_samples": {},
    }

    # ============================================================================
    # 1. INSPECT ARXIV.CLIENT CLASS
    # ============================================================================
    print("\n" + "=" * 80)
    print("1. INSPECTING arxiv.Client CLASS")
    print("=" * 80)

    try:
        client = arxiv.Client()
        print("✓ Created arxiv.Client instance")

        # Inspect the Client class
        client_class_info = {
            "class_name": "arxiv.Client",
            "module": arxiv.Client.__module__,
            "methods": {},
        }

        # Get public methods
        for name, method in inspect.getmembers(client, predicate=inspect.ismethod):
            if not name.startswith("_"):
                try:
                    sig = inspect.signature(method)
                    client_class_info["methods"][name] = {
                        "signature": str(sig),
                        "docstring": (
                            inspect.getdoc(method)[:200]
                            if inspect.getdoc(method)
                            else None
                        ),
                    }
                except Exception as e:
                    client_class_info["methods"][name] = f"Error: {str(e)}"

        exploration_results["api_inspection"]["client_class"] = client_class_info
        print(f"✓ Found {len(client_class_info['methods'])} public methods")

    except Exception as e:
        print(f"✗ Failed to inspect Client: {e}")
        exploration_results["api_inspection"]["client_class_error"] = str(e)

    # ============================================================================
    # 2. INSPECT SEARCH FUNCTION
    # ============================================================================
    print("\n" + "=" * 80)
    print("2. INSPECTING arxiv.Search CLASS")
    print("=" * 80)

    try:
        # Get Search class signature
        search_sig = inspect.signature(arxiv.Search)
        print(f"✓ arxiv.Search signature: {search_sig}")

        search_info = {
            "class": "arxiv.Search",
            "signature": str(search_sig),
            "parameters": {},
            "docstring": inspect.getdoc(arxiv.Search),
        }

        # Extract parameter details
        for param_name, param in search_sig.parameters.items():
            search_info["parameters"][param_name] = {
                "annotation": str(param.annotation),
                "default": (
                    str(param.default)
                    if param.default != inspect.Parameter.empty
                    else None
                ),
                "kind": str(param.kind),
            }

        exploration_results["api_inspection"]["search_class"] = search_info
        print(f"✓ arxiv.Search has {len(search_info['parameters'])} parameters")

    except Exception as e:
        print(f"✗ Failed to inspect Search: {e}")
        exploration_results["api_inspection"]["search_class_error"] = str(e)

    # ============================================================================
    # 3. TEST PARAMETER COMBINATIONS
    # ============================================================================
    print("\n" + "=" * 80)
    print("3. TESTING PARAMETER COMBINATIONS")
    print("=" * 80)

    test_cases = [
        {
            "name": "search_by_title",
            "description": "Search by paper title",
            "query": 'title:"attention is all you need"',
            "max_results": 2,
        },
        {
            "name": "search_by_author",
            "description": "Search by author name",
            "query": 'author:"Vaswani"',
            "max_results": 2,
        },
        {
            "name": "search_by_title_and_author",
            "description": "Combined title and author search",
            "query": 'title:"attention" AND author:"Vaswani"',
            "max_results": 2,
        },
        {
            "name": "search_by_all_fields",
            "description": "Search in all fields",
            "query": "machine learning",
            "max_results": 2,
        },
        {
            "name": "search_with_sort_by",
            "description": "Search with different sort options",
            "query": "neural networks",
            "max_results": 2,
            "sort_by": arxiv.SortCriterion.SubmittedDate,
        },
    ]

    exploration_results["parameter_exploration"]["test_cases"] = {}

    for test_case in test_cases:
        test_name = test_case["name"]
        print(f"\n  Testing: {test_name}")
        print(f"  Description: {test_case['description']}")

        try:
            search = arxiv.Search(
                query=test_case["query"],
                max_results=test_case["max_results"],
                sort_by=test_case.get("sort_by", arxiv.SortCriterion.Relevance),
            )

            client = arxiv.Client()
            results = list(client.results(search))

            test_results = {
                "query": test_case["query"],
                "max_results": test_case["max_results"],
                "sort_by": test_case.get("sort_by", "relevance"),
                "total_returned": len(results),
                "first_result_available": len(results) > 0,
            }

            if results:
                test_results["first_result_preview"] = _serialize_paper(results[0])

            exploration_results["parameter_exploration"]["test_cases"][
                test_name
            ] = test_results
            print(f"  ✓ Returned {len(results)} result(s)")

        except Exception as e:
            print(f"  ✗ Error: {e}")
            exploration_results["parameter_exploration"]["test_cases"][test_name] = {
                "error": str(e)
            }

    # ============================================================================
    # 4. DOCUMENT ARXIV.RESULT SCHEMA
    # ============================================================================
    print("\n" + "=" * 80)
    print("4. DOCUMENTING arxiv.Result SCHEMA")
    print("=" * 80)

    try:
        # Search for one paper to inspect its fields
        search = arxiv.Search(query="attention is all you need", max_results=1)
        client = arxiv.Client()
        results = list(client.results(search))

        if results:
            paper = results[0]
            print(f"✓ Retrieved sample paper: {paper.title[:60]}...")

            # Inspect the Result object
            result_schema = {"class": "arxiv.Result", "fields": {}, "methods": {}}

            # Get all attributes
            for attr_name in dir(paper):
                if not attr_name.startswith("_"):
                    try:
                        attr_value = getattr(paper, attr_name)

                        # Skip methods for now, capture in separate section
                        if callable(attr_value):
                            result_schema["methods"][attr_name] = {
                                "signature": (
                                    str(inspect.signature(attr_value))
                                    if callable(attr_value)
                                    else None
                                )
                            }
                        else:
                            result_schema["fields"][attr_name] = {
                                "type": type(attr_value).__name__,
                                "sample_value": _serialize_value(attr_value),
                                "is_none": attr_value is None,
                            }
                    except Exception as e:
                        result_schema["fields"][attr_name] = f"Error: {str(e)}"

            exploration_results["api_inspection"]["result_schema"] = result_schema
            print(
                f"✓ Documented {len(result_schema['fields'])} fields and {len(result_schema['methods'])} methods"
            )

    except Exception as e:
        print(f"✗ Error documenting schema: {e}")
        exploration_results["api_inspection"]["result_schema_error"] = str(e)

    # ============================================================================
    # 5. CAPTURE DETAILED SAMPLES
    # ============================================================================
    print("\n" + "=" * 80)
    print("5. CAPTURING DETAILED SAMPLES")
    print("=" * 80)

    sample_queries = [
        ('title:"attention is all you need"', "Attention paper"),
        ('author:"Vaswani"', "Vaswani papers"),
        ("cat:cs.LG AND submittedDate:[202301010000 TO 202312312359]", "CS.LG 2023"),
    ]

    exploration_results["schema_samples"]["detailed_samples"] = {}

    for query, description in sample_queries:
        print(f"\n  Capturing: {description}")
        try:
            search = arxiv.Search(query=query, max_results=3)
            client = arxiv.Client()
            results = list(client.results(search))

            sample_data = {
                "description": description,
                "query": query,
                "count": len(results),
                "papers": [_serialize_paper(r) for r in results],
            }

            exploration_results["schema_samples"]["detailed_samples"][
                description
            ] = sample_data
            print(f"  ✓ Captured {len(results)} paper(s)")

        except Exception as e:
            print(f"  ✗ Error: {e}")
            exploration_results["schema_samples"]["detailed_samples"][description] = {
                "error": str(e)
            }

    # ============================================================================
    # 6. DOCUMENT ARXIV.CATEGORIES
    # ============================================================================
    print("\n" + "=" * 80)
    print("6. DOCUMENTING ARXIV CATEGORIES")
    print("=" * 80)

    try:
        if hasattr(arxiv, "CATEGORIES"):
            categories = arxiv.CATEGORIES
            print(f"✓ Found {len(categories)} arxiv categories")

            # Sample a few
            sample_categories = {k: v for k, v in list(categories.items())[:5]}
            exploration_results["api_inspection"][
                "sample_categories"
            ] = sample_categories
        else:
            print("⚠ arxiv.CATEGORIES not found")

    except Exception as e:
        print(f"✗ Error inspecting categories: {e}")

    print("\n" + "=" * 80)
    print("EXPLORATION COMPLETE")
    print("=" * 80)

    return exploration_results


def _serialize_value(value: Any) -> Any:
    """Convert a value to a JSON-serializable format."""
    if value is None:
        return None
    elif isinstance(value, (str, int, float, bool)):
        return value
    elif isinstance(value, list):
        return [_serialize_value(v) for v in value[:3]]  # Limit to 3 items
    elif isinstance(value, dict):
        return {k: _serialize_value(v) for k, v in list(value.items())[:3]}
    elif hasattr(value, "__dict__"):
        # For objects, show class name and key attributes
        return {
            "__type": type(value).__name__,
            "__module": type(value).__module__,
            "repr": str(value)[:100],
        }
    else:
        return str(value)[:100]


def _serialize_paper(paper: Any) -> Dict[str, Any]:
    """Serialize an arxiv.Result paper to a dictionary."""

    if not paper:
        return {}

    serialized = {}

    # Core fields we're interested in
    fields_to_capture = [
        "entry_id",
        "title",
        "authors",
        "summary",
        "updated",
        "published",
        "pdf_url",
        "categories",
        "primary_category",
        "doi",
        "journal_ref",
        "comment",
        "arxiv_id",
        "arxiv_url",
    ]

    for field in fields_to_capture:
        if hasattr(paper, field):
            value = getattr(paper, field)

            if field == "authors":
                # authors is a list of arxiv.Author objects
                if value:
                    serialized[field] = [
                        (
                            {
                                "name": getattr(a, "name", ""),
                                "full_name": str(a),  # fallback
                            }
                            if hasattr(a, "name")
                            else str(a)
                        )
                        for a in value
                    ]
                else:
                    serialized[field] = []
            elif field == "summary":
                # Truncate long summaries
                serialized[field] = (
                    value[:300] + "..." if value and len(value) > 300 else value
                )
            else:
                serialized[field] = _serialize_value(value)

    return serialized


def main():
    """Main entry point."""

    # Run exploration
    results = explore_arxiv_library()

    # Save to JSON files
    output_dir = Path(__file__).parent / "results"
    output_dir.mkdir(exist_ok=True)

    # Save full results
    full_results_path = output_dir / "arxiv_api_exploration_full.json"
    with open(full_results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n✓ Saved full exploration to: {full_results_path}")

    # Save schema summary
    schema_summary = {
        "timestamp": results["timestamp"],
        "api_inspection": results.get("api_inspection", {}),
        "parameter_exploration": {
            "test_cases": {
                k: {
                    "query": v.get("query"),
                    "max_results": v.get("max_results"),
                    "total_returned": v.get("total_returned"),
                    "first_result_available": v.get("first_result_available"),
                }
                for k, v in results.get("parameter_exploration", {})
                .get("test_cases", {})
                .items()
            }
        },
    }

    schema_summary_path = output_dir / "arxiv_api_schema.json"
    with open(schema_summary_path, "w") as f:
        json.dump(schema_summary, f, indent=2, default=str)
    print(f"✓ Saved schema summary to: {schema_summary_path}")

    # Save sample results
    sample_results = {
        "timestamp": results["timestamp"],
        "samples": results.get("schema_samples", {}),
    }

    sample_results_path = output_dir / "arxiv_sample_results.json"
    with open(sample_results_path, "w") as f:
        json.dump(sample_results, f, indent=2, default=str)
    print(f"✓ Saved sample results to: {sample_results_path}")

    # Print summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(
        f"Total test cases: {len(results.get('parameter_exploration', {}).get('test_cases', {}))}"
    )
    print(
        f"Detailed samples captured: {len(results.get('schema_samples', {}).get('detailed_samples', {}))}"
    )

    if "api_inspection" in results and "result_schema" in results["api_inspection"]:
        schema = results["api_inspection"]["result_schema"]
        print(f"arxiv.Result fields documented: {len(schema.get('fields', {}))}")

    print("\nOutput files:")
    print(f"  - {full_results_path.relative_to(Path.cwd())}")
    print(f"  - {schema_summary_path.relative_to(Path.cwd())}")
    print(f"  - {sample_results_path.relative_to(Path.cwd())}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
