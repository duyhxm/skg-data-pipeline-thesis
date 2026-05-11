#!/usr/bin/env python3
"""
Simple CSO-Classifier test: run with 2 papers, save results to JSON.
Usage: uv run --with cso-classifier python test.py
"""

import json

from cso_classifier import CSOClassifier

classifier = CSOClassifier()

# Test paper 1
paper1 = "Machine learning and deep neural networks for natural language processing"

# Test paper 2
paper2 = {
    "title": "Attention Is All You Need",
    "abstract": "We propose the Transformer, based on attention mechanisms for sequence transduction",
}

print("Testing CSO-Classifier...")
result1 = classifier.run(paper1)
result2 = classifier.run(paper2)

output = {
    "test_1": {"input": paper1, "output": result1},
    "test_2": {"input": paper2, "output": result2},
}

with open("results/cso_test_output.json", "w") as f:
    json.dump(output, f, indent=2, default=str)

print("✓ Saved to results/cso_test_output.json")
print("✓ Saved to results/cso_test_output.json")
print("✓ Saved to results/cso_test_output.json")
