import json
from cso_classifier import CSOClassifier

classifier = CSOClassifier(get_weights=True)
paper = {"title": "Attention Is All You Need", "abstract": "We propose the Transformer, based on attention mechanisms for sequence transduction"}
result = classifier.run(paper)
print(json.dumps(result, indent=2))
