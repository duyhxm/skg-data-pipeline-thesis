from skg_pipeline.modules.stage2_secondary.cso_enrichment.mapper import map_cso_output


def test_map_cso_output_deduplicates_with_priority():
    topics = map_cso_output(
        {
            "enhanced": ["Deep Learning"],
            "semantic": ["deep learning", "Natural Language Processing"],
            "syntactic": ["natural language processing", "Computer Vision"],
            "semantic_weights": {
                "Natural Language Processing": 0.82,
            },
            "syntactic_weights": {
                "Computer Vision": 0.64,
            },
        }
    )

    by_topic = {topic.topic.lower(): topic for topic in topics}
    assert set(by_topic.keys()) == {
        "deep learning",
        "natural language processing",
        "computer vision",
    }
    assert by_topic["deep learning"].topic_category == "enhanced"
    assert by_topic["deep learning"].confidence == 1.0
    assert by_topic["natural language processing"].topic_category == "semantic"
    assert by_topic["natural language processing"].confidence == 0.82
    assert by_topic["computer vision"].topic_category == "syntactic"
    assert by_topic["computer vision"].confidence == 0.64


def test_map_cso_output_confidence_and_source_mapping():
    topics = map_cso_output(
        {
            "enhanced": ["Ontology"],
            "semantic": ["Knowledge Graph"],
            "syntactic": ["Entity Linking"],
            "semantic_weights": {"Knowledge Graph": "not-a-number"},
            "syntactic_weights": {"Entity Linking": 1.6},
        }
    )

    by_topic = {topic.topic: topic for topic in topics}
    assert by_topic["Ontology"].source == "cso_classifier"
    assert by_topic["Ontology"].confidence == 1.0
    assert by_topic["Knowledge Graph"].confidence == 0.0
    assert by_topic["Entity Linking"].confidence == 1.0
