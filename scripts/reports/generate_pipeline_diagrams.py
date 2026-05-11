#!/usr/bin/env python3
"""
Script to generate pipeline workflow and data schema flow diagrams for Chapter 4.
"""

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch, FancyBboxPatch

# Set up matplotlib for better text rendering
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["font.size"] = 10
plt.rcParams["figure.dpi"] = 300


def create_pipeline_workflow_diagram():
    """Create the main pipeline workflow diagram."""
    fig, ax = plt.subplots(1, 1, figsize=(16, 10))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis("off")

    # Define colors for different stages
    colors = {
        "collection": "#E8F4FD",
        "processing": "#FFF2CC",
        "enrichment": "#D5E8D4",
        "resolution": "#F8CECC",
        "conversion": "#E1D5E7",
        "storage": "#D5E8D4",
    }

    # Stage 1: Data Collection
    stage1_box = FancyBboxPatch(
        (0.5, 6),
        2,
        1.5,
        boxstyle="round,pad=0.1",
        facecolor=colors["collection"],
        edgecolor="black",
        linewidth=1.5,
    )
    ax.add_patch(stage1_box)
    ax.text(
        1.5,
        6.75,
        "Giai đoạn 1:\nThu thập & Chuẩn hóa",
        ha="center",
        va="center",
        fontweight="bold",
        fontsize=11,
    )

    # OpenReview collection
    or_box = FancyBboxPatch(
        (0.2, 5.2),
        1.6,
        0.6,
        boxstyle="round,pad=0.05",
        facecolor="white",
        edgecolor="blue",
        linewidth=1,
    )
    ax.add_patch(or_box)
    ax.text(1, 5.5, "OpenReview\nCollection", ha="center", va="center", fontsize=9)

    # Cleaning & Dedup
    clean_box = FancyBboxPatch(
        (0.2, 4.4),
        1.6,
        0.6,
        boxstyle="round,pad=0.05",
        facecolor="white",
        edgecolor="green",
        linewidth=1,
    )
    ax.add_patch(clean_box)
    ax.text(1, 4.7, "Cleaning &\nDeduplication", ha="center", va="center", fontsize=9)

    # Stage 2: Data Enrichment
    stage2_box = FancyBboxPatch(
        (3.5, 6),
        2,
        1.5,
        boxstyle="round,pad=0.1",
        facecolor=colors["enrichment"],
        edgecolor="black",
        linewidth=1.5,
    )
    ax.add_patch(stage2_box)
    ax.text(
        4.5,
        6.75,
        "Giai đoạn 2:\nLàm giàu Dữ liệu",
        ha="center",
        va="center",
        fontweight="bold",
        fontsize=11,
    )

    # ArXiv linking
    arxiv_box = FancyBboxPatch(
        (3.2, 5.2),
        1.6,
        0.6,
        boxstyle="round,pad=0.05",
        facecolor="white",
        edgecolor="orange",
        linewidth=1,
    )
    ax.add_patch(arxiv_box)
    ax.text(4, 5.5, "ArXiv\nLinking", ha="center", va="center", fontsize=9)

    # GROBID extraction
    grobid_box = FancyBboxPatch(
        (3.2, 4.4),
        1.6,
        0.6,
        boxstyle="round,pad=0.05",
        facecolor="white",
        edgecolor="purple",
        linewidth=1,
    )
    ax.add_patch(grobid_box)
    ax.text(4, 4.7, "GROBID\nExtraction", ha="center", va="center", fontsize=9)

    # Stage 3: Entity Resolution
    stage3_box = FancyBboxPatch(
        (6.5, 6),
        2,
        1.5,
        boxstyle="round,pad=0.1",
        facecolor=colors["resolution"],
        edgecolor="black",
        linewidth=1.5,
    )
    ax.add_patch(stage3_box)
    ax.text(
        7.5,
        6.75,
        "Giai đoạn 3:\nPhân giải Thực thể",
        ha="center",
        va="center",
        fontweight="bold",
        fontsize=11,
    )

    # Affiliation resolution
    aff_box = FancyBboxPatch(
        (6.2, 5.2),
        1.6,
        0.6,
        boxstyle="round,pad=0.05",
        facecolor="white",
        edgecolor="red",
        linewidth=1,
    )
    ax.add_patch(aff_box)
    ax.text(7, 5.5, "Affiliation\nResolution", ha="center", va="center", fontsize=9)

    # Citation matching
    cite_box = FancyBboxPatch(
        (6.2, 4.4),
        1.6,
        0.6,
        boxstyle="round,pad=0.05",
        facecolor="white",
        edgecolor="brown",
        linewidth=1,
    )
    ax.add_patch(cite_box)
    ax.text(7, 4.7, "Citation\nMatching", ha="center", va="center", fontsize=9)

    # Stage 4: RDF Conversion & Loading
    stage4_box = FancyBboxPatch(
        (0.5, 2),
        2,
        1.5,
        boxstyle="round,pad=0.1",
        facecolor=colors["conversion"],
        edgecolor="black",
        linewidth=1.5,
    )
    ax.add_patch(stage4_box)
    ax.text(
        1.5,
        2.75,
        "Giai đoạn 4:\nChuyển đổi & Nạp",
        ha="center",
        va="center",
        fontweight="bold",
        fontsize=11,
    )

    # RDF conversion
    rdf_box = FancyBboxPatch(
        (0.2, 1.2),
        1.6,
        0.6,
        boxstyle="round,pad=0.05",
        facecolor="white",
        edgecolor="darkblue",
        linewidth=1,
    )
    ax.add_patch(rdf_box)
    ax.text(1, 1.5, "RDF\nConversion", ha="center", va="center", fontsize=9)

    # GraphDB loading
    gdb_box = FancyBboxPatch(
        (0.2, 0.4),
        1.6,
        0.6,
        boxstyle="round,pad=0.05",
        facecolor="white",
        edgecolor="darkgreen",
        linewidth=1,
    )
    ax.add_patch(gdb_box)
    ax.text(1, 0.7, "GraphDB\nLoading", ha="center", va="center", fontsize=9)

    # Data sources
    sources_box = FancyBboxPatch(
        (3.5, 2),
        2,
        1.5,
        boxstyle="round,pad=0.1",
        facecolor=colors["collection"],
        edgecolor="black",
        linewidth=1.5,
    )
    ax.add_patch(sources_box)
    ax.text(
        4.5,
        2.75,
        "Nguồn Dữ liệu",
        ha="center",
        va="center",
        fontweight="bold",
        fontsize=11,
    )

    # OpenReview source
    or_src = FancyBboxPatch(
        (3.2, 1.2),
        1.6,
        0.6,
        boxstyle="round,pad=0.05",
        facecolor="lightblue",
        edgecolor="blue",
        linewidth=1,
    )
    ax.add_patch(or_src)
    ax.text(4, 1.5, "OpenReview\nAPI", ha="center", va="center", fontsize=9)

    # ArXiv source
    arxiv_src = FancyBboxPatch(
        (3.2, 0.4),
        1.6,
        0.6,
        boxstyle="round,pad=0.05",
        facecolor="lightyellow",
        edgecolor="orange",
        linewidth=1,
    )
    ax.add_patch(arxiv_src)
    ax.text(4, 0.7, "ArXiv\nAPI", ha="center", va="center", fontsize=9)

    # GROBID source
    grobid_src = FancyBboxPatch(
        (6.5, 2),
        2,
        1.5,
        boxstyle="round,pad=0.1",
        facecolor=colors["enrichment"],
        edgecolor="black",
        linewidth=1.5,
    )
    ax.add_patch(grobid_src)
    ax.text(
        7.5,
        2.75,
        "GROBID\nServer",
        ha="center",
        va="center",
        fontweight="bold",
        fontsize=11,
    )

    # ROR source
    ror_src = FancyBboxPatch(
        (6.2, 1.2),
        1.6,
        0.6,
        boxstyle="round,pad=0.05",
        facecolor="lightcoral",
        edgecolor="red",
        linewidth=1,
    )
    ax.add_patch(ror_src)
    ax.text(7, 1.5, "ROR\nDataset", ha="center", va="center", fontsize=9)

    # PDF source
    pdf_src = FancyBboxPatch(
        (6.2, 0.4),
        1.6,
        0.6,
        boxstyle="round,pad=0.05",
        facecolor="lightgreen",
        edgecolor="green",
        linewidth=1,
    )
    ax.add_patch(pdf_src)
    ax.text(7, 0.7, "PDF\nFiles", ha="center", va="center", fontsize=9)

    # Arrows showing data flow
    arrows = [
        # Stage 1 to Stage 2
        ((2.5, 6.75), (3.5, 6.75), "black"),
        # Stage 2 to Stage 3
        ((5.5, 6.75), (6.5, 6.75), "black"),
        # Stage 3 to Stage 4
        ((7.5, 6), (1.5, 3.5), "black"),
        # Sources to stages
        ((4, 2), (1, 6.5), "blue"),
        ((4, 1.5), (3.5, 6.5), "orange"),
        ((7, 2), (4, 6.5), "purple"),
        ((7, 1.5), (6.5, 6.5), "red"),
        ((7, 0.7), (4, 5.5), "green"),
    ]

    for start, end, color in arrows:
        arrow = ConnectionPatch(
            start,
            end,
            "data",
            "data",
            arrowstyle="->",
            shrinkA=5,
            shrinkB=5,
            mutation_scale=20,
            fc=color,
            ec=color,
            linewidth=2,
        )
        ax.add_patch(arrow)

    # Title
    ax.text(
        5,
        7.5,
        "Pipeline Xây dựng Đồ thị Tri thức NeurIPS",
        ha="center",
        va="center",
        fontsize=16,
        fontweight="bold",
    )

    # Legend
    legend_elements = [
        mpatches.Patch(color=colors["collection"], label="Thu thập"),
        mpatches.Patch(color=colors["enrichment"], label="Làm giàu"),
        mpatches.Patch(color=colors["resolution"], label="Phân giải"),
        mpatches.Patch(color=colors["conversion"], label="Chuyển đổi"),
    ]
    ax.legend(handles=legend_elements, loc="upper right", bbox_to_anchor=(0.98, 0.98))

    plt.tight_layout()
    return fig


def create_data_schema_flow_diagram():
    """Create the data schema flow diagram."""
    fig, ax = plt.subplots(1, 1, figsize=(14, 8))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")

    # Define schema boxes with different colors
    schema_colors = {
        "raw": "#FFE6E6",
        "cleaned": "#E6F3FF",
        "merged": "#E6FFE6",
        "grobid": "#FFF0E6",
        "resolved": "#F0E6FF",
        "final": "#E6FFFF",
        "rdf": "#FFE6F0",
    }

    # Raw data
    raw_box = FancyBboxPatch(
        (0.5, 4.5),
        1.5,
        1,
        boxstyle="round,pad=0.1",
        facecolor=schema_colors["raw"],
        edgecolor="red",
        linewidth=2,
    )
    ax.add_patch(raw_box)
    ax.text(
        1.25,
        5,
        "00_raw.jsonl\n(OpenReview)",
        ha="center",
        va="center",
        fontweight="bold",
        fontsize=10,
    )

    # Cleaned data
    clean_box = FancyBboxPatch(
        (3, 4.5),
        1.5,
        1,
        boxstyle="round,pad=0.1",
        facecolor=schema_colors["cleaned"],
        edgecolor="blue",
        linewidth=2,
    )
    ax.add_patch(clean_box)
    ax.text(
        3.75,
        5,
        "01_cleaned.jsonl\n(cleaned_original_paper_schema)",
        ha="center",
        va="center",
        fontweight="bold",
        fontsize=9,
    )

    # Merged NeurIPS-ArXiv
    merged_box = FancyBboxPatch(
        (5.5, 4.5),
        1.5,
        1,
        boxstyle="round,pad=0.1",
        facecolor=schema_colors["merged"],
        edgecolor="green",
        linewidth=2,
    )
    ax.add_patch(merged_box)
    ax.text(
        6.25,
        5,
        "08_merged_neurips_arxiv.jsonl\n(neurips_arxiv_schema)",
        ha="center",
        va="center",
        fontweight="bold",
        fontsize=9,
    )

    # GROBID data
    grobid_box = FancyBboxPatch(
        (8, 4.5),
        1.5,
        1,
        boxstyle="round,pad=0.1",
        facecolor=schema_colors["grobid"],
        edgecolor="orange",
        linewidth=2,
    )
    ax.add_patch(grobid_box)
    ax.text(
        8.75,
        5,
        "grobid_*.jsonl\n(grobid_schemas)",
        ha="center",
        va="center",
        fontweight="bold",
        fontsize=9,
    )

    # Resolved data
    resolved_box = FancyBboxPatch(
        (10.5, 4.5),
        1.5,
        1,
        boxstyle="round,pad=0.1",
        facecolor=schema_colors["resolved"],
        edgecolor="purple",
        linewidth=2,
    )
    ax.add_patch(resolved_box)
    ax.text(
        11.25,
        5,
        "affiliation_resolution.jsonl\n(affiliation_resolution_schema)",
        ha="center",
        va="center",
        fontweight="bold",
        fontsize=8,
    )

    # Final data
    final_box = FancyBboxPatch(
        (3, 2.5),
        1.5,
        1,
        boxstyle="round,pad=0.1",
        facecolor=schema_colors["final"],
        edgecolor="darkblue",
        linewidth=2,
    )
    ax.add_patch(final_box)
    ax.text(
        3.75,
        3,
        "05_final.jsonl\n(final_data_schema)",
        ha="center",
        va="center",
        fontweight="bold",
        fontsize=10,
    )

    # RDF output
    rdf_box = FancyBboxPatch(
        (5.5, 2.5),
        1.5,
        1,
        boxstyle="round,pad=0.1",
        facecolor=schema_colors["rdf"],
        edgecolor="darkred",
        linewidth=2,
    )
    ax.add_patch(rdf_box)
    ax.text(
        6.25,
        3,
        "neurips_kg.ttl\n(NKGO Ontology)",
        ha="center",
        va="center",
        fontweight="bold",
        fontsize=10,
    )

    # Processing steps
    steps = [
        (1.25, 3.5, "src/01_clean_and_deduplicate.py"),
        (3.75, 3.5, "src/05-08_*_arxiv_*.py"),
        (6.25, 3.5, "src/10_extract_grobid_*.py"),
        (8.75, 3.5, "src/11_resolve_affiliations.py"),
        (11.25, 3.5, "src/13_integrate_*.py"),
        (3.75, 1.5, "src/13_convert_to_rdf_star.py"),
    ]

    for x, y, text in steps:
        step_box = FancyBboxPatch(
            (x - 0.6, y - 0.3),
            1.2,
            0.6,
            boxstyle="round,pad=0.05",
            facecolor="lightgray",
            edgecolor="gray",
            linewidth=1,
        )
        ax.add_patch(step_box)
        ax.text(x, y, text, ha="center", va="center", fontsize=8)

    # Arrows showing data flow
    flow_arrows = [
        # Main flow
        ((2, 5), (3, 5), "black"),
        ((4.5, 5), (5.5, 5), "black"),
        ((7, 5), (8, 5), "black"),
        ((9.5, 5), (10.5, 5), "black"),
        # Integration flow
        ((11.25, 4.5), (3.75, 3.5), "purple"),
        ((8.75, 4.5), (3.75, 3.5), "orange"),
        ((6.25, 4.5), (3.75, 3.5), "green"),
        # Final conversion
        ((4.5, 3), (5.5, 3), "black"),
    ]

    for start, end, color in flow_arrows:
        arrow = ConnectionPatch(
            start,
            end,
            "data",
            "data",
            arrowstyle="->",
            shrinkA=5,
            shrinkB=5,
            mutation_scale=15,
            fc=color,
            ec=color,
            linewidth=1.5,
        )
        ax.add_patch(arrow)

    # Title
    ax.text(
        6,
        5.8,
        "Luồng Dữ liệu qua các Schema",
        ha="center",
        va="center",
        fontsize=16,
        fontweight="bold",
    )

    # Legend
    legend_elements = [
        mpatches.Patch(color=schema_colors["raw"], label="Dữ liệu thô"),
        mpatches.Patch(color=schema_colors["cleaned"], label="Đã làm sạch"),
        mpatches.Patch(color=schema_colors["merged"], label="Hợp nhất"),
        mpatches.Patch(color=schema_colors["grobid"], label="GROBID"),
        mpatches.Patch(color=schema_colors["resolved"], label="Đã phân giải"),
        mpatches.Patch(color=schema_colors["final"], label="Cuối cùng"),
        mpatches.Patch(color=schema_colors["rdf"], label="RDF"),
    ]
    ax.legend(handles=legend_elements, loc="lower left", bbox_to_anchor=(0.02, 0.02))

    plt.tight_layout()
    return fig


def create_entity_resolution_diagram():
    """Create a detailed entity resolution workflow diagram."""
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    # Input: GROBID affiliations
    input_box = FancyBboxPatch(
        (0.5, 4.5),
        1.5,
        1,
        boxstyle="round,pad=0.1",
        facecolor="#E6F3FF",
        edgecolor="blue",
        linewidth=2,
    )
    ax.add_patch(input_box)
    ax.text(
        1.25,
        5,
        "GROBID\nAffiliations\n(raw_string)",
        ha="center",
        va="center",
        fontweight="bold",
        fontsize=10,
    )

    # ROR Index
    ror_box = FancyBboxPatch(
        (3, 4.5),
        1.5,
        1,
        boxstyle="round,pad=0.1",
        facecolor="#FFF0E6",
        edgecolor="orange",
        linewidth=2,
    )
    ax.add_patch(ror_box)
    ax.text(
        3.75,
        5,
        "ROR Index\n(Whoosh)",
        ha="center",
        va="center",
        fontweight="bold",
        fontsize=10,
    )

    # Fuzzy Search
    search_box = FancyBboxPatch(
        (5.5, 4.5),
        1.5,
        1,
        boxstyle="round,pad=0.1",
        facecolor="#E6FFE6",
        edgecolor="green",
        linewidth=2,
    )
    ax.add_patch(search_box)
    ax.text(
        6.25,
        5,
        "Fuzzy Search\n(phrase + OR + fuzzy)",
        ha="center",
        va="center",
        fontweight="bold",
        fontsize=9,
    )

    # Scoring & Filtering
    score_box = FancyBboxPatch(
        (8, 4.5),
        1.5,
        1,
        boxstyle="round,pad=0.1",
        facecolor="#F0E6FF",
        edgecolor="purple",
        linewidth=2,
    )
    ax.add_patch(score_box)
    ax.text(
        8.75,
        5,
        "Scoring &\nFiltering\n(score + country)",
        ha="center",
        va="center",
        fontweight="bold",
        fontsize=9,
    )

    # Decision diamond
    decision_box = FancyBboxPatch(
        (4, 2.5),
        2,
        1.5,
        boxstyle="round,pad=0.1",
        facecolor="#FFE6E6",
        edgecolor="red",
        linewidth=2,
    )
    ax.add_patch(decision_box)
    ax.text(
        5,
        3.25,
        "Score >= Threshold\n& Country Match?",
        ha="center",
        va="center",
        fontweight="bold",
        fontsize=10,
    )

    # ROR Resolution
    ror_res_box = FancyBboxPatch(
        (1, 0.5),
        1.5,
        1,
        boxstyle="round,pad=0.1",
        facecolor="#E6FFFF",
        edgecolor="darkblue",
        linewidth=2,
    )
    ax.add_patch(ror_res_box)
    ax.text(
        1.75,
        1,
        "ROR Resolution\n(resolved_id, name,\ncountry, types)",
        ha="center",
        va="center",
        fontweight="bold",
        fontsize=9,
    )

    # Local Resolution
    local_res_box = FancyBboxPatch(
        (7, 0.5),
        1.5,
        1,
        boxstyle="round,pad=0.1",
        facecolor="#FFE6F0",
        edgecolor="darkred",
        linewidth=2,
    )
    ax.add_patch(local_res_box)
    ax.text(
        7.75,
        1,
        "Local Resolution\n(local_id, clean_name,\nverification: needs_review)",
        ha="center",
        va="center",
        fontweight="bold",
        fontsize=9,
    )

    # Arrows
    arrows = [
        # Main flow
        ((2, 5), (3, 5), "black"),
        ((4.5, 5), (5.5, 5), "black"),
        ((7, 5), (8, 5), "black"),
        ((8.75, 4.5), (5, 4), "black"),
        # Decision branches
        ((4, 3.25), (2.5, 1.5), "green"),
        ((6, 3.25), (7, 1.5), "red"),
    ]

    for start, end, color in arrows:
        arrow = ConnectionPatch(
            start,
            end,
            "data",
            "data",
            arrowstyle="->",
            shrinkA=5,
            shrinkB=5,
            mutation_scale=20,
            fc=color,
            ec=color,
            linewidth=2,
        )
        ax.add_patch(arrow)

    # Labels for decision branches
    ax.text(
        3,
        2.2,
        "Yes",
        ha="center",
        va="center",
        fontweight="bold",
        color="green",
        fontsize=12,
    )
    ax.text(
        7,
        2.2,
        "No",
        ha="center",
        va="center",
        fontweight="bold",
        color="red",
        fontsize=12,
    )

    # Title
    ax.text(
        5,
        5.8,
        "Quy trình Phân giải Affiliation",
        ha="center",
        va="center",
        fontsize=16,
        fontweight="bold",
    )

    plt.tight_layout()
    return fig


def main():
    """Generate all diagrams and save them."""
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)

    # Generate pipeline workflow diagram
    print("Generating pipeline workflow diagram...")
    fig1 = create_pipeline_workflow_diagram()
    fig1.savefig(output_dir / "pipeline_workflow.png", dpi=300, bbox_inches="tight")
    fig1.savefig(output_dir / "pipeline_workflow.pdf", bbox_inches="tight")

    # Generate data schema flow diagram
    print("Generating data schema flow diagram...")
    fig2 = create_data_schema_flow_diagram()
    fig2.savefig(output_dir / "data_schema_flow.png", dpi=300, bbox_inches="tight")
    fig2.savefig(output_dir / "data_schema_flow.pdf", bbox_inches="tight")

    # Generate entity resolution diagram
    print("Generating entity resolution diagram...")
    fig3 = create_entity_resolution_diagram()
    fig3.savefig(
        output_dir / "entity_resolution_flow.png", dpi=300, bbox_inches="tight"
    )
    fig3.savefig(output_dir / "entity_resolution_flow.pdf", bbox_inches="tight")

    print(f"All diagrams saved to {output_dir}/")
    print("- pipeline_workflow.png/pdf")
    print("- data_schema_flow.png/pdf")
    print("- entity_resolution_flow.png/pdf")


if __name__ == "__main__":
    main()
    main()
