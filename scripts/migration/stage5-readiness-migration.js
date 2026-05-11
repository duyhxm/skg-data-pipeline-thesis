// Migration script: Production Data → Stage 5 Readiness
// Target DB: skg_pipeline_production
// Collection: papers
//
// Strategy:
//   Phase 1: Migrate governance.state (QUARANTINED→QUALITY_CHECKED, QC_PASSED→QUALITY_CHECKED)
//   Phase 2: Backfill module_completion based on evidence (PDF, markdown, dedup_key, etc.)
//            Papers MISSING evidence → key absent → run/continue retries them (TRANSIENT by default)
//   Phase 3: Backfill module_failures.quality_gate=TERMINAL for papers that FAILED QC
//            Only papers with is_valid=false + qc_issues (not papers with WARNING issues that passed)
//
//   After migration:
//   - Stage 4 (pdf_download, pdf_parsing) query filters already block papers with
//     TERMINAL quality_gate failures (cross-module check exists in code)
//   - Stage 5 needs code update to add same check (see plan §8)
//
// Pre-requisite: Backup database before running!
//
// Usage:
//   mongosh skg_pipeline_production --file scripts/migration/stage5-readiness-migration.js

const dbName = "skg_pipeline_production";
print("========================================");
print("  Production Data Migration — Stage 5");
print("  Target: " + dbName);
print("  " + new Date().toISOString());
print("========================================");
print("");

// -----------------------------------------------------------------------
// Phase 0: Pre-flight check
// -----------------------------------------------------------------------
const totalPapers = db.papers.countDocuments({});
const stateDist = db.papers.aggregate([
    { $group: { _id: "$governance.state", count: { $sum: 1 } } },
    { $sort: { count: -1 } }
]).toArray();

print("=== PRE-FLIGHT ===");
print("Total papers: " + totalPapers);
print("State distribution:");
stateDist.forEach(s => print("  " + (s._id || "null") + ": " + s.count));
print("");

// -----------------------------------------------------------------------
// Phase 1: Migrate governance.state
// -----------------------------------------------------------------------
print("=== PHASE 1: Migrate governance.state ===");

// Step 1.1: QUARANTINED → QUALITY_CHECKED
// Rationale: quality gate đã chạy và hoàn thành đánh giá (có dedup_key + qc_issues).
// Stage 3 completed về mặt progression. Fail được track qua module_failures.quality_gate.
let r1 = db.papers.updateMany(
    { "governance.state": "QUARANTINED" },
    { $set: { "governance.state": "QUALITY_CHECKED" } }
);
print("1.1 QUARANTINED → QUALITY_CHECKED: matched=" + r1.matchedCount + " modified=" + r1.modifiedCount);

// Step 1.2: QC_PASSED → QUALITY_CHECKED (same string value, no-op)
let r2 = db.papers.updateMany(
    { "governance.state": "QC_PASSED" },
    { $set: { "governance.state": "QUALITY_CHECKED" } }
);
print("1.2 QC_PASSED → QUALITY_CHECKED: matched=" + r2.matchedCount + " modified=" + r2.modifiedCount);
print("");

// -----------------------------------------------------------------------
// Phase 2: Backfill module_completion
// -----------------------------------------------------------------------
print("=== PHASE 2: Backfill module_completion ===");

// 2.1 openreview_collection — all papers (created by Stage 1)
let r3 = db.papers.updateMany(
    {},
    { $set: { "governance.module_completion.openreview_collection": true } }
);
print("2.1 openreview_collection: matched=" + r3.matchedCount + " modified=" + r3.modifiedCount);

// 2.2 arxiv_enrichment — papers with source.arxiv
let r4 = db.papers.updateMany(
    { "source.arxiv": { $exists: true } },
    { $set: { "governance.module_completion.arxiv_enrichment": true } }
);
print("2.2 arxiv_enrichment: matched=" + r4.matchedCount + " modified=" + r4.modifiedCount);

// 2.3 cso_enrichment — papers with semantics.cso_topics
let r5 = db.papers.updateMany(
    { "semantics.cso_topics": { $exists: true } },
    { $set: { "governance.module_completion.cso_enrichment": true } }
);
print("2.3 cso_enrichment: matched=" + r5.matchedCount + " modified=" + r5.modifiedCount);

// 2.4 quality_gate — all papers with dedup_key (QC did run on all)
let r6 = db.papers.updateMany(
    { "dedup_key": { $exists: true } },
    { $set: { "governance.module_completion.quality_gate": true } }
);
print("2.4 quality_gate: matched=" + r6.matchedCount + " modified=" + r6.modifiedCount);

// 2.5 pdf_download — papers with artifacts.pdf
let r7 = db.papers.updateMany(
    { "artifacts.pdf": { $exists: true } },
    { $set: { "governance.module_completion.pdf_download": true } }
);
print("2.5 pdf_download: matched=" + r7.matchedCount + " modified=" + r7.modifiedCount);

// 2.6 pdf_parsing — papers with artifacts.markdown
let r8 = db.papers.updateMany(
    { "artifacts.markdown": { $exists: true } },
    { $set: { "governance.module_completion.pdf_parsing": true } }
);
print("2.6 pdf_parsing: matched=" + r8.matchedCount + " modified=" + r8.modifiedCount);
print("");

// -----------------------------------------------------------------------
// Phase 3: Backfill module_failures for QUARANTINED papers
// -----------------------------------------------------------------------
print("=== PHASE 3: Backfill module_failures ===");

// Papers that FAILED QC (QUARANTINED → now QUALITY_CHECKED, is_valid=false, has qc_issues)
let r9 = db.papers.updateMany(
    {
        "governance.state": "QUALITY_CHECKED",
        "governance.is_valid": false,
        "governance.qc_issues": { $exists: true, $ne: [] }
    },
    {
        $set: {
            "governance.module_failures.quality_gate": {
                error_type: "TERMINAL",
                error_code: "QC_FAILED",
                message: "Paper failed quality gate — awaiting HITL review (migrated from legacy QUARANTINED state)",
                failed_at: new Date(),
                attempt_count: 1
            }
        }
    }
);
print("3.1 TERMINAL failure backfill: matched=" + r9.matchedCount + " modified=" + r9.modifiedCount);
print("");

// -----------------------------------------------------------------------
// Phase 4: Verification
// -----------------------------------------------------------------------
print("=== VERIFICATION ===");

// 4.1 No legacy states
let quarLeft = db.papers.countDocuments({ "governance.state": "QUARANTINED" });
let qcLeft = db.papers.countDocuments({ "governance.state": "QC_PASSED" });
print("4.1 Legacy states remaining: QUARANTINED=" + quarLeft + " QC_PASSED=" + qcLeft);
if (quarLeft > 0 || qcLeft > 0) {
    print("  ⚠️ WARNING: Legacy states still exist!");
}

// 4.2 New state distribution
const newStateDist = db.papers.aggregate([
    { $group: { _id: "$governance.state", count: { $sum: 1 } } },
    { $sort: { count: -1 } }
]).toArray();
print("4.2 New state distribution:");
newStateDist.forEach(s => print("  " + s._id + ": " + s.count));

// 4.3 module_completion coverage
const modules = [
    "openreview_collection", "arxiv_enrichment", "cso_enrichment",
    "quality_gate", "pdf_download", "pdf_parsing"
];
print("4.3 module_completion coverage:");
modules.forEach(m => {
    let cnt = db.papers.countDocuments({ ["governance.module_completion." + m]: true });
    print("  " + m + ": " + cnt + " / " + totalPapers + " (" + (cnt/totalPapers*100).toFixed(1) + "%)");
});

// 4.4 module_failures
let mfCount = db.papers.countDocuments({ "governance.module_failures.quality_gate": { $exists: true } });
print("4.4 module_failures.quality_gate: " + mfCount + " papers");

// 4.5 Stage 5 readiness
let stage5Ready = db.papers.countDocuments({
    "governance.state": "ARTIFACTS_READY",
    "artifacts.markdown": { $exists: true },
    "governance.module_completion.affiliation_extraction": { $ne: true }
});
print("4.5 Stage 5 ready (ARTIFACTS_READY + markdown, no stage5 yet): " + stage5Ready);

print("");
print("========================================");
print("  Migration complete: " + new Date().toISOString());
print("========================================");
