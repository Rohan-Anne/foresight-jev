# Experiment cards

One card per technique version: `./jb new <name> --group A|B|planner` creates the technique stub and its card.

A card is written in this order. The order matters: it is how we avoid tuning on test results.

1. **Before any test run:** owner, group, hypothesis with numbers (cost reduction target, non-inferiority margin, replay agreement target), and the exact test command.
2. **After the test campaign:** paste `report.md`, link the campaign folder, and record the verdict exactly as the report states it.
3. **Interpretation:** failure modes (stop reasons, false DONE, unseen vs seen workflows, per-app breakdown), replay agreement, and what you'd change.

If you change the technique after seeing test results, that's a new version and a new card section. Both results are reported.
