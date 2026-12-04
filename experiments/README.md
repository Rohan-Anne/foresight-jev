# Experiment cards

One card per technique: `./jb new <name> --group A|B|planner|loop` creates the technique stub and its card. How to build and measure a technique: [docs/TECHNIQUES.md](../docs/TECHNIQUES.md).

A card is written in this order. The order matters: it is how we avoid tuning on test results.

1. **Before any test run:** owner, idea, hypothesis with numbers (cost reduction target, accuracy margin, agreement target), and the exact final command.
2. **While developing:** one line per version in the development log, all on `--split train`.
3. **After the final run:** paste `report.md`, link the run folder, and record the verdict exactly as the report states it.
4. **Interpretation:** where it lost accuracy (steps where baseline was right and the technique was wrong), cost breakdown including helper-model tokens, and what you'd change.

If you change the technique after seeing test results, that's a new version and a new card section. Both results are reported.
