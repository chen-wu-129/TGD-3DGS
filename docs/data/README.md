# Result tables

Every file here is a transcription of a table in the manuscript
`paper_draft_zh_v57_学术排版.docx` (Tables 2, 3, 5, 6, 8, 9). No number has been
re-computed, re-aggregated or added from any other source.

| File | Manuscript table | Content |
|---|---|---|
| `Table2_main_4scenes_3seeds.csv` | Table 2 | Main experiment, 4 scenes x 3 seeds, default config + view-filtering counts |
| `Table3_external_methods.csv` | Table 3 | Paired gains of representative open-source methods vs. their matched baselines |
| `Table5_hard_domain_vs_tgd.csv` | Table 5 | Smooth normalized guidance vs. hard-domain local guidance (stump, Seed 0) |
| `Table6_fixed_topology_recovery.csv` | Table 6 | Fixed-topology recovery after 60 / 90 / 100% ROI primitive removal (rubble, Seed 1/2 mean) |
| `Table8_compact_config.csv` | Table 8 | Compact-boosted config (`s_0 = 5.0`, `r_s = 4.0`), 4 scenes x 3 seeds |
| `Table9_extended_11_scenes.csv` | Table 9 | 11 public scenes: 4 main (3 seeds) + 7 exploratory (single seed) |

Notes
- Means and paired differences in Tables 2 and 8 were computed from unrounded raw floats, so a final
  digit may differ by 0.001 dB from a value recomputed from the rounded CSV.
- Table 2 `views_total -> views_inframe -> views_final` records the two-stage view filtering
  (geometric in-frame screening, then baseline-quality screening) described in Section 4.1.
- Table 6 is a fixed-topology ablation only; the recovery groups received 5,000 extra optimization
  steps on top of the 30,000-step baseline, so their absolute level is not directly comparable to a
  30,000-step model.

Provenance
- `RUNS.md` records, per table: scenes, seeds, held-out rule, hardware and the commands that
  produced the rows. Every run writes `split.json`; evaluation consumes it via `--split_json`, so a
  row can be re-checked against the exact view set it came from.
- The figure package (`TGD_paper_figs_EN_2026-12-07`) carries an older 8-scene ROI table
  (`Fig10_11_public_scenes_roi_gain.csv`, including `berlin`/`truck` and missing `treehill`) whose
  values disagree with manuscript Table 9. The CSVs here follow the manuscript; the figure package
  is not used as a source of numbers, only of the per-figure reference pixels recorded in
  `targets/*.json`.