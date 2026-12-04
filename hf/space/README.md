---
title: Tabular Leakage Check
emoji: 🔍
colorFrom: blue
colorTo: yellow
sdk: static
pinned: false
license: mit
short_description: Find duplicate rows that leak across train/test splits
---

# Tabular leakage check

Upload a CSV and see, before you train anything, how many rows are exact duplicates and how often a random train/test split would put a copy of a test row in the training set.

This is the first finding of *Duplicates, Hospital Shift and Missingness Shortcuts* (Hussain, 2026, [doi:10.5281/zenodo.23841456](https://doi.org/10.5281/zenodo.23841456)): in the widely shared 1,025-row heart disease file, 97.1% of test rows already appear in training, so accuracy near 99% measures memorisation, not prediction.

Everything runs in your browser; the file is never uploaded.

Code: [github.com/MHKhan50/Heart-Disease](https://github.com/MHKhan50/Heart-Disease) (`hf/space/`).
