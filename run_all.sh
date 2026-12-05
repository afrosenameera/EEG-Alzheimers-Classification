#!/bin/bash
# Runs the whole project in order. Run from the folder that holds these scripts,
# with ds004504/ (OpenNeuro) and dataset/ (Cejnek et al., figshare 5450293) next to them.
set -e
python3 run_final.py        --root ds004504 --out final_results
python3 compare_models.py   --features final_results/features.csv --out comparison_results
python3 model_visuals.py    --features final_results/features.csv --out model_visuals
python3 check_features.py   --features final_results/features.csv --out feature_checks
python3 external_test.py    --features final_results/features.csv --ext dataset --out external_results --loose-fs 128
python3 external_compare.py --out external_compare_results
python3 report_figures.py   --features final_results/features.csv --out report_figures
echo "All done."
