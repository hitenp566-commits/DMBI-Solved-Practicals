# DMBI Winter 2024 — Solved Practicals

This package follows the 10 practicals in the uploaded Winter-2024 list.

## Important dataset note
The practical sheet provides exact numeric datasets only for Practical 3 and Practical 4. It says “given dataset” for Practical 5–9 but does not attach those datasets. For reproducibility, this solution labels the assumed demonstration datasets explicitly: a small x-y dataset for regression, an example retail transaction dataset for Apriori/FP-Growth, and `{2,3,6,8,9,15,18,22}` for K-means/PAM. Practical 10 uses the standard Iris dataset as suggested by the sheet. Replace assumed data if your instructor supplied a separate file.

## Practical index
1. Data mining applications: time-series mining, social network mining, retail recommendation systems, web mining, text mining — theory in `index.html`.
2. Big University snowflake schema, OLAP steps and cuboid count — theory/diagram in `index.html`. Cuboids = 5^4 = 625.
3. Min-max [0,1], min-max [-1,1], z-score and decimal scaling using the exact supplied 20 values.
4. Three equi-depth bins and smoothing by means, medians and boundaries using the exact supplied 27 values.
5. Simple linear regression demonstration and plot.
6. Apriori implementation and WEKA Explorer instructions.
7. FP-Growth implementation using `mlxtend` and WEKA Explorer instructions.
8. K-means clustering.
9. PAM-style k-medoids clustering.
10. Hierarchical clustering on Iris with dendrogram.

## Run
```bash
pip install numpy pandas matplotlib scikit-learn scipy mlxtend
python code/dmbi_practicals.py --all
```
Outputs include CSV and PNG files in the current working directory.

## WEKA steps (P6/P7)
1. Open WEKA → Explorer → Preprocess → Open file → `data/retail_transactions.arff`.
2. For Apriori: Associate → Choose `weka.associations.Apriori` → set `lowerBoundMinSupport` and `minMetric` as required → Start.
3. For FP-Growth: Choose `weka.associations.FPGrowth` (available in compatible WEKA versions) → set minimum support/confidence → Start. If FP-Growth is not listed, use the WEKA package manager to install the relevant association-rule package or use the provided Python `mlxtend` implementation.
4. Save screenshots of the actual WEKA output from your installed version; output formatting can vary by version.
