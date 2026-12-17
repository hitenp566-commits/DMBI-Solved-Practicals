# DMBI Winter 2024 - Solved Practicals

This package contains a browsable website (`index.html`), Python implementations, and a WEKA transaction dataset.

## Open the website
Open `index.html` in a browser. It works offline; no server is required.

## Python setup
Python 3.9+ recommended.
```bash
pip install numpy pandas matplotlib scikit-learn
# Optional, only for Practical 9 (K-medoids/PAM):
pip install scikit-learn-extra
python code/dmbi_practicals.py
```
The script writes plots into the current working directory.

## WEKA (Practicals 6 and 7)
1. Open WEKA Explorer.
2. Select **Preprocess > Open file** and load `data/retail_transactions.arff`.
3. For Apriori: **Associate > Choose > weka.associations.Apriori**. Set support/confidence as required and click Start.
4. For FP-Growth: **Associate > Choose > weka.associations.FPGrowth** (if present in your WEKA version). Configure lower/upper support and click Start.
5. Save screenshots of the selected algorithm, settings, and generated rules for your record.

## Dataset caveat
The supplied practical sheet provides exact datasets only for Practical 3 and Practical 4. It does not include a regression dataset for Practical 5 or transaction dataset for Practicals 6-7, and says “given dataset” without attaching one for Practicals 8-9. For demonstrations, this package uses the Iris dataset for regression and clustering, and a clearly-labelled sample retail transaction dataset for WEKA. Replace these with faculty-provided datasets if you receive them.

## Practical 2 cuboid count
Each of the four dimensions has five levels, so the full cube has `5^4 = 625` cuboids.
