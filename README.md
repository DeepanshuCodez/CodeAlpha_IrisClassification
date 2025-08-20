# CodeAlpha Task 1 — Iris Flower Classification

## No-install approach (fastest)
Run the pure-Python solution (no external packages). It will try to use the public Iris CSV; if not available, it auto-generates a small synthetic Iris-like dataset.
```bash
python task1_iris_no_install.py
```
- Public CSV used when available: `https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv`
- Output: accuracy and confusion matrix; optionally pass 4 numbers to predict a single sample:
```bash
python task1_iris_no_install.py 5.1 3.5 1.4 0.2
```

## Optional: scikit-learn single-file version
If you already have scikit-learn installed, you can also run:
```bash
python task1_iris.py
```
This trains Logistic Regression using the built-in Iris dataset and prints accuracy, classification report, and confusion matrix.

## Files
- `task1_iris_no_install.py`: No-install k-NN solution using standard library only
- `task1_iris.py`: Optional scikit-learn version (if packages are available)

If your official Task 1 spec differs, share it and I’ll adapt quickly. 