import csv
import math
import random
import sys
import urllib.request
from io import StringIO
from typing import List, Tuple

# Labels
LABELS = ["setosa", "versicolor", "virginica"]
LABEL_TO_ID = {name: idx for idx, name in enumerate(LABELS)}


def try_fetch_iris_csv() -> List[Tuple[float, float, float, float, int]]:
    """Attempt to fetch iris.csv from a reliable public source.
    Returns parsed rows as (sepal_length, sepal_width, petal_length, petal_width, label_id).
    Raises on failure so caller can fallback.
    """
    url = (
        "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv"
    )
    with urllib.request.urlopen(url, timeout=8) as resp:
        data = resp.read().decode("utf-8")
    reader = csv.DictReader(StringIO(data))
    rows: List[Tuple[float, float, float, float, int]] = []
    for r in reader:
        sl = float(r["sepal_length"])  # type: ignore[index]
        sw = float(r["sepal_width"])   # type: ignore[index]
        pl = float(r["petal_length"])  # type: ignore[index]
        pw = float(r["petal_width"])   # type: ignore[index]
        y = LABEL_TO_ID[str(r["species"])]  # type: ignore[index]
        rows.append((sl, sw, pl, pw, y))
    return rows


def generate_synthetic_iris(n_per_class: int = 50, seed: int = 42) -> List[Tuple[float, float, float, float, int]]:
    """Generate a synthetic Iris-like dataset using Gaussian blobs.
    Returns list of (sepal_length, sepal_width, petal_length, petal_width, label_id).
    """
    random.seed(seed)
    specs = [
        # (label_id, (sl_mu, sl_sd), (sw_mu, sw_sd), (pl_mu, pl_sd), (pw_mu, pw_sd))
        (0, (5.0, 0.35), (3.4, 0.35), (1.5, 0.20), (0.20, 0.08)),  # setosa
        (1, (5.9, 0.45), (2.8, 0.30), (4.3, 0.40), (1.30, 0.20)),  # versicolor
        (2, (6.5, 0.45), (3.0, 0.30), (5.5, 0.50), (2.00, 0.30)),  # virginica
    ]
    rows: List[Tuple[float, float, float, float, int]] = []
    for label_id, (slm, lsd), (swm, swsd), (plm, plsd), (pwm, pwsd) in specs:
        for _ in range(n_per_class):
            sl = random.gauss(slm, lsd)
            sw = random.gauss(swm, swsd)
            pl = random.gauss(plm, plsd)
            pw = random.gauss(pwm, pwsd)
            rows.append((sl, sw, pl, pw, label_id))
    return rows


def train_test_split(
    rows: List[Tuple[float, float, float, float, int]], test_size: float = 0.2, seed: int = 42
) -> Tuple[List, List]:
    random.seed(seed)
    shuffled = rows[:]
    random.shuffle(shuffled)
    n_test = max(1, int(len(shuffled) * test_size))
    return shuffled[n_test:], shuffled[:n_test]


def knn_predict(
    train_rows: List[Tuple[float, float, float, float, int]],
    x: Tuple[float, float, float, float],
    k: int = 3,
) -> int:
    distances: List[Tuple[float, int]] = []
    for sl, sw, pl, pw, y in train_rows:
        d = math.dist(x, (sl, sw, pl, pw))
        distances.append((d, y))
    distances.sort(key=lambda t: t[0])
    topk = distances[:k]
    counts = {0: 0, 1: 0, 2: 0}
    for _, y in topk:
        counts[y] += 1
    # break ties deterministically by smallest label id
    return max(counts.items(), key=lambda kv: (kv[1], -kv[0]))[0]


def accuracy_and_confusion(
    train_rows: List[Tuple[float, float, float, float, int]],
    test_rows: List[Tuple[float, float, float, float, int]],
    k: int = 3,
) -> Tuple[float, List[List[int]]]:
    correct = 0
    cm = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    for sl, sw, pl, pw, y_true in test_rows:
        y_pred = knn_predict(train_rows, (sl, sw, pl, pw), k=k)
        if y_pred == y_true:
            correct += 1
        cm[y_true][y_pred] += 1
    acc = correct / max(1, len(test_rows))
    return acc, cm


def main() -> None:
    # Try fetch real iris.csv; on failure, fall back to synthetic generated data
    try:
        rows = try_fetch_iris_csv()
        source = "seaborn-data iris.csv"
    except Exception:
        rows = generate_synthetic_iris(n_per_class=50, seed=42)
        source = "synthetic iris-like data"

    train_rows, test_rows = train_test_split(rows, test_size=0.2, seed=42)
    acc, cm = accuracy_and_confusion(train_rows, test_rows, k=3)

    print(f"Data source: {source}")
    print(f"Samples: train={len(train_rows)}, test={len(test_rows)}")
    print(f"k-NN (k=3) accuracy: {acc:.4f}")
    print("Confusion matrix (rows=true, cols=pred):")
    for r in cm:
        print(r)

    # Optional: single-sample prediction via CLI args
    if len(sys.argv) == 5:
        try:
            sl, sw, pl, pw = map(float, sys.argv[1:5])
            pred = knn_predict(train_rows, (sl, sw, pl, pw), k=3)
            print(f"Prediction for [{sl}, {sw}, {pl}, {pw}] -> {LABELS[pred]} ({pred})")
        except Exception:
            pass


if __name__ == "__main__":
    main() 