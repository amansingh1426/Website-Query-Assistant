import json
import sys
from statistics import mean


def score(rows):
    recall, reciprocal = [], []
    for row in rows:
        gold = set(row["relevant"])
        if not gold:
            raise ValueError("Missing relevant chunks")
        ranked = row["retrieved"][:4]
        recall.append(len(gold.intersection(ranked)) / len(gold))
        reciprocal.append(next((1 / i for i, key in enumerate(ranked, 1) if key in gold), 0))
    return {"recall@4": mean(recall), "mrr@4": mean(reciprocal)}


if __name__ == "__main__":
    with open(sys.argv[1]) as data:
        print(json.dumps(score(map(json.loads, data))))
