import os
import json
import numpy as np
import torch
from torch_geometric.data import Data

np.random.seed(42)

def generate():
    os.makedirs("data", exist_ok=True)

    n_complexes = 12
    districts = ["Центральный", "Северный", "Южный", "Западный"]
    complexes = []
    for i in range(n_complexes):
        complexes.append({
            "id": i,
            "name": f"ЖК-{i+1}",
            "district": districts[i % 4],
            "price_per_m2": float(np.random.normal(180000, 30000)),
        })

    sales_history = []
    for c in complexes:
        base = np.random.randint(20, 60)
        for m in range(12):
            units = max(1, int(base + np.random.normal(0, 8) - m * 0.5))
            sales_history.append({
                "complex_id": c["id"],
                "month": m + 1,
                "units_sold": units,
                "avg_price": c["price_per_m2"] * np.random.uniform(1.0, 1.15),
                "mortgage_rate": float(np.random.normal(8.0, 1.0)),
            })

    news = []
    event_types = ["ипотека", "инфраструктура", "скандал", "закон"]
    for i in range(40):
        c = complexes[np.random.randint(0, n_complexes)]
        news.append({
            "id": i,
            "title": f"Событие {i}: {np.random.choice(event_types)}",
            "event_type": np.random.choice(event_types),
            "sentiment": float(np.random.uniform(-1, 1)),
            "complex_id": c["id"],
            "month": int(np.random.randint(1, 13)),
        })

    edges = []
    for a in complexes:
        for b in complexes:
            if a["id"] != b["id"] and a["district"] == b["district"]:
                edges.append([a["id"], b["id"]])

    feats = []
    for c in complexes:
        hist = [s for s in sales_history if s["complex_id"] == c["id"]]
        units = np.array([s["units_sold"] for s in hist], dtype=np.float32)
        prices = np.array([s["avg_price"] for s in hist], dtype=np.float32)
        cnews = [n for n in news if n["complex_id"] == c["id"]]
        sent = np.array([n["sentiment"] for n in cnews], dtype=np.float32).mean() if cnews else 0.0
        feats.append([
            units.mean(), units.std(),
            prices.mean(),
            c["price_per_m2"],
            float(sent),
            float(len(cnews)),
        ])

    x = torch.tensor(feats, dtype=torch.float)
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous() if edges else torch.empty((2, 0), dtype=torch.long)

    y = []
    for c in complexes:
        hist = [s for s in sales_history if s["complex_id"] == c["id"]]
        y.append(float(hist[-1]["units_sold"]))
    y = torch.tensor(y, dtype=torch.float).unsqueeze(1)

    data = Data(x=x, edge_index=edge_index, y=y)
    torch.save(data, "data/dataset.pt")

    with open("data/mock_db.json", "w", encoding="utf-8") as f:
        json.dump({"complexes": complexes, "sales": sales_history, "news": news}, f, ensure_ascii=False, indent=2)

    print(f"[+] dataset.pt: {data.num_nodes} узлов, {data.num_edges} рёбер")
    print("[+] mock_db.json сохранён")

if __name__ == "__main__":
    generate()