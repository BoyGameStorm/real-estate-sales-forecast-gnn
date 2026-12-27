import json
import os
import numpy as np
import torch
from torch_geometric.data import Data

os.makedirs('data', exist_ok=True)
np.random.seed(42)
torch.manual_seed(42)

districts = ["Северный", "Южный", "Центральный", "Восточный"]
complexes = []
features = []
targets = []

node_id = 0
for district in districts:
    for i in range(15):  # 4 * 15 = 60 ЖК
        price_sqm = np.random.uniform(150000, 250000)
        inventory = np.random.uniform(50, 350)
        mortgage_rate = np.random.uniform(13, 20)
        news_sentiment = np.random.uniform(-1, 1)
        seasonality = np.random.uniform(0.8, 1.3)
        distance = np.random.uniform(1, 20)  # км до центра

        # Формула продаж: цена (-), остатки (+), новости (+), ипотека (-), сезон (+), расстояние (-)
        base = 60.0
        y = (base
             - (price_sqm - 150000) / 100000 * 15
             + inventory / 350 * 10
             + news_sentiment * 8
             - (mortgage_rate - 15) * 2
             + seasonality * 5
             - distance * 0.5
             + np.random.normal(0, 2.0))
        y = float(np.clip(y, 5, 80))

        complexes.append({
            "id": node_id,
            "name": f"ЖК '{district[:4]}-{i+1}'",
            "district": district,
            "price_sqm": int(price_sqm),
            "inventory": int(inventory)
        })
        # Признаки в сыром виде, как было: цена ~200000 и т.д.
        features.append([price_sqm, inventory, mortgage_rate, news_sentiment, seasonality, distance])
        targets.append([y])
        node_id += 1

x = torch.tensor(features, dtype=torch.float)
y = torch.tensor(targets, dtype=torch.float)

# Ребра: внутри района соединяем по близости к центру (сортировка по distance = features[:,5])
edge_list = []
for d in districts:
    idx = [c["id"] for c in complexes if c["district"] == d]
    idx_sorted = sorted(idx, key=lambda i: features[i][5])
    n = len(idx_sorted)
    for pos, node in enumerate(idx_sorted):
        for shift in [1, 2]:  # 2 соседа вперед
            neighbor = idx_sorted[(pos + shift) % n]
            edge_list.append([node, neighbor])
            edge_list.append([neighbor, node])

edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()

data = Data(x=x, edge_index=edge_index, y=y)
torch.save(data, 'data/dataset.pt')

news_events = [
    {"id": 1, "title": "Утверждён план строительства новой станции метро в Северном районе", "category": "Инфраструктура", "target_district": "Северный", "sentiment": 0.85, "importance": 0.9, "date": "2024-03-15"},
    {"id": 2, "title": "Ужесточение требований к первому взносу по льготной ипотеке", "category": "Регуляторика", "target_district": "Все", "sentiment": -0.60, "importance": 0.8, "date": "2024-03-18"},
    {"id": 3, "title": "Застройщики объявили о скидках на двухкомнатные квартиры", "category": "Действия конкурентов", "target_district": "Южный", "sentiment": 0.50, "importance": 0.6, "date": "2024-03-20"}
]

with open('data/mock_db.json', 'w', encoding='utf-8') as f:
    json.dump({"complexes": complexes, "news": news_events, "mortgage_rate": 16.5}, f, ensure_ascii=False, indent=2)

print(f"Сгенерировано узлов: {x.shape[0]}, признаков: {x.shape[1]}, ребер: {edge_index.shape[1]}")
print(f"y mean={y.mean():.1f} std={y.std():.1f} min={y.min():.1f} max={y.max():.1f}")