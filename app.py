import json
import torch
from flask import Flask, render_template, request
from ml.model import RealEstateGNN

app = Flask(__name__)

with open('data/mock_db.json', 'r', encoding='utf-8') as f:
    db = json.load(f)

graph_data = torch.load('data/dataset.pt', weights_only=False)
scaler = torch.load('ml/scaler.pt', weights_only=False)

model = RealEstateGNN(in_channels=graph_data.x.shape[1], hidden_channels=32, out_channels=1)
model.load_state_dict(torch.load('ml/gnn_model.pth', weights_only=False))
model.eval()

# ВАЖНО: подаем нормализованные признаки, как в обучении
x_norm = (graph_data.x - scaler['x_mean']) / scaler['x_std']

with torch.no_grad():
    all_preds = (model(x_norm, graph_data.edge_index) * scaler['y_std'] + scaler['y_mean']).squeeze().tolist()
    all_actuals = graph_data.y.squeeze().tolist()

@app.route('/', methods=['GET'])
def index():
    selected_id = int(request.args.get('complex_id', 0))
    selected_complex = db['complexes'][selected_id]

    relevant_news = [
        n for n in db['news']
        if n['target_district'] in (selected_complex['district'], 'Все')
    ]

    actual_sales = all_actuals[selected_id]
    predicted_sales = round(all_preds[selected_id], 1)

    history_months = ["Ноя", "Дек", "Янв", "Фев", "Март (Факт)", "Апр (Прогноз GNN)"]
    history_values = [
        round(actual_sales * 0.85, 1),
        round(actual_sales * 1.10, 1),
        round(actual_sales * 0.75, 1),
        round(actual_sales * 0.90, 1),
        actual_sales,
        predicted_sales
    ]

    return render_template(
        'index.html',
        complexes=db['complexes'],
        selected=selected_complex,
        news=relevant_news,
        mortgage_rate=db['mortgage_rate'],
        actual_sales=actual_sales,
        predicted_sales=predicted_sales,
        chart_labels=history_months,
        chart_data=history_values
    )

if __name__ == '__main__':
    app.run(debug=True, port=5000)