#!/usr/bin/env python3
"""
Gradio-прототип классификатора мусора.
"""

import gradio as gr
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import os

from config import *
from utils import create_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = None
class_names = CLASSES

def find_best_model():
    """Найти лучшую сохранённую модель."""
    for arch in ARCHITECTURES:
        p = os.path.join(MODELS_DIR, f"{arch}_best.pth")
        if os.path.exists(p):
            return p, arch
    raise FileNotFoundError("Нет обученных моделей. Запустите train.py")

def load_model():
    global model, class_names
    path, arch = find_best_model()
    print(f"Загружаю модель: {path}")
    model = create_model(arch, len(class_names)).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()

eval_tf = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def classify(img):
    if model is None:
        return "Модель не загружена.", None
    if img is None:
        return "Загрузите изображение.", None

    pil_img = Image.fromarray(img).convert("RGB")
    tensor = eval_tf(pil_img).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = F.softmax(model(tensor), dim=1)[0]
        conf, idx = probs.max(0)

    pred_class = class_names[idx.item()]
    result = (
        f"**Класс:** {pred_class.capitalize()}\n"
        f"**Уверенность:** {conf.item():.1%}\n\n"
        f"**Топ-3:**\n"
    )
    top_p, top_i = probs.topk(min(3, len(class_names)))
    for p, i in zip(top_p, top_i):
        result += f"- {class_names[i.item()]}: {p.item():.1%}\n"

    rec = BIN_RECOMMENDATIONS.get(pred_class, "Серый контейнер")
    result += f"\n**Рекомендация:** {rec}"

    tips = {
        "cardboard": "Сложите картон компактно.",
        "paper": "Бумага должна быть чистой и сухой.",
        "glass": "Ополосните, снимите крышки.",
        "metal": "Сожмите банки.",
        "plastic": "Сомните, удалите этикетки.",
    }
    result += f"\n\n**Совет:** {tips.get(pred_class, '')}"
    return result

# --- Интерфейс ---
with gr.Blocks(title="Сортировка мусора") as demo:
    gr.Markdown("# ♻️ Классификация мусора")
    gr.Markdown("Загрузите фото отхода — модель определит тип и подскажет, в какой контейнер выбросить.")

    with gr.Row():
        inp = gr.Image(label="Фото", type="numpy")
        out = gr.Textbox(label="Результат", lines=14)

    btn = gr.Button("Определить")
    btn.click(fn=classify, inputs=inp, outputs=out)

if __name__ == "__main__":
    try:
        load_model()
    except FileNotFoundError as e:
        print(e)
    demo.launch()