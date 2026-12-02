"""Gradio app. Run from repo root: python src/app.py"""
import gradio as gr
from predict import predict

def run(img):
    return predict(img)

gr.Interface(run, gr.Image(type="pil", label="Ảnh một lá đậu"), [gr.Label(label="Xác suất"), gr.Textbox(label="Kết luận")],
             title="Chẩn đoán bệnh lá đậu",
             flagging_mode="never").launch()
