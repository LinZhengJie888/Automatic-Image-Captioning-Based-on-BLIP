from transformers import BlipProcessor, BlipForConditionalGeneration, MarianMTModel, MarianTokenizer
from PIL import Image
import torch
import matplotlib
matplotlib.rcParams["font.sans-serif"] = ["SimHei"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt

# ── 1. 设备选择：优先使用GPU ──────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备：{device}")

# ── 2. 加载BLIP模型 ──────────────────────────────────────
print("正在加载BLIP模型，请稍候...")
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
model.to(device)
model.eval()
print("BLIP模型加载完成！")

# ── 3. 加载翻译模型 ──────────────────────────────────────
print("正在加载翻译模型...")
trans_model_name = "Helsinki-NLP/opus-mt-en-zh"
tokenizer = MarianTokenizer.from_pretrained(trans_model_name)
trans_model = MarianMTModel.from_pretrained(trans_model_name)
trans_model.to(device)
trans_model.eval()
print("翻译模型加载完成！")

# ── 4. 读取图片 ──────────────────────────────────────────
img_path = "images/cat.png"   # 替换为你的图片路径
image = Image.open(img_path).convert("RGB")

# ── 5. 无条件生成：让模型自由描述图片内容 ─────────────────
inputs = processor(image, return_tensors="pt").to(device)
with torch.no_grad():
    output = model.generate(**inputs, max_new_tokens=50)
caption_en = processor.decode(output[0], skip_special_tokens=True)
print(f"英文描述：{caption_en}")

# ── 6. 条件生成：给定提示词，让模型补全描述 ───────────────
prompt = "a photo of"
inputs_cond = processor(image, prompt, return_tensors="pt").to(device)
with torch.no_grad():
    output_cond = model.generate(**inputs_cond, max_new_tokens=50)
caption_cond = processor.decode(output_cond[0], skip_special_tokens=True)
print(f"条件描述：{caption_cond}")

# ── 7. 翻译为中文 ──────────────────────────────────────────
inputs_zh = tokenizer(caption_en, return_tensors="pt", padding=True).to(device)
with torch.no_grad():
    translated = trans_model.generate(**inputs_zh)
caption_zh = tokenizer.decode(translated[0], skip_special_tokens=True)
print(f"中文翻译：{caption_zh}")

# ── 8. 可视化并保存结果 ────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 5))
ax.imshow(image)
ax.axis("off")
ax.set_title(f"英文：{caption_en}\n中文：{caption_zh}", fontsize=11, pad=10)
plt.tight_layout()
plt.savefig("caption_result.jpg", dpi=150, bbox_inches="tight")
plt.show()
print("结果已保存至 caption_result.jpg")
