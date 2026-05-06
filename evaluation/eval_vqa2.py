import torch
import pandas as pd
import os
import random
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from peft import PeftModel
from qwen_vl_utils import process_vision_info
from tqdm import tqdm

# ================= Configuration =================
base_model_path = "YOUR_OWN_PATH"

# Fill this path when testing LoRA, set to None when testing Base
LORA_PATH = None

# Path of the file just downloaded
data_file = "YOUR_OWN_PATH"
# Local COCO image path
image_root_dir = "YOUR_OWN_PATH"

# Number of test samples
TEST_NUM = 300
# ==========================================

print(f"Starting VQAv2 evaluation | Model: {'LoRA' if LORA_PATH else 'Base'}")

# 1. Load the model
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    base_model_path, torch_dtype=torch.float16, device_map="auto"
)
processor = AutoProcessor.from_pretrained(base_model_path)
if LORA_PATH:
    model = PeftModel.from_pretrained(model, LORA_PATH)
    print("LoRA adapter loaded successfully")

# 2. Read data
print("Reading data...")
df = pd.read_parquet(data_file)
# Random sampling
df_test = df.sample(TEST_NUM, random_state=42)


def run_inference(image, prompt):
    messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if LORA_PATH: text += "<thinking>\n"  # Trigger Chain-of-Thought logic

    image_inputs, _ = process_vision_info(messages)
    inputs = processor(text=[text], images=image_inputs, padding=True, return_tensors="pt").to("cuda")

    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=128)
    generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
    output = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True)[0]
    return output.split("</thinking>")[-1].strip() if "</thinking>" in output else output.strip()


# 3. Evaluation loop
correct = 0
results = []

for _, row in tqdm(df_test.iterrows(), total=TEST_NUM):
    question = row['question']
    gt_answer = str(row['multiple_choice_answer']).lower().strip()
    img_id = row['image_id']

    # Match images
    img_filename = f"COCO_val2014_{img_id:012d}.jpg"
    img_path = os.path.join(image_root_dir, img_filename)

    if not os.path.exists(img_path): continue

    try:
        image = Image.open(img_path).convert("RGB")
        # Force a short answer, more consistent with VQA standards
        pred = run_inference(image,
                             f"{question}\nAnswer the question using a single word or short phrase.").lower().strip()

        # Simple matching logic (substring matching)
        if gt_answer in pred or pred in gt_answer:
            correct += 1
    except:
        continue

print("\n" + "=" * 40)
print(f"VQAv2 Accuracy: {correct / TEST_NUM:.2%} ({correct}/{TEST_NUM})")
print("=" * 40)