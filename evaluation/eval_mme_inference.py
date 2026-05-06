import torch
import os
from tqdm import tqdm
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from peft import PeftModel
from qwen_vl_utils import process_vision_info
import gc

# ================= Configuration =================
base_model_path = "YOUR_OWN_PATH"
# Fill in the path for the model to run; use None for Base model
adapter_path = None

mme_data_root = "YOUR_OWN_PATH"
output_dir = "mme_results_base"
os.makedirs(output_dir, exist_ok=True)

TARGET_CATEGORIES = ["existence", "count", "color", "ocr", "position"]

MAX_PIXELS = 602112
# ==========================================

print("Loading model...")
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    base_model_path, torch_dtype=torch.float16, device_map="auto"
)
processor = AutoProcessor.from_pretrained(base_model_path)
if adapter_path is not None:
    print(f"Loading LoRA weights: {adapter_path}")
    model = PeftModel.from_pretrained(model, adapter_path)
else:
    print("No LoRA path detected, running evaluation with original Base model")
model.eval()


def get_answer(image_path, question):
    try:
        image = Image.open(image_path).convert("RGB")
        messages = [
            {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": question}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if adapter_path: text += "<thinking>\n"

        image_inputs, _ = process_vision_info(messages)
        inputs = processor(text=[text], images=image_inputs, padding=True, return_tensors="pt",
                           max_pixels=MAX_PIXELS).to("cuda")
        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=256)
        output = processor.batch_decode(generated_ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
        res = output.split("</thinking>")[-1].strip().lower()
        return "Yes" if "yes" in res else "No"
    except:
        return "Unknown"


all_dirs = [d for d in os.listdir(mme_data_root) if os.path.isdir(os.path.join(mme_data_root, d))]

for folder in all_dirs:
    if folder.lower() not in TARGET_CATEGORIES:
        print(f"Skipping non-target category: {folder}")
        continue
    cat_dir = os.path.join(mme_data_root, folder)
    out_file = open(os.path.join(output_dir, f"{folder.lower()}.txt"), "w")

    # Get all small txt files in the directory
    all_files = [f for f in os.listdir(cat_dir) if f.endswith('.txt') and f.lower() != (folder.lower() + ".txt")]

    print(f"Processing category [{folder}] | Found {len(all_files)} images...")

    for txt_name in tqdm(all_files):
        img_name = txt_name.replace('.txt', '.jpg')
        img_path = os.path.join(cat_dir, img_name)
        if not os.path.exists(img_path):
            img_path = os.path.join(cat_dir, "images", img_name)
        if not os.path.exists(img_path): continue

        # Iterate through every question in the txt file
        with open(os.path.join(cat_dir, txt_name), 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line: continue
                # MME Format: Question \t Answer
                question = line.split('\t')[0]

                prediction = get_answer(img_path, question)
                # Write to the summary file
                out_file.write(f"{img_name}\t{question}\t{prediction}\n")
                out_file.flush()

    out_file.close()
    torch.cuda.empty_cache()
    gc.collect()

print(f"\nInference complete!")