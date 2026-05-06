import torch
import json
import os
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from peft import PeftModel
from qwen_vl_utils import process_vision_info
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# ================= Configuration =================
# 1. LoRA Path
LORA_PATH = None

# 2. Base Model Path
base_model_path = "YOUR_OWN_PATH"

# 3. List of datasets to test
datasets_to_test = ["random", "popular"]

image_root = "YOUR_OWN_PATH"


# ==========================================

def parse_pred(text):
    text = text.lower()
    # Handle thinking tags if present
    if "</thinking>" in text:
        text = text.split("</thinking>")[-1]
    if "yes" in text: return 1
    if "no" in text: return 0
    return 0


def parse_label(label_str):
    return 1 if label_str.lower() == 'yes' else 0


# 1. Load Model
print("Loading model...")
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    base_model_path, torch_dtype=torch.float16, device_map="auto"
)
processor = AutoProcessor.from_pretrained(base_model_path)

if LORA_PATH:
    print(f"Loading LoRA: {LORA_PATH}")
    model = PeftModel.from_pretrained(model, LORA_PATH)
    print("LoRA loaded successfully!")

# 2. Evaluation Loop
for pope_type in datasets_to_test:
    pope_file = f"YOUR_OWN_PATH"
    output_file = f"result_pope_full_{pope_type}_lora.json"

    print(f"\n" + "=" * 40)
    print(f"Starting evaluation for dataset: {pope_type.upper()}")
    print(f"Reading file: {pope_file}")

    try:
        with open(pope_file, 'r') as f:
            try:
                questions = json.load(f)
            except:
                f.seek(0)
                lines = f.readlines()
                questions = [json.loads(line) for line in lines]
    except FileNotFoundError:
        print(f"File {pope_file} not found, skipping...")
        continue

    print(f"Dataset size: {len(questions)}")

    y_true = []
    y_pred = []
    results = []

    # Inference Loop
    for item in tqdm(questions, desc=f"Testing {pope_type}"):
        image_file = item['image']
        text_prompt = item['text']
        label = item['label']
        image_path = os.path.join(image_root, image_file)

        prompt = f"<image>\n{text_prompt} Please think step-by-step."

        messages = [
            {"role": "user", "content": [{"type": "image", "image": image_path}, {"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        text += "<thinking>\n"  # Force guidance

        try:
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True,
                               return_tensors="pt").to("cuda")

            with torch.no_grad():
                generated_ids = model.generate(**inputs, max_new_tokens=512)

            generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
            output_text = \
            processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[
                0]

            pred_val = parse_pred(output_text)
            true_val = parse_label(label)

            y_pred.append(pred_val)
            y_true.append(true_val)

            results.append({"question": text_prompt, "label": label, "output": output_text,
                            "pred": "yes" if pred_val == 1 else "no"})
        except Exception as e:
            print(f"Error: {e}")

    # Calculate Metrics
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary')

    print(f"\nScorecard ({pope_type})")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")

    with open(output_file, 'w') as f:
        json.dump({"metrics": {"acc": acc, "f1": f1, "p": precision, "r": recall}, "details": results}, f, indent=4)

print("\nAll tasks completed!")