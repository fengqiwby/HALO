import torch
import json
import os
import re
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from peft import PeftModel
from qwen_vl_utils import process_vision_info
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# ================= Core Configuration =================
# 1. Base model path
base_model_path = "YOUR_OWN_PATH"

# 2. Ablation model path (pointing to the previously trained sft_ablation)
LORA_PATH = "YOUR_OWN_PATH"

# 3. Evaluation datasets (Adversarial is usually tested first as it's the core one)
# You can add "random" or "popular" directly to the list if needed
datasets_to_run = ["random", "popular"]

# 4. Base paths
image_root = "YOUR_OWN_PATH"
pope_root = "YOUR_OWN_PATH"

# 5. Output file suffix (to prevent overwriting V5 results)
output_suffix = "ablation"


# ============================================

def parse_pred(text):
    """Extract Yes/No, compatible with Thinking format"""
    text = text.lower()
    # If Chain-of-Thought (CoT) is included, take the content after the thinking tag
    if "</thinking>" in text:
        text = text.split("</thinking>")[-1]

    # Clean punctuation
    text = re.sub(r'[^\w\s]', '', text).strip()
    words = text.split()

    if not words: return 0
    # Match common affirmative/negative words
    if words[0] in ['yes', 'correct', 'yeah', 'sure']: return 1
    if words[0] in ['no', 'incorrect', 'not', 'none']: return 0

    # Fallback: if 'yes' is in the text but 'no' is not
    if 'yes' in text and 'no' not in text: return 1
    return 0


def parse_label(label_str):
    return 1 if label_str.lower() == 'yes' else 0


# 1. Load Model
print(f"Loading Base model...")
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    base_model_path,
    torch_dtype=torch.float16,
    device_map="auto"
)
processor = AutoProcessor.from_pretrained(base_model_path)

print(f"Loading Ablation LoRA: {LORA_PATH}")
model = PeftModel.from_pretrained(model, LORA_PATH)
model.eval()

# 2. Evaluation Loop
for ds_type in datasets_to_run:
    pope_file = os.path.join(pope_root, f"coco_pope_{ds_type}.json")

    # Dynamically generate filename: e.g., result_pope_full_adversarial_ablation.json
    output_file = f"result_pope_full_{ds_type}_{output_suffix}.json"

    print(f"\n" + "=" * 50)
    print(f"Evaluating: {ds_type.upper()} (Ablation Study)")
    print(f"Results will be saved to: {output_file}")
    print("=" * 50)

    # Read data
    if not os.path.exists(pope_file):
        print(f"File not found: {pope_file}")
        continue

    with open(pope_file, 'r') as f:
        try:
            questions = json.load(f)
        except:
            f.seek(0)
            questions = [json.loads(line) for line in f]

    y_true, y_pred, results = [], [], []

    for item in tqdm(questions, desc=f"Eval {ds_type}"):
        img_path = os.path.join(image_root, item['image'])

        # Construct Prompt (must include CoT guidance as the ablation model was fine-tuned with CoT)
        prompt = f"<image>\n{item['text']} Please think step-by-step."

        messages = [
            {"role": "user", "content": [{"type": "image", "image": img_path}, {"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        # Force guidance
        text += "<thinking>\n"

        try:
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt"
            ).to("cuda")

            with torch.no_grad():
                generated_ids = model.generate(**inputs, max_new_tokens=512)

            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]

            pred_val = parse_pred(output_text)
            true_val = parse_label(item['label'])

            y_pred.append(pred_val)
            y_true.append(true_val)

            results.append({
                "q": item['text'],
                "gt": item['label'],
                "pred": "yes" if pred_val == 1 else "no",
                "output": output_text
            })
        except Exception as e:
            print(f"Error: {e}")
            continue

    # Calculate metrics
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary')

    print(f"\n{ds_type.upper()} Ablation Scorecard:")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {p:.4f}")
    print(f"Recall   : {r:.4f}")
    print(f"F1 Score : {f1:.4f}")

    with open(output_file, 'w') as f:
        json.dump({"metrics": {"acc": acc, "f1": f1, "p": p, "r": r}, "details": results}, f, indent=4)

print("\nAblation study evaluation complete!")