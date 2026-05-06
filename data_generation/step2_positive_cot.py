import json
import base64
import os
import time
import random
from openai import AzureOpenAI

# ================= Configuration =================
endpoint = "YOUR_OWN_PLACE"
deployment = "gpt-4o-mini"
api_version = "..."
api_key = "YOUR_OWN_KEY"

# Base paths
image_root = "YOUR_OWN_PATH"
pope_root = "YOUR_OWN_PATH"
output_file = "YOUR_OWN_PATH"

# Target total quantity
TARGET_COUNT = 500
# ==========================================

client = AzureOpenAI(
    api_key=api_key,
    api_version=api_version,
    azure_endpoint=endpoint
)


def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')


def generate_positive_cot(image_path, object_name):
    system_prompt = "You are a visual reasoning expert."
    user_prompt = f"""
Input: An image and a question: "Is there a {object_name} in this image?"
Fact: The object '{object_name}' DOES EXIST in this image (Ground Truth).

Task: Write a short "Chain-of-Thought" analysis to confirm the object's presence.
Requirements:
1. Scan the image and locate the {object_name}.
2. Describe its visual features (color, position, size, interaction with other objects).
3. Conclude with "Yes".

Output Format (Strictly follow this):
<thinking>
[Your analysis: I can see the {object_name} located at... It is...]
</thinking>
Final Answer: Yes
"""

    if not os.path.exists(image_path):
        return None

    base64_image = encode_image(image_path)

    try:
        response = client.chat.completions.create(
            model=deployment,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": [
                    {"type": "text", "text": user_prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
                ]}
            ],
            temperature=0.7,
            max_tokens=300
        )
        content = response.choices[0].message.content
        return content
    except Exception as e:
        print(f"API Error: {e}")
        return None


def main():
    # 1. Read existing data (Breakpoint Resume Logic)
    results = []
    processed_cache = set()  # Used to store (image, object) to avoid duplicate generation

    if os.path.exists(output_file):
        try:
            with open(output_file, 'r') as f:
                results = json.load(f)

            print(f"Old file detected, loaded {len(results)} records.")

            # Build cache
            for item in results:
                img_path = item['image']
                question = item['conversations'][0]['value']
                # Extract object name from question as key
                # Question format: Is there a {obj} in this image?
                if "Is there a " in question:
                    obj_in_q = question.split("Is there a ")[1].split(" in this image")[0]
                    processed_cache.add((img_path, obj_in_q))

        except json.JSONDecodeError:
            print("Old file corrupted, starting over.")
            results = []

    current_count = len(results)
    if current_count >= TARGET_COUNT:
        print(f"Target count reached ({current_count} >= {TARGET_COUNT}), no further generation needed.")
        return

    needed_count = TARGET_COUNT - current_count
    print(f"Generating {needed_count} more records...")

    # 2. Collect candidate sample pool
    all_positive_candidates = []
    datasets = ["random", "popular", "adversarial"]

    print("Loading raw POPE data...")
    for ds in datasets:
        file_path = os.path.join(pope_root, f"coco_50_pope_{ds}.json")
        if not os.path.exists(file_path): continue

        data = [json.loads(line) for line in open(file_path, 'r')]

        for item in data:
            if item['label'] == 'yes':
                img_path = os.path.join(image_root, item['image'])
                obj_name = item['text'].replace("Is there a ", "").replace(" in the image?", "").strip()

                # Filter out combinations that have already been processed
                if (img_path, obj_name) not in processed_cache:
                    all_positive_candidates.append(item)

    print(f"{len(all_positive_candidates)} unprocessed candidate samples remaining.")

    if len(all_positive_candidates) < needed_count:
        print(f"Warning: Candidate pool insufficient, can only process {len(all_positive_candidates)} records.")
        selected_samples = all_positive_candidates
    else:
        # Randomly select the required number of samples
        selected_samples = random.sample(all_positive_candidates, needed_count)

    print(f"Starting generation for {len(selected_samples)} new records...")

    # 3. Loop for generation
    for idx, sample in enumerate(selected_samples):
        print(f"Processing {idx + 1}/{len(selected_samples)} (Total: {len(results) + 1})...", end="\r")

        img_filename = sample['image']
        obj_name = sample['text'].replace("Is there a ", "").replace(" in the image?", "").strip()
        img_path = os.path.join(image_root, img_filename)

        cot_response = generate_positive_cot(img_path, obj_name)

        if cot_response:
            try:
                if "<thinking>" in cot_response:
                    thinking_part = cot_response.split("<thinking>")[1].split("</thinking>")[0].strip()
                else:
                    thinking_part = cot_response
            except:
                thinking_part = cot_response

            new_entry = {
                "image": img_path,
                "conversations": [
                    {
                        "from": "user",
                        "value": f"Is there a {obj_name} in this image? Please think step-by-step."
                    },
                    {
                        "from": "assistant",
                        "value": f"<thinking>\n{thinking_part}\n</thinking>\n\nYes, there is a {obj_name} in the image."
                    }
                ]
            }
            results.append(new_entry)

            # Save in real-time
            if len(results) % 10 == 0:
                with open(output_file, 'w') as f:
                    json.dump(results, f, indent=4)

    # Final save
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"\nPositive sample generation complete! Current total: {len(results)}")


if __name__ == "__main__":
    main()