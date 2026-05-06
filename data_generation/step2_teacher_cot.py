import json
import base64
import os
import time
from openai import AzureOpenAI

# ================= Configuration =================
endpoint = "YOUR_OWN_PLACE"
deployment = "gpt-4o"
api_version = "..."
api_key = "YOUR_OWN_KEY"

# Input: The 3:1 balanced file generated in Step 1
input_file_path = "YOUR_OWN_PATH"

# Output: Training dataset generated in Step 2
output_file_path = "YOUR_OWN_PATH"
# ==========================================

client = AzureOpenAI(
    api_key=api_key,
    api_version=api_version,
    azure_endpoint=endpoint
)


def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')


# --- Mode A: Negative Sample Processing (Judge Mode - Error Correction) ---
def handle_negative_sample(obj_name, img_path, logic_evidence):
    evidence_text = "\n".join(logic_evidence)

    system_prompt = "You are a visual reasoning expert and a supreme judge."
    user_prompt = f"""
Input: An image and a claim that a specific object ('{obj_name}') exists.
Context: A VLM claimed this object exists, but LogicCheckGPT detected inconsistencies.

Task: Please carefully verify if the object '{obj_name}' ACTUALLY exists in the image. LogicCheckGPT might be wrong (False Positive).

Scenarios:
1. If the object ACTUALLY EXISTS (LogicCheck was wrong):
   - Output Final Answer: Yes. (We will discard this data as it's a false negative).

2. If the object DOES NOT EXIST (It is indeed a hallucination):
   - Write a Chain-of-Thought analyzing the visual confusion.
   - Use the provided logic evidence to refute the claim.
   - Output Final Answer: No.

Output Format:
<thinking>
[Your step-by-step analysis here]
</thinking>
Final Answer: [Yes/No]
"""
    return call_gpt4o(system_prompt, user_prompt, img_path)


# --- Mode B: Positive Sample Processing (Observer Mode - Description) ---
def handle_positive_sample(obj_name, img_path):
    system_prompt = "You are a visual reasoning expert."
    user_prompt = f"""
Input: An image and a question: "Is there a {obj_name} in this image?"
Fact: The object '{obj_name}' DOES EXIST in this image (Verified High Confidence).

Task: Write a short "Chain-of-Thought" analysis to confirm the object's presence.
Requirements:
1. Scan the image and locate the {obj_name}.
2. Describe its visual features (color, position, size, interaction with other objects).
3. Conclude with "Yes".

Output Format:
<thinking>
[Your analysis: I can see the {obj_name} located at... It is...]
</thinking>
Final Answer: Yes
"""
    return call_gpt4o(system_prompt, user_prompt, img_path)


# --- Generic API Call ---
def call_gpt4o(sys_prompt, user_prompt, img_path):
    if not os.path.exists(img_path):
        return None
    base64_image = encode_image(img_path)
    try:
        response = client.chat.completions.create(
            model=deployment,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": [
                    {"type": "text", "text": user_prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
                ]}
            ],
            temperature=0.7,
            max_tokens=500
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"API Error: {e}")
        time.sleep(2)
        return None


def process_unified_dataset():
    if not os.path.exists(input_file_path):
        print(f"Cannot find input file: {input_file_path}")
        return

    print(f"Starting unified processing: {input_file_path}")
    with open(input_file_path, 'r') as f:
        data = json.load(f)

    # Breakpoint resume logic
    results = []
    processed_cache = set()
    if os.path.exists(output_file_path):
        try:
            with open(output_file_path, 'r') as f:
                results = json.load(f)
            for item in results:
                # Use img_path + question as a unique identifier
                key = (item['image'], item['conversations'][0]['value'])
                processed_cache.add(key)
            print(f"Loaded {len(results)} existing records, skipping duplicates...")
        except:
            results = []

    print(f"Total task count: {len(data)}")

    count_pos = 0
    count_neg = 0
    count_discard = 0

    for idx, item in enumerate(data):
        # 1. Parse data structure (Compatible with old and new formats)
        if "full_sample" in item:
            sample = item["full_sample"]
            label = item.get("label")  # Yes or No
            obj_name = item.get("entity")
            img_path = item.get("image")
        else:
            # Compatible with old format
            sample = item
            img_path = sample.get('img_path')
            label = "No"  # Assume negative sample if not labeled
            # Attempt to extract obj_name...
            continue

        if not obj_name or not img_path: continue

        # 2. Construct cache Key for deduplication
        expected_question = f"Is there a {obj_name} in this image? Please think step-by-step."
        if (img_path, expected_question) in processed_cache:
            continue

        print(
            f"Processing {idx + 1}/{len(data)} | (+)Yes: {count_pos} | (-)No: {count_neg} | Discarded: {count_discard}",
            end="\r")

        # 3. Branching processing
        final_answer_text = ""
        gpt_response = ""

        if label == "No":
            # === Processing negative samples (Hallucination) ===
            # Extract evidence from Step 1
            logic_evidence = []
            if "dialogues" in sample:
                for d in sample["dialogues"]:
                    if d.get("entity") == obj_name:
                        for q, a, nli in zip(d.get("generated_torture_questions", []), d.get("answers_torture", []),
                                             d.get("NLI", [])):
                            logic_evidence.append(f"Q: {q[0]} A: {a} Logic: {nli}")

            gpt_response = handle_negative_sample(obj_name, img_path, logic_evidence)

            # Cleaning logic: Only keep if the teacher model also confirms "No"
            if gpt_response and "Final Answer: No" in gpt_response:
                final_answer_text = f"No, there is no {obj_name} in the image."
                count_neg += 1
            else:
                count_discard += 1  # Discard if teacher model thinks it exists, or output format is incorrect
                continue

        elif label == "Yes":
            # === Processing positive samples (Ground Truth) ===
            gpt_response = handle_positive_sample(obj_name, img_path)

            # Simple validation: Teacher model should also say "Yes"
            if gpt_response and "Final Answer: Yes" in gpt_response:
                final_answer_text = f"Yes, there is a {obj_name} in the image."
                count_pos += 1
            else:
                count_discard += 1  # Discard if teacher model fails to see it (rare case)
                continue

        # 4. Formatting and saving
        if gpt_response and final_answer_text:
            try:
                thinking_part = gpt_response.split("<thinking>")[1].split("</thinking>")[0].strip()
            except:
                thinking_part = gpt_response

            new_entry = {
                "image": img_path,
                "conversations": [
                    {
                        "from": "user",
                        "value": f"<image>\n{expected_question}"
                    },
                    {
                        "from": "assistant",
                        "value": f"<thinking>\n{thinking_part}\n</thinking>\n\n{final_answer_text}"
                    }
                ]
            }
            results.append(new_entry)

            # Real-time saving
            if len(results) % 5 == 0:
                with open(output_file_path, 'w') as f:
                    json.dump(results, f, indent=4)

    # Final saving
    with open(output_file_path, 'w') as f:
        json.dump(results, f, indent=4)

    print(f"\n\nProcessing complete!")
    print(f"Final dataset: {output_file_path}")
    print(f"   - Total records: {len(results)}")
    print(f"   - Positive samples (Yes): {count_pos}")
    print(f"   - Negative samples (No): {count_neg}")
    print(f"   - Discarded (Misjudgment/API failure): {count_discard}")


if __name__ == "__main__":
    process_unified_dataset()