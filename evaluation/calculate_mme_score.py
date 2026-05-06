import os
import re


def normalize(text):
    if not text: return ""
    # Keep only letters and numbers, and unify to lowercase to solve "Answer with Yes or No" suffix mismatch issues
    return "".join(filter(str.isalnum, text.lower()))


def calculate_score(results_dir, gt_root):
    # MME standard task categories
    perception_cats = ["existence", "count", "color", "posters", "celebrity", "scene", "landmark", "artwork",
                       "position"]
    cognition_cats = ["numerical_calculation", "text_translation", "code_reasoning", "commonsense_reasoning", "ocr"]

    print(f"{'Category':<22} | {'Acc':<10} | {'Acc+':<10} | {'Score':<10}")
    print("-" * 65)

    if not os.path.exists(results_dir):
        print(f"Error: Results directory not found {results_dir}")
        return

    total_perception_score = 0
    total_cognition_score = 0

    # Iterate through the txt files generated in the results directory
    for res_file in sorted(os.listdir(results_dir)):
        if not res_file.endswith('.txt'): continue
        cat_name_low = res_file.replace('.txt', '')

        # 1. Load prediction results
        # key: ImageID_NormalizedQuestionText -> PredictionValue
        predictions = {}
        with open(os.path.join(results_dir, res_file), 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) >= 3:
                    img_id = normalize(os.path.splitext(parts[0])[0])
                    ques_norm = normalize(parts[1])
                    predictions[img_id + "_" + ques_norm] = normalize(parts[2])

        # 2. Find corresponding Ground Truth (GT) directory
        target_gt_dir = None
        for d in os.listdir(gt_root):
            if d.lower() == cat_name_low:
                target_gt_dir = os.path.join(gt_root, d)
                break
        if not target_gt_dir: continue

        correct_count = 0
        img_pair_correct = {}  # {img_id: [bool, bool]}
        total_questions = 0

        # 3. Recursively scan all GT txt files under this category
        for root, dirs, files in os.walk(target_gt_dir):
            for f in files:
                # Exclude summary tables, only read individual txt files named after images
                if f.endswith('.txt') and f.lower() != (cat_name_low + ".txt"):
                    img_id_norm = normalize(os.path.splitext(f)[0])
                    gt_txt_path = os.path.join(root, f)

                    with open(gt_txt_path, 'r', encoding='utf-8') as gtf:
                        for line in gtf:
                            line = line.strip()
                            if not line: continue
                            parts = line.split('\t')
                            if len(parts) < 2: continue

                            gt_q_norm = normalize(parts[0])
                            gt_ans_norm = normalize(parts[1])
                            total_questions += 1

                            # Look up in the prediction dictionary
                            pred_ans = predictions.get(img_id_norm + "_" + gt_q_norm)
                            is_correct = (pred_ans == gt_ans_norm)

                            if is_correct:
                                correct_count += 1

                            if img_id_norm not in img_pair_correct:
                                img_pair_correct[img_id_norm] = []
                            img_pair_correct[img_id_norm].append(is_correct)

        if total_questions == 0: continue

        # 4. Calculate scores
        # Acc+: Both questions associated with the image must be correct
        img_pair_ok = sum([1 for res_list in img_pair_correct.values() if all(res_list) and len(res_list) >= 2])

        acc = (correct_count / total_questions) * 100
        acc_plus = (img_pair_ok / (total_questions / 2)) * 100
        cat_score = acc + acc_plus

        if cat_name_low in perception_cats:
            total_perception_score += cat_score
        elif cat_name_low in cognition_cats:
            total_cognition_score += cat_score

        print(f"{cat_name_low:<22} | {acc:<10.2f} | {acc_plus:<10.2f} | {cat_score:<10.2f}")

    print("-" * 65)
    print(f"Perception Score: {total_perception_score:.2f} / 2000")
    print(f"Cognition  Score: {total_cognition_score:.2f} / 800")


if __name__ == "__main__":
    calculate_score("mme_results_base", "YOUR_OWN_PATH")