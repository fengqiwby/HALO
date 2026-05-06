
# HALO: Correcting Object Hallucinations in MLLMs via Logic-Driven Reasoning Fine-Tuning

This is the open-source implementation of the **HALO** project. HALO aims to significantly mitigate hallucinations in Multimodal Large Language Models (MLLMs) regarding object recognition and spatial relations through **Logical Constraint Mining** and **Fine-grained Chain-of-Thought (CoT) Synthesis**.

## 🏗️ Framework
![HALO Framework](./asset/framework.png) 
*The overview of HALO.*

---

## 🌟 Core Features
- **Logical Miner**: Automatically extracts logical anchors between objects from images to establish objective constraints.
- **Balanced CoT Synthesis**: Generates positive and negative CoT samples at a 1.5:1 ratio, training the model to understand not only "why it is" but also "why it is not."
- **Broad Model Support**: Compatible with the latest state-of-the-art models, including Qwen2.5-VL, LLaVA-1.6, and InternVL-2.5.
- **Significant Performance Gains**: Achieves over a 6% accuracy improvement on the POPE benchmark and substantial score increases in MME.

---

## 📂 Directory Structure

```text
HALO/
├── data_generation/    # Phase 1: Data mining and CoT generation scripts
├── finetuning/         # Phase 2: Fine-tuning scripts based on LLaMA-Factory
├── evaluation/         # Phase 3: Automated evaluation for POPE, MME, and VQA
├── data/               # Data samples (including training formats with a 1.5:1 ratio)
└── requirements.txt    # List of environment dependencies
```

---

## 🗂️ Data Preparation

To reproduce the experiments, you need to download the corresponding datasets and organize them into the `data/` folder. 

### 1. Base Images (COCO 2014)
Our hallucination mining and POPE evaluation both rely on the MS-COCO 2014 validation set.
- **Images (val2014)**: [Download link (6GB)](http://images.cocodataset.org/zips/val2014.zip)

### 2. POPE Benchmark
We use the full version (3000 questions per subset) of the POPE benchmark for evaluation and hard-negative mining.
- [Adversarial Subset](https://raw.githubusercontent.com/AoiDragon/POPE/master/output/coco/coco_pope_adversarial.json)
- [Popular Subset](https://raw.githubusercontent.com/AoiDragon/POPE/master/output/coco/coco_pope_popular.json)
- [Random Subset](https://raw.githubusercontent.com/AoiDragon/POPE/master/output/coco/coco_pope_random.json)

### 3. General Capability Evaluation (Optional)
To verify that our HALO method does not suffer from the "Alignment Tax" (i.e., catastrophic forgetting), we also evaluate the models on MME and VQAv2.
- **MME Benchmark**: Download the images from the [Official Repository](https://github.com/BradyFU/Awesome-Multimodal-Large-Language-Models/tree/Evaluation) or via the[HuggingFace Mirror](https://huggingface.co/datasets/lmms-lab/MME).
- **VQAv2**: Download the raw JSON metadata (Questions & Annotations) hosted by [LLaVA-Eval](https://huggingface.co/datasets/liuhaotian/llava-v1.5-7b-eval/tree/main/vqa). Note: It reuses the COCO val2014 images downloaded in Step 1.

### 📁 Expected Directory Structure
After downloading, please organize the files as follows before running the scripts:

```text
HALO/
├── dataset/
│   ├── val2014/                    # Extracted COCO images
│   │   ├── COCO_val2014_000000000139.jpg
│   │   └── ...
│   ├── pope_coco/                  # POPE JSON files
│   │   ├── coco_pope_adversarial.json
│   │   ├── coco_pope_popular.json
│   │   └── coco_pope_random.json
│   ├── mme_eval/                   # MME benchmark images & txts
│   └── vqav2_eval/                 # VQAv2 JSON annotations
```



## 🛠️ Environment Setup

We recommend using Python 3.10 and a CUDA 12.1 environment:

```bash
# Clone the repository
git clone https://github.com/fengqiwby/HALO.git
cd HALO

# Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Usage Guide

### 1. Data Generation
First, extract image features through the Logical Miner and call an LLM to generate the Chain-of-Thought (CoT):

```bash
# Step 1: Extract logical constraints
python data_generation/step1_logic_miner.py --img_dir YOUR_COCO_IMAGE_PATH

# Step 2: Generate positive/negative sample CoT
python data_generation/step2_teacher_cot.py --api_key YOUR_AZURE_OPENAI_KEY
python data_generation/step2_positive_cot.py
```

### 2. Fine-tuning
We recommend using the [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) framework for fine-tuning. The fine-tuning scripts are located in the `finetuning/` folder:

```bash
# Example: Qwen2.5-VL-7B
bash finetuning/train_qwen2_5_vl.sh
```

### 3. Evaluation
Use the following script to evaluate the model's performance on the POPE benchmark:

```bash
python evaluation/eval_pope.py --model_path ./checkpoints/HALO_Model_Output --data_path ./data/pope_test.json
```

---

## 📊 Experimental Results (Benchmark - POPE)

We validated the effectiveness of HALO across three sub-tasks of the **POPE** benchmark: Adversarial, Popular, and Random. The results demonstrate that HALO significantly improves the model's F1 score while simultaneously enhancing overall accuracy.

| Model | Method | Adv. Acc | Adv. F1 | Pop. Acc | Pop. F1 | Ran. Acc | Ran. F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-VL** | **HALO (Ours)** | **77.30** | **79.86** | **82.10** | **83.60** | **88.80** | **89.08** |
| | Vanilla | 69.07 | 57.24 | 69.57 | 57.59 | 70.10 | 57.63 |
| **InternVL2.5** | **HALO (Ours)** | **87.13** | **87.21** | **89.70** | **89.18** | 91.13 | **90.84** |
| | Vanilla | 86.63 | 86.41 | 89.37 | 88.66 | **91.30** | 90.64 |
| **LLaVA1.6** | **HALO (Ours)** | **84.77** | **83.32** | **86.30** | **84.74** | **87.57** | **85.95** |
| | Vanilla | 83.33 | 82.58 | 84.67 | 84.06 | 87.40 | 85.14 |

> **Note**: HALO exhibits exceptional performance on Qwen2.5-VL, achieving an F1 score improvement of over **22%** specifically in the Adversarial test.

---


## 🤝 Acknowledgments
We would like to express our sincere gratitude to the teams behind **[LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)**, **[Qwen](https://github.com/QwenLM/Qwen2.5-VL)**, **[LLaVA](https://github.com/haotian-liu/LLaVA)**, **[InternVL](https://github.com/OpenGVLab/InternVL)**, and **[SWIFT](https://github.com/modelscope/swift)** for providing such excellent open-source foundations, models, and fine-tuning frameworks.


