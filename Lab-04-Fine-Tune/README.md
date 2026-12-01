# Lab 04 — Fine-Tuning an LLM with QLoRA

**Module:** PUSL3205 — Large Language Models and Generative AI  
**Environment:** Google Colab · NVIDIA Tesla T4 (14.56 GB VRAM)  
**Model:** `Qwen/Qwen2.5-0.5B-Instruct`

## Objective

Fine-tune a small instruction-tuned language model using **QLoRA**, then compare its responses with those of the original model. The chosen domain is **ByteBridge Computers**, a fictional computer shop in Colombo, Sri Lanka, offering computers, accessories, and repair services.

## Implementation

1. Installed the required Hugging Face libraries and checked GPU availability.
2. Created **70 question–answer pairs** covering seven customer-support categories (35 information topics, each with two question variations).
3. Loaded Qwen2.5-0.5B-Instruct with **4-bit NF4 quantization** and attached LoRA adapters using PEFT.
4. Fine-tuned the adapters with TRL's `SFTTrainer` and plotted the training loss.
5. Compared the original and fine-tuned model on **14 unseen questions**, including paraphrased, combined-fact, and unknown-information questions.

### Training configuration

| Setting | Value |
|---|---|
| Fine-tuning method | QLoRA (4-bit NF4 + LoRA) |
| LoRA target modules | `q_proj`, `v_proj` |
| LoRA rank / alpha | 8 / 16 |
| Trainable parameters | 540,672 (0.1093%) |
| Epochs | 6 |
| Learning rate | 2e-4 |
| Batch size / accumulation | 2 / 2 (effective batch size: 4) |
| Scheduler / warmup | Linear / 11 steps |
| Precision | FP16 training; FP32 trainable adapters |

## Results and evidence

**Training loss** decreased from approximately **2.27** at step 5 to **0.82** at step 105, indicating better prediction of the *training answers* over time. This does not, by itself, establish accuracy on new questions.

![Training loss during QLoRA fine-tuning](screenshots/training_loss_curve.png)

*Figure 1. Training loss over logged training steps.*

**Original vs fine-tuned model:** The fine-tuned model correctly answered some unseen paraphrases, including Sunday opening, mouse starting price, and free in-store collection. However, it also invented or distorted important details: it located the shop in **Kigali** rather than **Colombo**, gave the wrong desktop starting price, and incorrectly described warranty coverage.

![Comparison of original and fine-tuned model responses](screenshots/model_comparison.png)

*Figure 2. Side-by-side responses to the same 14 evaluation questions.*

## Observations and limitations

- **Some domain adaptation occurred:** Selected shop-specific answers improved compared with the original model.
- **Reliability remained limited:** Several factual answers were incorrect, and the model struggled with combining information and acknowledging unknown facts.
- **The dataset was narrow:** Although it contained 70 examples, these represented only 35 distinct topics; this may have limited generalization.
- **Evaluation was small:** The 14-question comparison was useful for qualitative analysis but does not establish comprehensive performance. No separate validation loss was measured, so overfitting cannot be determined.

**Possible future improvements:** Broaden the training dataset with more varied conversations and examples of appropriately saying information is unknown; use a separate validation set for model selection or early stopping; and evaluate on a larger, consistently scored test set.

## Learning outcomes

This lab provided practical experience with **4-bit quantization, LoRA adapters, PEFT, supervised fine-tuning using TRL, mixed-precision training, and model evaluation**. It also demonstrated an important distinction: **a lower training loss does not guarantee factually reliable customer-support answers**.

## How to run

Open [`Lab_04_Computer_Shop_Fine_Tuning.ipynb`](notebooks/Lab_04_Computer_Shop_Fine_Tuning.ipynb) in Google Colab, select a GPU runtime, and run the cells in order. The fictional Q&A dataset is defined inside the notebook; no external dataset file is required. Library versions and Colab GPU availability may affect reproducibility.
