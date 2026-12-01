# Lab 03 — Developing a Tiny Transformer Language Model

**Module:** PUSL 3205 — Large Language Models and Generative AI  
**Lab:** 03 — Developing a Tiny Transformer Language Model

## 1. Objective

Build and train a small, character-level Transformer language model using the [TinyStories dataset](https://huggingface.co/datasets/roneneldan/TinyStories). The aim is to understand how a Transformer learns to predict the next character, evaluate its predictions, and test how different model settings affect the stories it generates.

## 2. Tasks and Implementation

| Stage | Work completed |
|---|---|
| **Dataset preparation** | Loaded 3,000 training stories and 300 validation stories from separate TinyStories splits. Explored story lengths and text patterns. |
| **Tokenisation** | Built a character-level vocabulary of 91 tokens, including an end-of-story token, and prepared input/target sequences for next-character prediction. |
| **Transformer architecture** | Implemented token and positional embeddings, masked multi-head self-attention, feed-forward layers, residual connections, and layer normalisation. |
| **Training** | Trained the baseline model for 8 epochs using cross-entropy loss, AdamW, learning-rate scheduling, and gradient clipping. Ran a separate extended experiment for up to 20 epochs, saving the best checkpoint. |
| **Evaluation and generation** | Measured validation loss and character-level perplexity. Generated stories using different sampling temperatures. |
| **Model experiments** | Compared eight configurations, changing the number of layers, attention heads, and training epochs. |
| **Saving and interface** | Saved the model weights, configuration, and vocabulary; tested reloading; built an optional Gradio story generator. |

The baseline Transformer uses **4 layers, 4 attention heads, 128-dimensional embeddings, and a context window of 128 characters**, with **833,115 trainable parameters**.

## 3. Results and Evidence

| Result | Value |
|---|---:|
| Baseline validation loss after 8 epochs | **0.9636** |
| Best validation loss during extended training | **0.8608 (epoch 18)** |
| Final validation loss (100 sampled batches) | **0.8690** |
| Final character-level perplexity | **2.3845** |
| Best 3-epoch layer experiment | **6 layers (validation loss: 1.1127)** |

The best checkpoint was reached at epoch 18 of the extended run. The final evaluation used a different set of sampled validation batches, so its loss is slightly different.

**Supporting evidence:**

- **[`notebooks/`](notebooks/)** — Contains the [complete Lab 03 notebook](notebooks/Lab_03_Tiny_Transformer.ipynb), including code, training logs, experiment results, generated stories, and explanations.
- **[`results/`](results/)** — Contains the saved training and validation loss curves, extended training curves, and validation-loss comparison graph for the model experiments.
- **[`screenshots/`](screenshots/)** — Contains screenshots of the Gradio story generator showing different prompts, temperature settings, and generated stories.

## 4. Observations and Challenges

- **Training duration:** Longer training improved prediction loss. The separate extended training run reached its best validation loss of **0.8608 at epoch 18**.
- **Transformer layers:** The 6-layer model had the lowest validation loss among the 3-epoch layer experiments, but used more parameters than smaller models.
- **Attention heads:** Changing the number of attention heads produced only small differences. Using more heads did not automatically improve results.
- **Generated stories:** The model learned familiar story openings and readable phrases, but still made spelling mistakes, repeated words, and sometimes changed direction without making sense.
- **Temperature:** Lower temperatures generally produced more predictable text, while higher temperatures gave more variety but also more errors in our samples.
- **Challenges and limits:** Training on a GPU made the experiments more practical. However, the small dataset subset and **128-character context window** limit what the model can learn and remember. Story comparisons are based on a small number of generated samples.

The notebook includes a separate discussion of the techniques used to support training and possible future improvements.

## 5. Learning Outcomes

- Understood how **character-level tokenisation** and next-character prediction work.
- Learned how to build Transformer blocks using **masked self-attention, positional embeddings, and feed-forward layers** in PyTorch.
- Practised training a language model and tracking **training loss, validation loss, and perplexity**.
- Compared the effects of **model depth, attention heads, and training epochs** on performance.
- Learned how to **save and reload a trained model** and use it through a Gradio interface.
- Recognised why lower prediction loss does not always mean the model will generate a logical story.

## 6. How to Run

1. Open [`notebooks/Lab_03_Tiny_Transformer.ipynb`](notebooks/Lab_03_Tiny_Transformer.ipynb) in **Google Colab** and select a GPU runtime if available.
2. Install any missing packages: `torch`, `datasets`, `pandas`, `matplotlib`, and `gradio`.
3. Run the notebook cells in order. The notebook loads TinyStories from Hugging Face, trains the models, and produces the results and optional Gradio interface.

The Gradio share link created in Colab is temporary; screenshots are included as evidence of the interface.
