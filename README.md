# LLM Practical Portfolio

**PUSL3205 — Large Language Models and Generative AI**  
**Assessment:** Practical Portfolio (P1) · 2026/27

This repository documents my work across six laboratory activities, from traditional Natural Language Processing (NLP) to Transformer models, fine-tuning, Retrieval-Augmented Generation (RAG), and tool-using AI agents.

Each lab has its own README, implementation files, and relevant outputs or evidence. The aim of this portfolio is not only to show what I built, but also to explain the decisions, experiments, challenges, and lessons behind the work.

## Laboratory Portfolio

| Lab | Focus | What I worked on |
|---|---|---|
| **[01 — Sentiment Analysis](Lab-01-Sentiment-Analysis/README.md)** | NLP foundations and classification | Cleaned IMDb reviews; used Bag-of-Words and traditional classifiers; extended the comparison to LSTM and CNN models. |
| **[02 — AI in Everyday Life](Lab-02-LLM-Everyday-Life/README.md)** | LLM applications and responsible design | Contributed to the **NextUp AI** student-planning concept, with prototype screens, design decisions, and resource-efficient AI proposals. |
| **[03 — Tiny Transformer](Lab-03-Tiny-Transformer/README.md)** | Transformer architecture and text generation | Built a character-level Transformer on TinyStories; trained, generated text, compared model settings, and saved a model checkpoint. |
| **[04 — LLM Fine-Tuning](Lab-04-Fine-Tune/README.md)** | Domain adaptation with QLoRA | Fine-tuned Qwen2.5-0.5B-Instruct for a fictional computer shop and compared original and fine-tuned responses on unseen questions. |
| **[05 — RAG Pipeline](Lab-05-RAG-Pipeline/README.md)** | Document-grounded question answering | Built a university PDF assistant and evaluated vector search, reranking, hybrid retrieval, and hybrid retrieval with reranking. |
| **[06 — AI Agents](Lab-06-AI-Agents/README.md)** | Tool calling, memory, RAG, and APIs | Built progressively extended agents for Calculator, desktop utilities, SQLite memory, university document search, and Google Calendar. |

## Selected Results and Experiments

- **Lab 01:** Compared four sentiment classifiers on the same held-out IMDb test set. The LSTM achieved **76.00% accuracy**, only slightly above Logistic Regression at **75.33%**, highlighting the value of a simple baseline.
- **Lab 03:** Compared Transformer depth, attention heads, and training duration. The best validation loss recorded during extended training was **0.8608**, but generated stories still showed limits in coherence.
- **Lab 04:** Used QLoRA with **70 question–answer examples**, then tested **14 unseen questions**. The comparison showed both improvements and factual errors after fine-tuning.
- **Lab 05:** Evaluated four RAG retrieval configurations on **12 questions**. Reranking improved the order of relevant evidence, but better retrieval rankings did not consistently lead to better generated answers. Reported answer-accuracy figures are **provisional AI-assisted assessments**, not independently verified grades.
- **Lab 06:** Tested real tool execution, persistent memory across restarts, document retrieval, and Google Calendar event creation with user approval.

Detailed results, screenshots, notebook outputs, and limitations are provided in the individual lab folders.

## How to Explore the Repository

1. **Open a lab README** from the table above for its objective, implementation, evidence, observations, and learning outcomes.
2. **View notebooks and source files** for the implementation. Lab 03 and Lab 04 use Google Colab workflows; Lab 05 and Lab 06 use local Python and Ollama.
3. **Check screenshots, plots, and saved evaluation results** in the relevant lab folders. The Lab 05 vector database and Lab 06 memory database are generated locally and are not included in the repository.
4. **Read the [Final Reflection](Final-Reflection.md)** for what I learned across the module, the challenges I encountered, and how my understanding developed.

## Tools and Learning Resources

The activities use Python, Jupyter/Google Colab, Scikit-learn, TensorFlow, PyTorch, Hugging Face Transformers, PEFT/TRL, LangChain, Ollama, ChromaDB, Streamlit, SQLite, and Google Calendar API, as relevant to each lab.

The laboratory sheets, lecture slides, and supporting materials shared during PUSL3205 guided the work.
