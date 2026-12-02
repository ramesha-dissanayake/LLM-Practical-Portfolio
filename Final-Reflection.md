# Final Reflection — PUSL3205: Large Language Models and Generative AI

These six labs helped me connect the different topics in this module. At first, I was mainly focused on getting the expected output. As the work became more advanced, I began to pay closer attention to *how* the result was produced, how I could evaluate it, and what could go wrong even when the output looked convincing.

## Starting with NLP and Practical Problem-Solving

Lab 1 introduced me to the complete text-classification workflow. I cleaned IMDb reviews, explored the data, created Bag-of-Words features, and trained Logistic Regression and SVM models. I also compared them with LSTM and CNN models. The LSTM achieved 76.00% test accuracy, but Logistic Regression was close behind at 75.33%. The neural models also showed signs of overfitting. This taught me that greater complexity does not automatically give better results, especially with limited data.

Lab 2 helped me think beyond model performance. In our group activity, we designed **NextUp AI**, a student-planning concept with prototype screens and a proposed workflow. We considered how an LLM could turn scattered academic information into tasks, while ordinary program logic could handle simpler operations. Discussing resource efficiency and asking users to approve timetable changes showed me that a useful AI product also needs to be practical, understandable, and responsible. This was a design exercise without a requirement for a completed application.

## Understanding and Adapting Language Models

Building a character-level Transformer in Lab 3 helped me understand concepts that previously felt quite theoretical. I worked with token and positional embeddings, causal masking, multi-head self-attention, feed-forward layers, and next-character prediction. I also experimented with model depth, attention heads, training epochs, and sampling temperature. Extended training reached a best validation loss of 0.8608, but some generated stories still repeated words or lost their direction. I learned that prediction metrics are valuable, but generated text also needs to be judged for coherence.

Lab 4 introduced a different approach: adapting a pretrained model rather than training one from scratch. I used QLoRA to fine-tune Qwen2.5-0.5B-Instruct using 70 question–answer examples for a fictional computer shop, then compared it with the original model on 14 unseen questions. The lower training loss and improved answers to some questions were encouraging. However, the model also invented details, including an incorrect shop location. This made the limitation clear to me: **fine-tuning can change model behaviour without guaranteeing factual accuracy**.

## From Knowledge Retrieval to AI Agents

In Lab 5, I built a university RAG assistant using document chunking, embeddings, ChromaDB, Ollama, and Streamlit. The more interesting part was comparing vector retrieval, reranking, hybrid search, and hybrid search with reranking. Reranking improved the position of relevant handbook evidence, but the answer-quality results did not improve consistently. The incorrect classification of a university module in the basic system was a useful example. I learned that finding a relevant passage and producing a correct answer are **two separate things**, and that citations still need to support the claims being made.

Lab 6 showed me how an LLM can move beyond responding with text. I built agents that selected tools for calculations and desktop tasks, stored information using SQLite, searched university documents, and accessed Google Calendar. One early Calculator test returned the right number in the terminal even though the Calculator window still displayed zero. That experience taught me to verify the actual action, not just trust a success message. Working through Google OAuth was another challenge. Requiring approval before creating calendar events also helped me understand why human control matters when an agent can change information outside the conversation.

## Overall Learning

The biggest lesson I take from these practicals is that a good LLM application depends on more than the language model itself. Data preparation, model choice, evaluation, retrieval quality, reliable tools, and user safeguards all matter. I have also become more aware of the limits of conclusions drawn from small datasets and limited tests.

The lectures, lab sheets, and supporting resources shared throughout the module and the DLE helped me connect these concepts with practical implementations. More than simply completing six activities, I gained confidence in testing results, identifying problems, and thinking critically about how generative AI systems should be built and evaluated.
