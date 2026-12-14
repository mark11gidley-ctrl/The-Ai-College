"""Specialist chat models (roadmap Phase 4).

- `dataset`: turn your documents and question-and-answer files into chat training examples, with the
  same PII redaction the classifier data gets, dedupe, and a locked test split.
- `evalset`: test sets with checkable answers, plus an LLM judge with a fixed rubric, so a
  fine-tuned model can be compared with its base model on the same questions.
- `ollama`: a small client for the Ollama app on this computer (loopback only), and Modelfile
  generation so a fine-tuned model loads into Ollama.
- `page`: the Chat page in the Studio, which asks two models the same question side by side.

- `plan`: which base model and method (LoRA or QLoRA) fit this computer's graphics card.

LoRA fine-tuning and GGUF export need PyTorch and llama.cpp, which are optional and come in a later
part of Phase 4.
"""
