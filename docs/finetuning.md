# Fine-tuning the LLM

**Goal:** teach a small open model to name the fault from a tower's readings, then compare
it with the same model before training and with the Random Forest.

1. Push the project to GitHub, then open the
   [notebook in Colab](https://colab.research.google.com/github/atif2478/noc-copilot/blob/main/notebooks/finetune.ipynb).
2. Choose **Runtime > Change runtime type > T4 GPU** and run the cells from top to bottom.
3. Save the downloaded file as `models/finetune_results.json` on your computer.
4. Run `python -m src.finetune.build_dataset`, then `python -m src.finetune.compare` to see all models side by side.

**What LoRA does:** instead of changing the whole model, it trains small extra matrices.
That needs much less memory, so it fits on a free GPU.

**Reading the result:** the test set has the same number of examples per fault, so guessing
scores about 25%. The comparison is on the same 400 examples for every model. The Random
Forest also sees extra calculated features, so it has more to work with.

The app does not use the fine-tuned model.
