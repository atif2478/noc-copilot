# Fine-tuning the LLM

**Goal:** teach a small open model to name the fault from a tower's readings, then compare
it with the same model before training and with the Random Forest.

1. On your computer, create the examples: `python -m src.finetune.build_dataset`.
   This writes 3,200 training, 400 validation and 400 test examples to `data/finetune`.
2. Open a [Google Colab](https://colab.research.google.com) notebook and choose a GPU runtime.
3. Run this in a cell:

   ```
   !git clone https://github.com/atif2478/noc-copilot
   %cd noc-copilot
   !pip install -q -r requirements-finetune.txt
   !mkdir -p data/finetune
   ```

4. Upload the three `.jsonl` files to `noc-copilot/data/finetune`.
5. Run `!python -m src.finetune.train_lora`.
6. Download `models/finetuned/results.json`. It has the scores before and after.

**What LoRA does:** instead of changing the whole model, it trains small extra matrices.
That needs much less memory, so it fits on a free GPU.

**Reading the result:** the test set has the same number of examples per fault, so guessing
scores about 25%. The Random Forest will probably still be better, because it is made for
tables of numbers. That comparison is a useful finding for your report.

The app does not use the fine-tuned model automatically.
