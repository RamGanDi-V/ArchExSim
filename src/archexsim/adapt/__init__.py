"""Domain adaptation of the LVLM's own vision tower (LoRA) for criterion-conditioned DIOR.

- data:    training examples from the v5 description runs (pure Python)
- lora:    LoRA on the Qwen3-VL vision blocks; a gain knob (WiSE-FT style interpolation)
- train:   CLI, language-model loss on teacher sentences through the frozen LLM
- dior_adapted: DIOR with an adapter loaded (method names ``dior-adapt:<tag>:<gain>``)
- featset: before/after metric on the look-alike real-photo sets (figures/feature_check)
- jobs:    writes Colab runner job files for the minimal plan (docs/adapt_plan_ko.md)
"""
