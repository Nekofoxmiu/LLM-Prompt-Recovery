---
library_name: peft
license: llama3.1
base_model: meta-llama/Llama-3.1-8B-Instruct
tags:
- generated_from_trainer
datasets:
- rewrite_chunks/llama31_prompt_recovery_train.jsonl
model-index:
- name: qlora_out_llama31_prompt_recovery
  results: []
---

<!-- This model card has been generated automatically according to the information the Trainer had access to. You
should probably proofread and complete it, then remove this comment. -->

[<img src="https://raw.githubusercontent.com/axolotl-ai-cloud/axolotl/main/image/axolotl-badge-web.png" alt="Built with Axolotl" width="200" height="32"/>](https://github.com/axolotl-ai-cloud/axolotl)
<details><summary>See axolotl config</summary>

axolotl version: `0.10.0`
```yaml
base_model: meta-llama/Llama-3.1-8B-Instruct
model_type: LlamaForCausalLM
tokenizer_type: AutoTokenizer

load_in_8bit: false
load_in_4bit: true
strict: false

datasets:
  - path: rewrite_chunks/llama31_prompt_recovery_train.jsonl
    type: chat_template
    field_messages: messages
    chat_template: llama3 
    roles_to_train:
      - assistant

dataset_prepared_path: last_run_prepared_llama31_prompt_recovery
val_set_size: 0.05 
output_dir: ./qlora_out_llama31_prompt_recovery

adapter: qlora
lora_model_dir:

sequence_len: 512
sample_packing: true
pad_to_sequence_len: true

lora_r: 16
lora_alpha: 16
lora_dropout: 0.05
lora_fan_in_fan_out:
lora_target_modules:
  - gate_proj
  - down_proj
  - up_proj
  - q_proj
  - v_proj
  - k_proj
  - o_proj

lora_modules_to_save:
  - embed_tokens
  - lm_head

bnb_4bit_quant_type: nf4
bnb_4bit_use_double_quant: true
bnb_4bit_compute_dtype: bfloat16

gradient_accumulation_steps: 4 
micro_batch_size: 4              
num_epochs: 10                     
optimizer: adamw_bnb_8bit
lr_scheduler: cosine
learning_rate: 3e-5 

train_on_inputs: false           
group_by_length: false

bf16: true
fp16: false
tf32: false

gradient_checkpointing: true
auto_resume_from_checkpoints: true
logging_steps: 20

flash_attention: false

warmup_ratio: 0.1
eval_steps: 4
eval_table_size: 
eval_table_max_new_tokens: 128
eval_sample_packing: false

save_strategy: steps
save_steps: 100
save_total_limit: 5

weight_decay: 0.0

special_tokens:
  pad_token: <|eot_id|>
  eos_token: <|eot_id|>
  bos_token: <|begin_of_text|>

```

</details><br>

# qlora_out_llama31_prompt_recovery

This model is a fine-tuned version of [meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) on the rewrite_chunks/llama31_prompt_recovery_train.jsonl dataset.
It achieves the following results on the evaluation set:
- Loss: 0.0003

## Model description

More information needed

## Intended uses & limitations

More information needed

## Training and evaluation data

More information needed

## Training procedure

### Training hyperparameters

The following hyperparameters were used during training:
- learning_rate: 3e-05
- train_batch_size: 4
- eval_batch_size: 4
- seed: 42
- distributed_type: multi-GPU
- num_devices: 2
- gradient_accumulation_steps: 4
- total_train_batch_size: 32
- total_eval_batch_size: 8
- optimizer: Use OptimizerNames.ADAMW_BNB with betas=(0.9,0.999) and epsilon=1e-08 and optimizer_args=No additional optimizer arguments
- lr_scheduler_type: cosine
- lr_scheduler_warmup_steps: 30
- training_steps: 300

### Training results

| Training Loss | Epoch  | Step | Validation Loss |
|:-------------:|:------:|:----:|:---------------:|
| No log        | 0      | 0    | 2.0159          |
| No log        | 0.1311 | 4    | 2.0029          |
| No log        | 0.2623 | 8    | 1.8970          |
| No log        | 0.3934 | 12   | 1.5868          |
| No log        | 0.5246 | 16   | 1.0671          |
| 1.6503        | 0.6557 | 20   | 0.6225          |
| 1.6503        | 0.7869 | 24   | 0.3483          |
| 1.6503        | 0.9180 | 28   | 0.1163          |
| 1.6503        | 1.0328 | 32   | 0.0541          |
| 1.6503        | 1.1639 | 36   | 0.0446          |
| 0.2555        | 1.2951 | 40   | 0.0272          |
| 0.2555        | 1.4262 | 44   | 0.0134          |
| 0.2555        | 1.5574 | 48   | 0.0020          |
| 0.2555        | 1.6885 | 52   | 0.0012          |
| 0.2555        | 1.8197 | 56   | 0.0006          |
| 0.0156        | 1.9508 | 60   | 0.0004          |
| 0.0156        | 2.0656 | 64   | 0.0007          |
| 0.0156        | 2.1967 | 68   | 0.0018          |
| 0.0156        | 2.3279 | 72   | 0.0003          |
| 0.0156        | 2.4590 | 76   | 0.0004          |
| 0.0044        | 2.5902 | 80   | 0.0013          |
| 0.0044        | 2.7213 | 84   | 0.0013          |
| 0.0044        | 2.8525 | 88   | 0.0004          |
| 0.0044        | 2.9836 | 92   | 0.0003          |
| 0.0044        | 3.0984 | 96   | 0.0005          |
| 0.0012        | 3.2295 | 100  | 0.0013          |
| 0.0012        | 3.3607 | 104  | 0.0003          |
| 0.0012        | 3.4918 | 108  | 0.0001          |
| 0.0012        | 3.6230 | 112  | 0.0001          |
| 0.0012        | 3.7541 | 116  | 0.0001          |
| 0.0003        | 3.8852 | 120  | 0.0002          |
| 0.0003        | 4.0    | 124  | 0.0005          |
| 0.0003        | 4.1311 | 128  | 0.0005          |
| 0.0003        | 4.2623 | 132  | 0.0006          |
| 0.0003        | 4.3934 | 136  | 0.0006          |
| 0.0001        | 4.5246 | 140  | 0.0006          |
| 0.0001        | 4.6557 | 144  | 0.0004          |
| 0.0001        | 4.7869 | 148  | 0.0004          |
| 0.0001        | 4.9180 | 152  | 0.0003          |
| 0.0001        | 5.0328 | 156  | 0.0003          |
| 0.0           | 5.1639 | 160  | 0.0003          |
| 0.0           | 5.2951 | 164  | 0.0003          |
| 0.0           | 5.4262 | 168  | 0.0004          |
| 0.0           | 5.5574 | 172  | 0.0004          |
| 0.0           | 5.6885 | 176  | 0.0004          |
| 0.0           | 5.8197 | 180  | 0.0005          |
| 0.0           | 5.9508 | 184  | 0.0004          |
| 0.0           | 6.0656 | 188  | 0.0003          |
| 0.0           | 6.1967 | 192  | 0.0004          |
| 0.0           | 6.3279 | 196  | 0.0003          |
| 0.0           | 6.4590 | 200  | 0.0003          |
| 0.0           | 6.5902 | 204  | 0.0004          |
| 0.0           | 6.7213 | 208  | 0.0003          |
| 0.0           | 6.8525 | 212  | 0.0004          |
| 0.0           | 6.9836 | 216  | 0.0003          |
| 0.0           | 7.0984 | 220  | 0.0003          |
| 0.0           | 7.2295 | 224  | 0.0003          |
| 0.0           | 7.3607 | 228  | 0.0003          |
| 0.0           | 7.4918 | 232  | 0.0003          |
| 0.0           | 7.6230 | 236  | 0.0003          |
| 0.0           | 7.7541 | 240  | 0.0003          |
| 0.0           | 7.8852 | 244  | 0.0003          |
| 0.0           | 8.0    | 248  | 0.0003          |
| 0.0           | 8.1311 | 252  | 0.0004          |
| 0.0           | 8.2623 | 256  | 0.0003          |
| 0.0           | 8.3934 | 260  | 0.0003          |
| 0.0           | 8.5246 | 264  | 0.0003          |
| 0.0           | 8.6557 | 268  | 0.0003          |
| 0.0           | 8.7869 | 272  | 0.0003          |
| 0.0           | 8.9180 | 276  | 0.0003          |
| 0.0           | 9.0328 | 280  | 0.0003          |
| 0.0           | 9.1639 | 284  | 0.0003          |
| 0.0           | 9.2951 | 288  | 0.0003          |
| 0.0           | 9.4262 | 292  | 0.0003          |
| 0.0           | 9.5574 | 296  | 0.0003          |
| 0.0           | 9.6885 | 300  | 0.0003          |


### Framework versions

- PEFT 0.15.2
- Transformers 4.52.3
- Pytorch 2.9.1+cu128
- Datasets 3.6.0
- Tokenizers 0.21.4