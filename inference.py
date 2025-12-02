import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

BASE_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
LORA_ADAPTER_DIR = "./qlora_out_llama31_prompt_recovery"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
)

model = PeftModel.from_pretrained(base_model, LORA_ADAPTER_DIR)
model.eval()

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
tokenizer.pad_token = "<|eot_id|>"
tokenizer.padding_side = "left"


def generate_response(prompt: str, max_new_tokens: int = 512):
    messages = [{"role": "user", "content": prompt}]
    
    input_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            top_p=0.9,
            temperature=0.7,
            eos_token_id=tokenizer.eos_token_id,
        )

    response = tokenizer.decode(outputs[0][input_ids.shape[-1]:], skip_special_tokens=False)
    
    if "<|eot_id|>" in response:
        response = response.split("<|eot_id|>")[0].strip()
    
    return response

original_text = "Is there anything out there like that? A dataset\n\nEdit: I found mugshots.com but I'd have to implement some clever ML algorithm to extract the data that I want"
rewritten_text = (
    "(Verse 1)\n"
    "There's a tale to tell of datasets bold,\n"
    "Of information tales that need to be told.\n"
    "A quest for data, a treasure to find,\n"
    "Like the map to a hidden treasure of old.\n\n"
    "(Chorus)\n"
    "Are there any datasets out there like that?\n"
    "A collection of tales that won't slip away.\n"
    "I'm searching high and low, far and wide,\n"
    "For a dataset that'll fill me with pride."
)
user_content = (
    "Given the Original Text and its Rewritten Text JSON, output what was the prompt used to achieve the rewrite."
    f"\n{{\n'Original Text':'{original_text}'"
    f"\n'Rewritten Text':'{rewritten_text}'\n}}"
    '\nMake the prompt short and direct'
    '\nReturn using the following JSON structure:'
    '{"prompt": "Your best guess for the prompt used"}'
    '\nReturn a valid JSON as output and nothing more.'
)

test_cases = [
    user_content
]

for i, case in enumerate(test_cases):
    print(f"\n--- 測試案例 {i+1} ---")
    print(f"輸入 (Prompt): {case}")
    response = generate_response(case)
    print(f"模型回覆 (LoRA): {response}")
    print("-" * 20)