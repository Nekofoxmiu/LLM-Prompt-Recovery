import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import re
from typing import List, Tuple

BASE_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
)

model.eval()

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
tokenizer.pad_token = "<|eot_id|>"
tokenizer.padding_side = "left"

def validate_and_parse_tags(tags_str: str) -> Tuple[bool, List[str]]:
    cleaned_str = tags_str.strip().replace(' ,', ',').replace(', ', ',').replace(' ,', ',')

    if ',' not in cleaned_str:
        return False, []

    # regex: ^[a-zA-Z0-9\- ,]+$ 允許字母、數字、連字符、空格和逗號
    if not re.match(r'^[a-zA-Z0-9\- ,]+$', cleaned_str, re.IGNORECASE):
         return False, []

    tags_list = [tag.strip().lower() for tag in cleaned_str.split(',') if tag.strip()]
    
    if not tags_list:
        return False, []

    return True, tags_list


def generate_tags(sentence: str, max_new_tokens: int = 64) -> Tuple[str, List[str]]:

    initial_prompt_template = """
        You are a tagging assistant for text classification.

        Task:
        Given one sentence, output all concise tags that best describe:
        - content or topic (e.g., poem, code, news, legal)
        - style or tone (e.g., humorous, formal, sarcastic)
        - structure or formatting (e.g., dialogue, list, markdown)

        Rules:
        - Output only a comma-separated list of tags.
        - Use singular English words.
        - Do NOT invent meta-comments, only tags.
        - Do NOT use number list.

        Example 1:
        Sentence: "Rewrite this poem into a more modern style, but keep the original rhyme scheme."
        Reasoning: The sentence involves a poem, asks for rewriting, wants a modern style, mentions rhyme and style.
        Tags: poem, rewrite, modern, rhyme, style

        Example 2:
        Sentence: "Summarize the following technical blog post about neural networks in bullet points."
        Reasoning: The sentence is a summary instruction for technical content, neural networks, presented in bullet points.
        Tags: summary, technical, neural-networks, bullet-list, instruction

        Now process this input.
        Sentence: "{sentence}"
        Tags:
        """.strip()

    max_retries = 10
    retries = 0
    
    current_sentence = sentence
    current_prompt = initial_prompt_template.format(sentence=current_sentence)

    while retries < max_retries:
        
        # 如果是重試，修改提示來引導模型修正格式
        if retries > 0:
            current_prompt = f"""
            Your previous output for the sentence: "{current_sentence}" was: "{response}".
            This output was INCORRECTLY FORMATTED. 
            STRICTLY follow the Rules: Output ONLY a comma-separated list of lowercase tags. NO other text, explanation, or punctuation and no quotes.

            Original Instructions:
            {initial_prompt_template.strip().replace(f'"{current_sentence}"', '[SENTENCE]').replace('Tags:', '[TAGS OUTPUT LOCATION]')}
            
            Now, process the input again.
            Sentence: "{current_sentence}"
            Tags:
            """.strip()


        inputs = tokenizer(
            current_prompt,
            return_tensors="pt",
            padding=True,
            return_attention_mask=True
        ).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                inputs.input_ids,
                attention_mask=inputs.attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                top_p=0.9,
                temperature=0.7,
                eos_token_id=tokenizer.eos_token_id, 
            )

        response = tokenizer.decode(outputs[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True).strip()

        if '\n' in response:
            response = response.split('\n')[0].strip()

        is_valid, tags_list = validate_and_parse_tags(response)

        if is_valid:
            return response, tags_list
        else:
            print(f"[WARN] 格式驗證失敗 (嘗試 {retries + 1}/{max_retries}): 原始輸出: '{response}'")
            retries += 1
    
    # 達到最大重試次數仍失敗
    return response, [] # 返回最後一次的原始輸出和一個空的 List


shanty = (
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
test_cases = [
    shanty,
    "Given the original text and an alternate version of the same text that was rewritten by a LLM. You are expected to find the prompt that was used to generate the rewritten text, try focusing on the differences between the two input text -- it could be content, style, structure, formating, tone, etc...",
    "Llama-3.1-8B-Instruct is a cutting-edge large language model developed by Meta, representing a significant advancement in open-source AI."
]

# 執行測試
print("--- 僅使用基底模型 (Llama-3.1-8B-Instruct) 進行標籤提取與格式驗證 ---")
for i, case in enumerate(test_cases):
    print(f"\n--- 測試案例 {i+1} ---")
    print(f"輸入 (Sentence): {case}")
    
    response_str, response_list = generate_tags(case)
    
    if response_list:
        print(f"模型回覆 (String): {response_str}")
        print(f"下游使用 (List): {response_list}")
        print(f"共 {len(response_list)} 個標籤。")
    else:
        print(f"模型回覆 (String): {response_str}")
        print("格式驗證失敗或達到最大重試次數，無法提供 List 輸出。")

    print("-" * 20)