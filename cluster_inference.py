import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from transformers import T5Tokenizer, T5EncoderModel
import hdbscan
import umap
from typing import List, Tuple
import re

print("正在載入 Llama-3.1 模型...")

BASE_MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

llama_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
)
llama_model.eval()

llama_tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
llama_tokenizer.pad_token = "<|eot_id|>"
llama_tokenizer.padding_side = "left"

print("正在載入 T5 Encoder 模型...")
T5_MODEL_ID = "t5-base"
t5_tokenizer = T5Tokenizer.from_pretrained(T5_MODEL_ID, legacy=False)
t5_model = T5EncoderModel.from_pretrained(T5_MODEL_ID).to("cuda" if torch.cuda.is_available() else "cpu")
t5_model.eval()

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

def generate_tags_llama(sentence: str, max_new_tokens: int = 64) -> Tuple[str, List[str]]:
    
    initial_prompt_template = """
        You are a tagging assistant for text classification.

        Task:
        Given one sentence, output 10 concise tags that best describe:
        - content/topic (e.g., poem, code, news, legal)
        - style/tone (e.g., humorous, formal, sarcastic)
        - structure/formatting (e.g., dialogue, list, markdown)

        Rules:
        - Output only a comma-separated list of tags.
        - Use singular, lowercase English words.
        - Do NOT invent meta-comments, only tags.

        Example 1:
        Sentence: "Rewrite this poem into a more modern style, but keep the original rhyme scheme."
        Tags: poem, rewrite, modern, rhyme, style

        Example 2:
        Sentence: "Summarize the following technical blog post about neural networks in bullet points."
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


        inputs = llama_tokenizer(
            current_prompt,
            return_tensors="pt",
            padding=True,
            return_attention_mask=True
        ).to(llama_model.device)

        with torch.no_grad():
            outputs = llama_model.generate(
                inputs.input_ids,
                attention_mask=inputs.attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                top_p=0.9,
                temperature=0.7,
                eos_token_id=llama_tokenizer.eos_token_id, 
            )

        response = llama_tokenizer.decode(outputs[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True).strip()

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

def get_t5_embeddings(tags: List[str]) -> np.ndarray:

    embeddings = []
    device = t5_model.device
    
    print(f"正在為 {len(tags)} 個標籤生成 T5 向量...")
    
    for tag in tags:
        inputs = t5_tokenizer(tag, return_tensors="pt").to(device)
        
        with torch.no_grad():
            outputs = t5_model(**inputs)
        
        # Mean Pooling: 取最後一層隱藏狀態的平均值作為標籤向量
        # shape: [batch_size, seq_len, hidden_dim] -> [1, hidden_dim]
        embedding = outputs.last_hidden_state.mean(dim=1).cpu().numpy().flatten()
        embeddings.append(embedding)
        
    return np.array(embeddings)

def generate_cluster_name(tags: List[str]) -> str:
    tags_str = ", ".join(tags)
    
    prompt = (
        "Summarize the following tags into ONE short topic name.\n"
        "Output ONLY the topic name, no explanation, no extra text.\n\n"
        "Examples:\n"
        "Tags: apple, banana, cherry\n"
        "Topic: Fruit\n\n"
        "Tags: stock, market, finance, crash\n"
        "Topic: Economy\n\n"
        f"Tags: {tags_str}\n"
        "Topic:"
    )

    inputs = llama_tokenizer(
        prompt, 
        return_tensors="pt", 
        padding=True, 
        return_attention_mask=True
    ).to(llama_model.device)

    with torch.no_grad():
        outputs = llama_model.generate(
                inputs.input_ids,
                attention_mask=inputs.attention_mask,
                max_new_tokens=8,
                do_sample=True,
                top_p=0.9,
                temperature=0.7,
                eos_token_id=llama_tokenizer.eos_token_id, 
            )

    raw_output = llama_tokenizer.decode(outputs[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True).strip()
    
    topic = raw_output.split("\n")[0]

    for sep in [",", "-", "–", "—", ":"]:
        topic = topic.split(sep)[0]
    topic = topic.strip()

    return topic

def cluster_and_find_themes(tags_a: List[str], tags_b: List[str]):
    """
    使用 UMAP + HDBSCAN 對兩個句子的標籤進行聚類，找出共同主題。
    """
    all_tags = tags_a + tags_b

    if len(all_tags) < 2:
        print("標籤數量不足 (少於 2 個)，無法進行聚類。")
        return

    source_map = [0] * len(tags_a) + [1] * len(tags_b)
    
    vectors = get_t5_embeddings(all_tags)
    
    # 2. 降維 (UMAP)
    # 避免維度爆炸
    if len(all_tags) >= 5:
        n_neighbors = min(5, len(all_tags) - 1)
        umap_reducer = umap.UMAP(n_neighbors=n_neighbors, n_components=min(5, len(all_tags)-2), metric='cosine', random_state=42)
        reduced_vectors = umap_reducer.fit_transform(vectors)
    else:
        print("數據量較少，跳過 UMAP 降維，直接使用 T5 向量進行聚類")
        reduced_vectors = vectors.astype(np.float64) # HDBSCAN 需要 float64
    
    # 3. 聚類 (HDBSCAN)
    # min_cluster_size 設為 2，即使只有兩個標籤也能成群
    clusterer = hdbscan.HDBSCAN(min_cluster_size=2, min_samples=1, metric='euclidean', cluster_selection_method='eom')
    labels = clusterer.fit_predict(reduced_vectors)
    
    # 4. 分析結果
    clusters = {}
    for tag, label, src in zip(all_tags, labels, source_map):
        if label == -1: continue # 噪聲點忽略
        if label not in clusters: clusters[label] = {'tags': [], 'sources': set()}
        clusters[label]['tags'].append(tag)
        clusters[label]['sources'].add(src)
    
    print("\n" + "="*40)
    print("共同主題 (Common Themes)")
    print("="*40)
    
    found_common = False

    # sort clusters by label
    sorted_clusters = sorted(clusters.items(), key=lambda x: x[0])

    for label, data in sorted_clusters:
        if 0 in data['sources'] and 1 in data['sources']:
            found_common = True
            unique_tags = list(set(data['tags']))
            
            print(f"正在分析聚類 {label+1} 的主題名稱...", end="\r")
            topic_name = generate_cluster_name(unique_tags)
            # -------------------------------
            
            print(f"共同主題 {label+1}: 【 {topic_name} 】")
            print(f"包含標籤: {', '.join(unique_tags)}")
            print("-" * 40)
    
    if not found_common:
        print("未發現顯著的共同主題聚類。")
    

sentence_1 = "Wanted to share this conference on Cloud Data Lake and Future of Data conference being hosted by some big shots. Thought it might be relevant to some people here. [<url>"
sentence_2 = "Wanted to share this conference on Data Lake and Future of Data conference being hosted by some influential figures. Thought it might be relevant to some people here. [<url>"

print(f"\n句子 1: {sentence_1}")
print(f"句子 2: {sentence_2}\n")

# 步驟 1: 生成標籤
tags1_str, tags1_list = generate_tags_llama(sentence_1)
tags2_str, tags2_list = generate_tags_llama(sentence_2)

print(f"Llama 標籤 (句子 1): {tags1_str}")
print(f"Llama 標籤 (句子 2): {tags2_str}\n")

# 步驟 2 & 3: 向量化與聚類
if tags1_list and tags2_list:
    cluster_and_find_themes(tags1_list, tags2_list)
else:
    print("標籤生成失敗，無法進行聚類。")