from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List, Dict, Any

app = FastAPI(title="最小Next-Token Predictor", version="1.0")

model_name = "Qwen/Qwen2.5-1.5B"

print(f"正在加载模型 {model_name} ...")
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="auto"
)
print(f"模型加载完成，设备: {model.device}")


class PredictRequest(BaseModel):
    text: str
    max_new_tokens: int = 50
    use_greedy: bool = True
    temperature: float = 1.0
    top_k: int = 50


class TokenPrediction(BaseModel):
    token: str
    token_id: int
    probability: float


class PredictResponse(BaseModel):
    input_text: str
    token_ids: List[int]
    tokens: List[str]
    logits_shape: List[int]
    top_5_candidates: List[TokenPrediction]
    generated_text: str
    full_output: str


def step_1_tokenizer(text: str) -> Dict[str, Any]:
    """环节1: Tokenizer - 将文本转换为token ids"""
    inputs = tokenizer(text, return_tensors="pt")
    input_ids = inputs["input_ids"].to(model.device)
    attention_mask = inputs["attention_mask"].to(model.device)
    
    token_ids_list = input_ids[0].tolist()
    tokens = [tokenizer.decode([tid]) for tid in token_ids_list]
    
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "token_ids": token_ids_list,
        "tokens": tokens
    }


def step_2_embedding(input_ids: torch.Tensor) -> torch.Tensor:
    """环节2: Embedding - 将token ids转换为嵌入向量"""
    model_embeddings = model.get_input_embeddings()
    embeddings = model_embeddings(input_ids)
    return embeddings


def step_3_logits(input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """环节3: Logits - 通过模型获取输出logits"""
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits
    return logits


def step_4_softmax(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """环节4: Softmax - 将logits转换为概率分布"""
    next_token_logits = logits[:, -1, :]
    
    if temperature != 1.0:
        next_token_logits = next_token_logits / temperature
    
    probs = F.softmax(next_token_logits, dim=-1)
    return probs


def step_5_get_top_k_candidates(probs: torch.Tensor, top_k: int = 5) -> List[Dict]:
    """获取top-k候选tokens及其概率"""
    top_probs, top_indices = torch.topk(probs, k=top_k, dim=-1)
    
    candidates = []
    for i in range(top_k):
        token_id = top_indices[0, i].item()
        prob = top_probs[0, i].item()
        token = tokenizer.decode([token_id])
        candidates.append({
            "token": token,
            "token_id": token_id,
            "probability": prob
        })
    
    return candidates


def step_6_sampling(probs: torch.Tensor, use_greedy: bool = True, top_k: int = 50) -> int:
    """环节5: Sampling/Greedy Decoding - 选择下一个token"""
    if use_greedy:
        next_token_id = torch.argmax(probs, dim=-1).item()
    else:
        if top_k > 0:
            indices_to_remove = probs < torch.topk(probs, top_k)[0][..., -1, None]
            probs = probs.masked_fill(indices_to_remove, 0.0)
        
        next_token_id = torch.multinomial(probs, num_samples=1)[0].item()
    
    return next_token_id


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    try:
        generated_tokens = []
        current_input_ids = None
        current_attention_mask = None
        logits_shape = None
        top_5_candidates = None
        
        for step in range(request.max_new_tokens):
            if step == 0:
                tokenizer_result = step_1_tokenizer(request.text)
                current_input_ids = tokenizer_result["input_ids"]
                current_attention_mask = tokenizer_result["attention_mask"]
            else:
                next_token_tensor = torch.tensor([[next_token_id]], device=current_input_ids.device)
                current_input_ids = torch.cat([current_input_ids, next_token_tensor], dim=-1)
                
                new_attention_mask = torch.ones((1, 1), device=current_attention_mask.device)
                current_attention_mask = torch.cat([current_attention_mask, new_attention_mask], dim=-1)
            
            logits = step_3_logits(current_input_ids, current_attention_mask)
            
            if step == 0:
                logits_shape = list(logits.shape)
            
            probs = step_4_softmax(logits, request.temperature)
            
            if step == 0:
                top_5_candidates = step_5_get_top_k_candidates(probs, top_k=5)
            
            next_token_id = step_6_sampling(
                probs,
                use_greedy=request.use_greedy,
                top_k=request.top_k
            )
            
            generated_tokens.append(next_token_id)
            
            if next_token_id == tokenizer.eos_token_id:
                break
        
        generated_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        full_output = tokenizer.decode(current_input_ids[0], skip_special_tokens=True)
        
        return PredictResponse(
            input_text=request.text,
            token_ids=tokenizer_result["token_ids"],
            tokens=tokenizer_result["tokens"],
            logits_shape=logits_shape,
            top_5_candidates=[TokenPrediction(**c) for c in top_5_candidates],
            generated_text=generated_text,
            full_output=full_output
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/")
async def root():
    return {
        "message": "最小Next-Token Predictor API",
        "model": model_name,
        "endpoints": {
            "predict": "POST /predict - 生成文本续写",
            "docs": "GET /docs - API文档"
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
