import requests
import json
from typing import Dict, Any


class NextTokenPredictorClient:
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
    
    def predict(
        self,
        text: str,
        max_new_tokens: int = 50,
        use_greedy: bool = True,
        temperature: float = 1.0,
        top_k: int = 50
    ) -> Dict[str, Any]:
        url = f"{self.base_url}/predict"
        payload = {
            "text": text,
            "max_new_tokens": max_new_tokens,
            "use_greedy": use_greedy,
            "temperature": temperature,
            "top_k": top_k
        }
        
        response = requests.post(url, json=payload)
        response.raise_for_status()
        return response.json()
    
    def info(self) -> Dict[str, Any]:
        url = f"{self.base_url}/"
        response = requests.get(url)
        response.raise_for_status()
        return response.json()


def format_response(response: Dict[str, Any]) -> str:
    output = []
    output.append("=" * 80)
    output.append("最小Next-Token Predictor 结果")
    output.append("=" * 80)
    output.append("")
    
    output.append("【输入文本】")
    output.append(f"  {response['input_text']}")
    output.append("")
    
    output.append("【环节1: Tokenizer输出】")
    output.append(f"  Token数量: {len(response['token_ids'])}")
    output.append("  " + "-" * 70)
    output.append(f"  {'索引':<6} {'Token ID':<10} {'Token':<15}")
    output.append("  " + "-" * 70)
    for idx, (token_id, token) in enumerate(zip(response['token_ids'], response['tokens'])):
        token_repr = repr(token)
        output.append(f"  {idx:<6} {token_id:<10} {token_repr:<15}")
    output.append("")
    
    output.append("【环节3: Logits形状】")
    output.append(f"  Shape: {response['logits_shape']}")
    output.append(f"  说明: (batch_size, sequence_length, vocab_size)")
    output.append("")
    
    output.append("【环节4+5: Top-5候选Next Tokens与概率】")
    output.append("  " + "-" * 70)
    output.append(f"  {'排名':<4} {'Token':<15} {'Token ID':<10} {'概率':<15}")
    output.append("  " + "-" * 70)
    for i, candidate in enumerate(response['top_5_candidates'], 1):
        token_repr = repr(candidate['token'])
        output.append(f"  {i:<4} {token_repr:<15} {candidate['token_id']:<10} {candidate['probability']:.6f}")
    output.append("")
    
    output.append("【环节6: 生成的续写结果】")
    output.append(f"  续写文本: {response['generated_text']}")
    output.append("")
    
    output.append("【完整输出】")
    output.append(f"  {response['full_output']}")
    output.append("")
    output.append("=" * 80)
    
    return "\n".join(output)


def main():
    client = NextTokenPredictorClient()
    
    print("连接到服务...")
    try:
        info = client.info()
        print(f"服务信息: {info['message']}")
        print(f"模型: {info['model']}")
        print()
    except requests.exceptions.ConnectionError:
        print("错误: 无法连接到服务。请先运行: python server.py")
        return
    
    test_texts = [
        "人工智能的未来发展方向是",
        "机器学习的核心思想是",
        "深度学习模型的工作原理是"
    ]
    
    for i, text in enumerate(test_texts, 1):
        print(f"\n{'='*80}")
        print(f"测试案例 {i}: {text}")
        print("=" * 80)
        
        try:
            print("\n使用 Greedy Decoding (贪婪搜索)...")
            response_greedy = client.predict(
                text=text,
                max_new_tokens=50,
                use_greedy=True
            )
            print(format_response(response_greedy))
            
            print("\n使用 Sampling (采样, temperature=0.7)...")
            response_sample = client.predict(
                text=text,
                max_new_tokens=50,
                use_greedy=False,
                temperature=0.7,
                top_k=50
            )
            print(format_response(response_sample))
            
        except Exception as e:
            print(f"错误: {e}")
    
    print("\n" + "=" * 80)
    print("交互模式 (输入 'quit' 退出)")
    print("=" * 80)
    
    while True:
        try:
            user_input = input("\n请输入一段文本: ").strip()
            if user_input.lower() == 'quit':
                print("再见!")
                break
            
            if not user_input:
                continue
            
            print("\n选择解码方式:")
            print("1. Greedy Decoding (贪婪搜索)")
            print("2. Sampling (采样)")
            choice = input("请选择 (1/2, 默认1): ").strip()
            
            use_greedy = choice != '2'
            
            if use_greedy:
                print("\n使用 Greedy Decoding...")
            else:
                temperature = input("请输入 temperature (默认0.7): ").strip()
                temperature = float(temperature) if temperature else 0.7
                print(f"\n使用 Sampling (temperature={temperature})...")
            
            response = client.predict(
                text=user_input,
                max_new_tokens=50,
                use_greedy=use_greedy,
                temperature=temperature if not use_greedy else 1.0
            )
            print(format_response(response))
            
        except KeyboardInterrupt:
            print("\n\n再见!")
            break
        except Exception as e:
            print(f"错误: {e}")


if __name__ == "__main__":
    main()
