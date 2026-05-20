import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import get_peft_model, LoraConfig, TaskType

def get_model_and_tokenizer(model_id: str, lora_r: int = 8, lora_alpha: int = 16):
    """
    Tải LLM (Gemma-2, Phi-3, Qwen) với cấu hình 4-bit quantization để tiết kiệm VRAM tối đa.
    
    Các model_id tham khảo:
    - "google/gemma-2-2b"
    - "microsoft/Phi-3-mini-4k-instruct"
    - "Qwen/Qwen2.5-32B" (Cần phần cứng cực mạnh)
    """
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    
    # Sửa lỗi thiếu pad_token ở một số mô hình
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token 

    # Cấu hình Quantization 4-bit (NF4) chuẩn cho QLoRA
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16
    )
    
    print(f"Đang tải mô hình {model_id} (4-bit)...")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto", # Tự động chia tải sang GPU nếu có
        trust_remote_code=True
    )
    
    # Áp dụng LoRA Adapter
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        # Target modules thường dùng cho các mô hình Transformer hiện đại
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "down_proj", "up_proj"]
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    
    return model, tokenizer