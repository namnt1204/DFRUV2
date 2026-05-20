import yaml
import torch
import pickle
import flwr as fl
from transformers import AutoTokenizer
from peft import get_peft_model_state_dict

from data.dataloaders import prepare_unlearning_data
from models.llm_factory import get_model_and_tokenizer
from fl_system.clients import DRFUClient
from fl_system.strategies import DRFUv2Strategy

def main():
    with open("configs/unlearn_cfg.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    with open("configs/train_cfg.yaml", "r", encoding="utf-8") as f_train:
        train_config = yaml.safe_load(f_train)
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mode = config["unlearn_mode"]
    print(f"🚀 BẮT ĐẦU PHASE 2: FEDERATED UNLEARNING | Chế độ: {mode.upper()}")

    # 1. Đọc lại lịch sử chia dữ liệu từ Phase 1
    with open("data/raw/client_data_split.pkl", 'rb') as f:
        client_texts_list = pickle.load(f)

    # 2. Xác định số lượng Client tham gia và số vòng lặp
    target_client_count = config["concurrent_k"] if mode == "concurrent" else config["sequential_rounds"]
    num_sim_rounds = 1 if mode == "concurrent" else config["sequential_rounds"]

    # 3. Tải Tokenizer và chuẩn bị Dữ liệu (Duyệt qua K hoặc R clients)
    tokenizer = AutoTokenizer.from_pretrained(train_config["model_name"], trust_remote_code=True)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token

    forget_loaders = {}
    retain_loaders = {}
    
    print(f"\n📦 Đang chuẩn bị dữ liệu Forget/Retain cho {target_client_count} clients...")
    for cid in range(target_client_count):
        f_loader, r_loader = prepare_unlearning_data(
            client_texts=client_texts_list[cid], tokenizer=tokenizer, 
            batch_size=config["batch_size"], forget_fraction=config["forget_fraction"]
        )
        forget_loaders[str(cid)] = f_loader
        retain_loaders[str(cid)] = r_loader

    # 4. Tải Mô hình Global (từ Phase 1)
    print("\nĐang tải kiến trúc mô hình (Base + LoRA)...")
    model, _ = get_model_and_tokenizer(train_config["model_name"], train_config["lora_r"], train_config["lora_alpha"])
    peft_state_dict = get_peft_model_state_dict(model)
    w_global_list = [val.cpu().to(torch.float32).numpy() for _, val in peft_state_dict.items()]

    # 5. Hàm sinh Client cho Ray: Trỏ đúng Dataloader theo ID
    def client_fn(cid: str) -> fl.client.Client:
        return DRFUClient(
            cid=cid, model=model, 
            forget_loader=forget_loaders[cid], retain_loader=retain_loaders[cid],
            config=config, device=device
        ).to_client()

    # 6. Thiết lập DRFUv2 Server (Truyền w_global và chế độ vào Server)
    strategy = DRFUv2Strategy(
        initial_weights=w_global_list,
        mode=mode,
        lambda_base=config.get("lambda_base", 1.0),
        gamma=config.get("gamma", 1.5),
        tau=config.get("tau", 5.0)
    )

    # 7. Khởi chạy Mô phỏng
    client_resources = {"num_cpus": 2, "num_gpus": 1.0 if torch.cuda.is_available() else 0.0}
    
    print("\n🚀 Kích hoạt quá trình Unlearning...")
    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=target_client_count, # Đăng ký đủ số lượng Client
        config=fl.server.ServerConfig(num_rounds=num_sim_rounds),
        strategy=strategy,
        client_resources=client_resources
    )
    
    print(f"\n✅ Bài test {mode.upper()} đã hoàn thành xuất sắc!")

if __name__ == "__main__":
    main()