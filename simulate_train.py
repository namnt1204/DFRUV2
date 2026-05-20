import yaml
import torch
import flwr as fl
import os
import pickle
from transformers import AutoTokenizer
from models.llm_factory import get_model_and_tokenizer
from data.dataloaders import prepare_training_data
from fl_system.clients import FLTrainClient

# --- BỔ SUNG: Hàm callback giúp Server trích xuất và lưu trọng số vòng cuối ---
def get_save_global_weights_fn(model_stub, dataset_name, alpha, num_rounds):
    def evaluate(server_round: int, parameters: fl.common.NDArrays, config: dict):
        # Khi hệ thống đạt đến vòng huấn luyện cuối cùng
        if server_round == num_rounds:
            os.makedirs("models/checkpoints", exist_ok=True)
            model_save_path = f"models/checkpoints/{model_stub}_{dataset_name}_alpha{alpha}_global.pkl"
            
            # Lưu danh sách mảng numpy (trọng số LoRA toàn cục)
            with open(model_save_path, "wb") as f:
                pickle.dump(parameters, f)
            print(f"\n💾 [SERVER] Đã lưu trọng số Global Model thành công tại: {model_save_path}")
            
        return 0.0, {}  # Trả về giá trị trống bắt buộc của cấu trúc Flower
    return evaluate

def main():
    # 1. Đọc file cấu hình
    with open("configs/train_cfg.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Đang chạy trên thiết bị: {device}")

    # --- BỔ SUNG: Tự động trích xuất định danh duy nhất (Run ID) ---
    # Rút gọn tên mô hình (Ví dụ: "google/gemma-2-2b" -> "gemma-2-2b")
    model_stub = config["model_name"].split("/")[-1]
    alpha_val = config.get("dirichlet_alpha", 999)
    run_id = f"{model_stub}_{config['dataset_name']}_alpha{alpha_val}"
    print(f"🆔 Định danh lượt chạy hiện tại: {run_id}")

    # 2. Tải Tokenizer và Chuẩn bị dữ liệu (Hỗ trợ IID/Non-IID)
    print("Đang tải Tokenizer để chuẩn bị chia dữ liệu...")
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    client_loaders, client_texts_list = prepare_training_data(
        dataset_name=config["dataset_name"], 
        num_clients=config["num_clients"], 
        tokenizer=tokenizer, 
        batch_size=config["batch_size"],
        alpha=alpha_val
    )

    # 3. Định nghĩa hàm sinh Client cho Ray
    def client_fn(cid: str) -> fl.client.Client:
        client_id = int(cid)
        print(f"\n[Client {cid}] Đang tải kiến trúc mô hình...")
        model, _ = get_model_and_tokenizer(config["model_name"], config["lora_r"], config["lora_alpha"])

        return FLTrainClient(
            cid=cid,
            model=model,
            trainloader=client_loaders[client_id],
            epochs=config["epochs"],
            lr=float(config["learning_rate"]),
            device=device
        ).to_client()

    # --- CHỈNH SỬA: Tích hợp hàm lưu mô hình tự động vào Strategy ---
    eval_fn = get_save_global_weights_fn(model_stub, config["dataset_name"], alpha_val, config["num_rounds"])
    
    strategy = fl.server.strategy.FedAvg(
        fraction_fit=config["fraction_fit"], 
        min_fit_clients=int(config["num_clients"] * config["fraction_fit"]),
        min_available_clients=config["num_clients"],
        fraction_evaluate=0.0, 
        min_evaluate_clients=0,
        evaluate_fn=eval_fn # Tiêm hàm callback lưu mô hình vào đây
    )

    # 5. Cấu hình tài nguyên phần cứng
    client_resources = {
        "num_cpus": 2, 
        "num_gpus": 1.0 if torch.cuda.is_available() else 0.0
    }

    # 6. Bắt đầu mô phỏng
    print("\n🚀 Bắt đầu Federated Learning Simulation (Phase 1)...")
    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=config["num_clients"],
        config=fl.server.ServerConfig(num_rounds=config["num_rounds"]),
        strategy=strategy,
        client_resources=client_resources,
    )
    
    print("\n✅ Vòng lặp Federated Learning đã kết thúc thành công!")
    
    # --- CHỈNH SỬA: Lưu cấu trúc chia dữ liệu kèm theo Run ID biệt lập ---
    os.makedirs("data/raw", exist_ok=True)
    split_path = f"data/raw/client_data_split_{run_id}.pkl"
    with open(split_path, 'wb') as f:
        pickle.dump(client_texts_list, f)
    print(f"💾 Đã lưu cấu trúc dữ liệu tương ứng tại: {split_path}")

if __name__ == "__main__":
    main()