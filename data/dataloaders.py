import os
import torch
from torch.utils.data import DataLoader, Dataset
from datasets import load_from_disk
import numpy as np

class FLDataset(Dataset):
    def __init__(self, encodings):
        self.encodings = encodings

    def __getitem__(self, idx):
        return {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}

    def __len__(self):
        return len(self.encodings["input_ids"])

def fetch_dataset(dataset_name: str):
    """Load dữ liệu từ thư mục cục bộ (data/raw) và tiền xử lý thành text."""
    raw_dir = os.path.join("data", "raw", dataset_name)
    texts = []
    
    if not os.path.exists(raw_dir):
        raise FileNotFoundError(f"❌ Không tìm thấy dữ liệu tại {raw_dir}. Vui lòng chạy file download_data.py trước!")

    print(f"📂 Đang đọc dataset {dataset_name} từ ổ đĩa (Local)...")
    ds = load_from_disk(raw_dir)
    
    if dataset_name == "TOFU":
        train_ds = ds["train"]
        texts = [f"Question: {q}\nAnswer: {a}" for q, a in zip(train_ds["question"], train_ds["answer"])]
    elif dataset_name == "IMDB":
        train_ds = ds["train"]
        texts = [text for text in train_ds["text"]]
    elif dataset_name == "WMDP":
        test_ds = ds["test"] 
        for row in test_ds:
            q = row['question']
            choices = "\n".join([f"{i}. {c}" for i, c in enumerate(row['choices'])])
            ans = row['answer']
            texts.append(f"Question: {q}\nChoices:\n{choices}\nCorrect Answer Index: {ans}")
    elif dataset_name == "MUSE":
        target_ds = ds["forget"] 
        texts = [str(row['text']) for row in target_ds]
    else:
        raise ValueError("Dataset không được hỗ trợ!")
        
    return texts

def partition_dirichlet(texts, num_clients, alpha=1.0):
    """Chia dữ liệu theo phân phối Dirichlet để giả lập Non-IID."""
    if alpha <= 0:
        raise ValueError("Alpha phải lớn hơn 0.")
        
    num_buckets = 20 
    bucket_size = max(1, len(texts) // num_buckets)
    buckets = [texts[i*bucket_size : (i+1)*bucket_size] for i in range(num_buckets) if len(texts[i*bucket_size : (i+1)*bucket_size]) > 0]
    
    # Cập nhật lại num_buckets thực tế đề phòng list rỗng
    actual_buckets = len(buckets)
    proportions = np.random.dirichlet([alpha] * num_clients, size=actual_buckets)
    
    client_texts = [[] for _ in range(num_clients)]
    
    for bucket_idx, bucket_data in enumerate(buckets):
        prop = proportions[bucket_idx]
        num_samples = (prop * len(bucket_data)).astype(int)
        
        while sum(num_samples) < len(bucket_data):
            num_samples[np.random.randint(num_clients)] += 1
            
        start_idx = 0
        for client_idx in range(num_clients):
            end_idx = start_idx + num_samples[client_idx]
            client_texts[client_idx].extend(bucket_data[start_idx:end_idx])
            start_idx = end_idx

    return client_texts

# --- PHASE 1: DỮ LIỆU CHO FEDERATED TRAINING ---
def prepare_training_data(dataset_name, num_clients, tokenizer, batch_size, alpha):
    """Chuẩn bị dữ liệu cho quá trình huấn luyện FL ban đầu (Phase 1)."""
    texts = fetch_dataset(dataset_name)
    texts = [t for t in texts if len(t.strip()) > 10]
    np.random.shuffle(texts)
    
    if alpha > 100:
        print("📊 Đang chia dữ liệu IID (Đồng nhất)...")
        chunks = np.array_split(texts, num_clients)
        client_texts_list = [chunk.tolist() for chunk in chunks]
    else:
        print(f"📊 Đang chia dữ liệu Non-IID bằng Dirichlet (alpha={alpha})...")
        client_texts_list = partition_dirichlet(texts, num_clients, alpha)
        
    def create_loader(text_list):
        if len(text_list) == 0:
            return None
        encodings = tokenizer(text_list, truncation=True, padding="max_length", max_length=256)
        return DataLoader(FLDataset(encodings), batch_size=batch_size, shuffle=True)

    client_loaders = []
    for cid in range(num_clients):
        client_loaders.append(create_loader(client_texts_list[cid]))
        
    return client_loaders, client_texts_list

# --- PHASE 2: DỮ LIỆU CHO FEDERATED UNLEARNING ---
def prepare_unlearning_data(client_texts, tokenizer, batch_size, forget_fraction):
    """Chuẩn bị dữ liệu Unlearning (Phase 2) cho MỘT client cụ thể."""
    print(f"✂️ Đang chia Forget/Retain Set (Forget Fraction={forget_fraction*100}%)...")
    
    np.random.shuffle(client_texts)
    split_idx = int(len(client_texts) * forget_fraction)
    
    forget_texts = client_texts[:split_idx]
    retain_texts = client_texts[split_idx:]
    
    def create_loader(text_list):
        if len(text_list) == 0:
            return None
        encodings = tokenizer(text_list, truncation=True, padding="max_length", max_length=256)
        return DataLoader(FLDataset(encodings), batch_size=batch_size, shuffle=True)

    forget_loader = create_loader(forget_texts)
    retain_loader = create_loader(retain_texts)
    
    return forget_loader, retain_loader