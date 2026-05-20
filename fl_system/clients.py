import flwr as fl
import torch
from collections import OrderedDict
from peft import get_peft_model_state_dict, set_peft_model_state_dict # Import thêm 2 hàm này
import gc
import copy
from utils.losses import compute_teacher_logits, rkld_loss

class FLTrainClient(fl.client.NumPyClient):
    def __init__(self, cid, model, trainloader, epochs, lr, device):
        self.cid = cid
        self.model = model
        self.trainloader = trainloader
        self.epochs = epochs
        self.lr = lr
        self.device = device

    def get_parameters(self, config):
        """Chỉ trích xuất các trọng số LoRA (trainable) gửi lên Server."""
        peft_state_dict = get_peft_model_state_dict(self.model)
        return [val.cpu().to(torch.float32).numpy() for _, val in peft_state_dict.items()]

    def set_parameters(self, parameters):
        """Cập nhật trọng số LoRA từ Server xuống Client."""
        # 1. Lấy bộ từ điển trạng thái riêng của PEFT
        peft_state_dict = get_peft_model_state_dict(self.model)
        
        # 2. Ghép cặp key của PEFT với value từ Server gửi xuống
        params_dict = zip(peft_state_dict.keys(), parameters)
        
        # 3. Khôi phục tensor và tự động nhận diện dtype từ chính peft_state_dict
        state_dict = OrderedDict({
            k: torch.tensor(v, dtype=peft_state_dict[k].dtype) 
            for k, v in params_dict
        })
        
        # 4. Tiêm trọng số an toàn
        set_peft_model_state_dict(self.model, state_dict)

    def fit(self, parameters, config):
        """Quá trình Local Training (Phase 1)."""
        self.set_parameters(parameters)
        self.model.to(self.device)
        self.model.train()
        
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr)
        
        print(f"\n[Client {self.cid}] Bắt đầu huấn luyện...")
        for epoch in range(self.epochs):
            total_loss = 0.0
            for batch in self.trainloader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = input_ids.clone()
                
                optimizer.zero_grad()
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                
                # Ép Python và CUDA giải phóng bộ nhớ NGAY LẬP TỨC sau mỗi batch
                del input_ids, attention_mask, labels, outputs, loss
                torch.cuda.empty_cache()
                
        avg_loss = total_loss / len(self.trainloader)
        print(f"[Client {self.cid}] Epoch {self.epochs} hoàn tất. Loss: {avg_loss:.4f}")
        
        # Dọn dẹp sạch sẽ toàn cục trước khi trả tài nguyên về cho Ray
        gc.collect()
        torch.cuda.empty_cache()
        
        return self.get_parameters(config={}), len(self.trainloader.dataset), {"loss": avg_loss}

class DRFUClient(fl.client.NumPyClient):
    def __init__(self, cid, model, forget_loader, retain_loader, config, device):
        self.cid = cid
        self.model = model
        self.forget_loader = forget_loader
        self.retain_loader = retain_loader
        self.device = device
        
        self.lr = config.get("unlearn_lr", 5e-5)
        self.alpha = config.get("alpha", 1.0)
        self.beta = config.get("beta", 1.0)
        self.e_str = config.get("e_str", 1)
        self.e_unl = config.get("e_unl", 1)

    def fit(self, parameters, config):
        """Thực thi Phase 1: Local Client Execution của DRFU-v2"""
        # 1. Nhận w_global từ Server và lưu trữ trạng thái
        # (Ở Phase 2, parameters truyền vào chính là w_global)
        peft_state_dict_keys = get_peft_model_state_dict(self.model).keys()
        params_dict = zip(peft_state_dict_keys, parameters)
        w_global_dict = OrderedDict({k: torch.tensor(v, dtype=self.model.state_dict()[k].dtype) for k, v in params_dict})
        
        # Sao chép w_global để tạo Teacher (theta_str) và Student (theta_stu)
        theta_str_dict = copy.deepcopy(w_global_dict)
        theta_stu_dict = copy.deepcopy(w_global_dict)

        # ----------------------------------------------------
        # BƯỚC 1: Tìm Strengthened Model (theta_str) trên Forget Set
        # ----------------------------------------------------
        print(f"\n[Client {self.cid}] Bắt đầu tìm Strengthened Model...")
        set_peft_model_state_dict(self.model, theta_str_dict)
        self.model.train()
        optimizer_str = torch.optim.AdamW(self.model.parameters(), lr=self.lr)
        
        for epoch in range(self.e_str):
            for batch in self.forget_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = input_ids.clone()
                
                optimizer_str.zero_grad()
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                outputs.loss.backward()
                optimizer_str.step()
                
                del input_ids, attention_mask, labels, outputs
                torch.cuda.empty_cache()
                
        # Lưu lại trọng số của Strengthened Model
        theta_str_dict = copy.deepcopy(get_peft_model_state_dict(self.model))

        # ----------------------------------------------------
        # BƯỚC 2: Tối ưu Student Model bằng RKLD
        # ----------------------------------------------------
        print(f"[Client {self.cid}] Bắt đầu tối ưu Student Model...")
        set_peft_model_state_dict(self.model, theta_stu_dict) # Reset về global để train
        optimizer_stu = torch.optim.AdamW(self.model.parameters(), lr=self.lr)
        
        # Để an toàn VRAM, ta lấy iter của Retain Set
        retain_iter = iter(self.retain_loader) if self.retain_loader else None

        for epoch in range(self.e_unl):
            for batch_f in self.forget_loader:
                # Chuẩn bị dữ liệu Forget
                input_ids_f = batch_f['input_ids'].to(self.device)
                mask_f = batch_f['attention_mask'].to(self.device)
                
                # --- Lấy l_ori (từ w_global) ---
                set_peft_model_state_dict(self.model, w_global_dict)
                with torch.no_grad():
                    l_ori = self.model(input_ids=input_ids_f, attention_mask=mask_f).logits
                
                # --- Lấy l_str (từ theta_str) ---
                set_peft_model_state_dict(self.model, theta_str_dict)
                with torch.no_grad():
                    l_str = self.model(input_ids=input_ids_f, attention_mask=mask_f).logits
                
                # Tính l_teacher (Không cần gradient)
                l_teacher = compute_teacher_logits(l_ori, l_str, self.alpha)
                
                # --- Train theta_stu ---
                set_peft_model_state_dict(self.model, theta_stu_dict)
                optimizer_stu.zero_grad()
                
                l_stu = self.model(input_ids=input_ids_f, attention_mask=mask_f).logits
                loss_rkld = rkld_loss(l_stu, l_teacher)
                loss_local = loss_rkld
                
                # Tính thêm Cross Entropy trên Retain Set (Nếu có)
                if retain_iter:
                    try:
                        batch_r = next(retain_iter)
                    except StopIteration:
                        retain_iter = iter(self.retain_loader)
                        batch_r = next(retain_iter)
                        
                    input_ids_r = batch_r['input_ids'].to(self.device)
                    mask_r = batch_r['attention_mask'].to(self.device)
                    labels_r = input_ids_r.clone()
                    
                    out_r = self.model(input_ids=input_ids_r, attention_mask=mask_r, labels=labels_r)
                    loss_ce = out_r.loss
                    loss_local = loss_local + self.beta * loss_ce
                    
                loss_local.backward()
                optimizer_stu.step()
                theta_stu_dict = get_peft_model_state_dict(self.model) # Cập nhật RAM
                
                torch.cuda.empty_cache()

        # ----------------------------------------------------
        # BƯỚC 3: Tính Task Vector (Delta w_k) và r_k
        # ----------------------------------------------------
        delta_w_k = []
        for key in w_global_dict.keys():
            diff = theta_stu_dict[key].cpu() - w_global_dict[key].cpu()
            delta_w_k.append(diff.to(torch.float32).numpy())
            
        len_f = len(self.forget_loader.dataset)
        len_r = len(self.retain_loader.dataset) if self.retain_loader else 0
        r_k = len_f / (len_f + len_r + 1e-8) # Tránh chia cho 0
        
        print(f"[Client {self.cid}] Hoàn tất. Task Vector tạo thành công! r_k = {r_k:.4f}")
        
        import gc; gc.collect(); torch.cuda.empty_cache()
        
        # Gửi Delta w_k lên Server. Thông số r_k được nhét vào tham số metrics
        return delta_w_k, len_f, {"r_k": r_k}