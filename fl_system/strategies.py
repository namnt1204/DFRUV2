import flwr as fl
from flwr.common import parameters_to_ndarrays, ndarrays_to_parameters
import numpy as np
import math

class DRFUv2Strategy(fl.server.strategy.Strategy):
    def __init__(self, initial_weights, mode="concurrent", lambda_base=1.0, gamma=1.5, tau=5.0):
        super().__init__()
        # Server giờ đây lưu giữ toàn bộ trọng số của mô hình để cộng dồn qua các vòng
        self.global_weights = initial_weights 
        self.mode = mode
        self.lambda_base = lambda_base
        self.gamma = gamma
        self.tau = tau

    def initialize_parameters(self, client_manager):
        return ndarrays_to_parameters(self.global_weights)

    def configure_fit(self, server_round, parameters, client_manager):
        """Hệ thống tự động điều hướng Client theo kịch bản bài test"""
        all_clients = client_manager.all() # Lấy danh sách toàn bộ clients

        if self.mode == "concurrent":
            # Chế độ đồng thời: Gọi TẤT CẢ các client tham gia trong 1 vòng duy nhất
            selected_clients = list(all_clients.values())
        elif self.mode == "sequential":
            # Chế độ liên tục: Vòng 1 gọi Client 0, Vòng 2 gọi Client 1,...
            target_cid = str(server_round - 1)
            selected_clients = [all_clients[target_cid]]
        else:
            raise ValueError("Chế độ unlearn_mode không hợp lệ!")

        fit_ins = fl.common.FitIns(parameters, {})
        return [(client, fit_ins) for client in selected_clients]

    def aggregate_fit(self, server_round, results, failures):
        if not results: return None, {}

        print(f"\n[SERVER - Vòng {server_round}] Tổng hợp Task Vectors từ {len(results)} clients...")
        first_delta_w = parameters_to_ndarrays(results[0][1].parameters)
        delta_agg = [np.zeros_like(layer) for layer in first_delta_w]

        # --- TIER 1: LOCAL DATA-RATIO SCALING ---
        for client_proxy, fit_res in results:
            delta_w_k = parameters_to_ndarrays(fit_res.parameters)
            r_k = fit_res.metrics["r_k"]

            lambda_k = self.lambda_base * math.tanh(self.gamma - r_k)
            print(f"  -> Client {client_proxy.cid}: r_k = {r_k:.4f} | lambda_k = {lambda_k:.4f}")

            for i in range(len(delta_agg)):
                delta_agg[i] += lambda_k * delta_w_k[i]

        # --- TIER 2: GLOBAL NORM CLIPPING ---
        l2_norm_sq = sum(np.sum(np.square(layer)) for layer in delta_agg)
        l2_norm = math.sqrt(l2_norm_sq)

        rho = min(1.0, self.tau / (l2_norm + 1e-8))
        print(f"[SERVER - Vòng {server_round}] L2-Norm: {l2_norm:.4f} | Hệ số hãm phanh rho: {rho:.4f}")

        delta_total = [rho * layer for layer in delta_agg]

        # CẬP NHẬT GLOBAL MODEL: w_global(t+1) = w_global(t) + Delta_total
        self.global_weights = [w + d for w, d in zip(self.global_weights, delta_total)]

        # Trả về Mô hình Global mới để chuẩn bị cho vòng Sequential tiếp theo
        return ndarrays_to_parameters(self.global_weights), {}

    def configure_evaluate(self, server_round, parameters, client_manager): return []
    def aggregate_evaluate(self, server_round, results, failures): return None, {}
    def evaluate(self, server_round, parameters): return None