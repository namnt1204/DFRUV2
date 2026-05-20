import torch
import torch.nn.functional as F

def compute_teacher_logits(l_ori, l_str, alpha):
    """
    Tính toán mục tiêu Teacher: Cô lập và bóp nghẹt thông tin nhạy cảm.
    Công thức: l_teacher = l_ori - alpha * ReLU(l_str - l_ori)
    """
    # Hàm ReLU đảm bảo chỉ trừng phạt những tokens mà model cường điệu tự tin hơn model gốc
    penalty = F.relu(l_str - l_ori)
    l_teacher = l_ori - alpha * penalty
    return l_teacher

def rkld_loss(student_logits, teacher_logits, temperature=1.0):
    """
    Reverse KL Divergence (RKLD): Ép Student phân phối bám sát Teacher.
    D_KL(Student || Teacher)
    """
    # Ép kiểu về float32 để tính toán loss ổn định, tránh lỗi NaN của bfloat16/float16
    student_logits = student_logits.to(torch.float32)
    teacher_logits = teacher_logits.to(torch.float32)
    
    # Biến đổi thành xác suất (P và Q)
    p_student = F.softmax(student_logits / temperature, dim=-1)
    log_p_student = F.log_softmax(student_logits / temperature, dim=-1)
    log_q_teacher = F.log_softmax(teacher_logits / temperature, dim=-1)
    
    # Công thức: Sum( P * (log(P) - log(Q)) )
    kl_divergence = torch.sum(p_student * (log_p_student - log_q_teacher), dim=-1)
    return kl_divergence.mean()