import torch
import torch.nn as nn
from typing import Dict, List, Tuple
import logging
from collections import defaultdict
import os 
import numpy as np
import matplotlib as plt
import seaborn as sns


class HutchinsonDiagonalEstimator:
    """Hutchinson对角估计器类"""
    
    def __init__(self, num_samples=50, enable_logging=False):
        self.num_samples = num_samples
        self.enable_logging = enable_logging
        self.logger = logging.getLogger(__name__) if enable_logging else None
        
    def compute_hvp(self, loss, params, vectors):
        """计算Hessian向量积"""
        # 计算一阶梯度
        grads = torch.autograd.grad(
            loss, params, create_graph=True, retain_graph=True, allow_unused=True
        )
        
        # 过滤掉None梯度
        valid_grads = []
        valid_vectors = []
        valid_params = []
        
        for grad, vector, param in zip(grads, vectors, params):
            if grad is not None:
                valid_grads.append(grad)
                valid_vectors.append(vector)
                valid_params.append(param)
        
        if not valid_grads:
            return [torch.zeros_like(v) for v in vectors]
        
        # 计算梯度与向量的内积
        grad_vector_product = sum(
            torch.sum(g * v) for g, v in zip(valid_grads, valid_vectors)
        )
        
        # 计算HVP
        hvp = torch.autograd.grad(
            grad_vector_product, valid_params, retain_graph=True, allow_unused=True
        )
        
        # 重建完整的HVP列表，对于没有梯度的参数返回零向量
        full_hvp = []
        hvp_idx = 0
        for grad, vector in zip(grads, vectors):
            if grad is not None:
                full_hvp.append(hvp[hvp_idx])
                hvp_idx += 1
            else:
                full_hvp.append(torch.zeros_like(vector))
        
        return full_hvp
    
    def estimate_model_diagonal_by_layers(self, loss, model, target_layer_types=None):
        """按层估计整个模型的Hessian对角元素"""
        if target_layer_types is None:
            # 默认监控这些关键层类型
            target_layer_types = [
                nn.Linear, nn.Conv1d, nn.Conv2d, nn.Embedding,
                # 添加Transformer特有的层
                "SelfAttention", "MLP", "LayerNorm"
            ]
        
        layer_diagnostics = {}
        
        for name, module in model.named_modules():
            # 检查是否是目标层类型
            should_monitor = False
            
            if isinstance(module, tuple(t for t in target_layer_types if isinstance(t, type))):
                should_monitor = True
            
            # 检查字符串匹配的层类型（用于Transformer特有层）
            for layer_type in target_layer_types:
                if isinstance(layer_type, str) and layer_type.lower() in type(module).__name__.lower():
                    should_monitor = True
                    break
            
            if should_monitor and len(list(module.parameters())) > 0:
                layer_params = [p for p in module.parameters() if p.requires_grad]
                
                if layer_params:
                    if self.logger:
                        self.logger.info(f"Computing Hessian diagonal for layer: {name}")
                    
                    layer_diag = self.estimate_layer_diagonal(loss, layer_params, name)
                    layer_diagnostics.update(layer_diag)
        
        return layer_diagnostics
    
    def compute_diagonal_statistics(self, diagonal_dict):
        """计算对角元素的统计信息"""
        stats = {}
        
        for layer_name, diag_tensor in diagonal_dict.items():
            if diag_tensor.numel() > 0:
                stats[f"{layer_name}_mean"] = diag_tensor.mean().item()
                stats[f"{layer_name}_std"] = diag_tensor.std().item()
                stats[f"{layer_name}_max"] = diag_tensor.max().item()
                stats[f"{layer_name}_min"] = diag_tensor.min().item()
                stats[f"{layer_name}_norm"] = diag_tensor.norm().item()
                
                # 计算正负元素比例
                positive_ratio = (diag_tensor > 0).float().mean().item()
                stats[f"{layer_name}_positive_ratio"] = positive_ratio
        
        return stats
    
def save_and_visualize_hessian_diagonals(
    layer_estimates: dict, 
    output_dir: str, 
    step: int,
    max_vis_dim: int = 256 # 限制可视化的维度以防图片过大
):
    """保存 Hessian 对角线数据并生成可视化热力图"""
    for layer_name, diagonal in layer_estimates.items():
        # 创建每层的文件夹
        layer_dir = os.path.join(output_dir, layer_name.replace('.', '_'))
        os.makedirs(layer_dir, exist_ok=True)
        
        # 1. 保存原始数据 (Numpy array)
        data_path = os.path.join(layer_dir, f"step_{step}.npy")
        np.save(data_path, diagonal)
        
        # 2. 生成并保存可视化热力图
        try:
            vis_path = os.path.join(layer_dir, f"step_{step}.jpg")
            
            # 为了可视化, 将一维向量重塑为二维矩阵
            diag_len = len(diagonal)
            vis_len = min(diag_len, max_vis_dim * max_vis_dim)
            
            # 截取一部分进行可视化
            vis_diagonal = diagonal[:vis_len]
            
            side = int(np.sqrt(vis_len))
            matrix_dim = side * side
            
            # 如果截断后长度不足以形成方阵, 补零
            vis_matrix = np.pad(
                vis_diagonal[:matrix_dim], 
                (0, matrix_dim - len(vis_diagonal[:matrix_dim])), 
                'constant'
            ).reshape(side, side)

            plt.figure(figsize=(10, 8))
            sns.heatmap(vis_matrix, cmap="viridis")
            plt.title(f"Hessian Diagonal of '{layer_name}' at Step {step}\n(Visualizing first {matrix_dim}/{diag_len} elements)")
            plt.xlabel("Dimension 1")
            plt.ylabel("Dimension 2")
            plt.tight_layout()
            plt.savefig(vis_path)
            plt.close()
        except Exception as e:
            print(f"Failed to visualize Hessian for layer {layer_name} at step {step}: {e}")
