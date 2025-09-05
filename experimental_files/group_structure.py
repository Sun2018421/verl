"""
Qwen2.5-0.5B-Instruct 模型组件结构分析器
按照具体组件类型（Q/K/V矩阵等）来统计和分析模型结构
"""

from transformers import AutoModel, AutoConfig
import torch
from collections import defaultdict
import re

def analyze_qwen_components():
    """详细分析 Qwen2.5 模型的各个组件"""
    
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    
    print("正在加载 Qwen2.5-0.5B-Instruct 模型...")
    config = AutoConfig.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, torch_dtype=torch.float16)
    
    # 组件统计字典
    component_stats = {
        'q_proj': [],      # Query 投影矩阵
        'k_proj': [],      # Key 投影矩阵  
        'v_proj': [],      # Value 投影矩阵
        'o_proj': [],      # Output 投影矩阵
        'gate_proj': [],   # Gate 投影矩阵 (MLP)
        'up_proj': [],     # Up 投影矩阵 (MLP)
        'down_proj': [],   # Down 投影矩阵 (MLP)
        'input_layernorm': [],    # 输入层归一化
        'post_attention_layernorm': [],  # 注意力后层归一化
        'embed_tokens': [],       # 词嵌入
        'norm': [],              # 最终归一化
        'rotary_emb': [],        # 旋转位置编码
    }
    
    # 遍历所有模块
    for name, module in model.named_modules():
        module_type = type(module).__name__
        
        # 识别不同的组件类型
        if 'q_proj' in name:
            component_stats['q_proj'].append((name, module))
        elif 'k_proj' in name:
            component_stats['k_proj'].append((name, module))
        elif 'v_proj' in name:
            component_stats['v_proj'].append((name, module))
        elif 'o_proj' in name:
            component_stats['o_proj'].append((name, module))
        elif 'gate_proj' in name:
            component_stats['gate_proj'].append((name, module))
        elif 'up_proj' in name:
            component_stats['up_proj'].append((name, module))
        elif 'down_proj' in name:
            component_stats['down_proj'].append((name, module))
        elif 'input_layernorm' in name:
            component_stats['input_layernorm'].append((name, module))
        elif 'post_attention_layernorm' in name:
            component_stats['post_attention_layernorm'].append((name, module))
        elif 'embed_tokens' in name:
            component_stats['embed_tokens'].append((name, module))
        elif name.endswith('.norm'):
            component_stats['norm'].append((name, module))
        elif 'rotary_emb' in name:
            component_stats['rotary_emb'].append((name, module))
    
    return component_stats, config

def print_component_analysis():
    """打印详细的组件分析"""
    
    component_stats, config = analyze_qwen_components()
    
    print("=" * 80)
    print("Qwen2.5-0.5B-Instruct 模型组件详细分析")
    print("=" * 80)
    
    # 基本配置信息
    print(f"\n🔧 基本配置:")
    print(f"   • 总层数: {config.num_hidden_layers}")
    print(f"   • 注意力头数: {config.num_attention_heads}")
    print(f"   • 隐藏维度: {config.hidden_size}")
    print(f"   • 中间层维度: {config.intermediate_size}")
    print(f"   • 词汇表大小: {config.vocab_size:,}")
    
    # 组件统计
    print(f"\n📊 组件统计概览:")
    
    # 注意力相关组件
    print(f"\n🎯 注意力机制组件:")
    q_count = len(component_stats['q_proj'])
    k_count = len(component_stats['k_proj'])
    v_count = len(component_stats['v_proj'])
    o_count = len(component_stats['o_proj'])
    
    print(f"   • Query (Q) 矩阵: {q_count} 个")
    print(f"   • Key (K) 矩阵: {k_count} 个")
    print(f"   • Value (V) 矩阵: {v_count} 个")
    print(f"   • Output (O) 矩阵: {o_count} 个")
    
    # MLP 相关组件
    print(f"\n🧠 前馈网络 (MLP) 组件:")
    gate_count = len(component_stats['gate_proj'])
    up_count = len(component_stats['up_proj'])
    down_count = len(component_stats['down_proj'])
    
    print(f"   • Gate 投影矩阵: {gate_count} 个")
    print(f"   • Up 投影矩阵: {up_count} 个")
    print(f"   • Down 投影矩阵: {down_count} 个")
    
    # 归一化组件
    print(f"\n📐 归一化组件:")
    input_norm_count = len(component_stats['input_layernorm'])
    post_attn_norm_count = len(component_stats['post_attention_layernorm'])
    final_norm_count = len(component_stats['norm'])
    
    print(f"   • 输入层归一化: {input_norm_count} 个")
    print(f"   • 注意力后归一化: {post_attn_norm_count} 个")
    print(f"   • 最终归一化: {final_norm_count} 个")
    
    # 嵌入和位置编码
    print(f"\n📝 嵌入和位置编码:")
    embed_count = len(component_stats['embed_tokens'])
    rotary_count = len(component_stats['rotary_emb'])
    
    print(f"   • 词嵌入层: {embed_count} 个")
    print(f"   • 旋转位置编码: {rotary_count} 个")

def analyze_attention_details():
    """详细分析注意力机制的结构"""
    
    component_stats, config = analyze_qwen_components()
    
    print(f"\n" + "=" * 60)
    print("🎯 注意力机制详细分析")
    print("=" * 60)
    
    # 分析每层的注意力组件
    layer_attention = defaultdict(dict)
    
    for comp_type in ['q_proj', 'k_proj', 'v_proj', 'o_proj']:
        for name, module in component_stats[comp_type]:
            # 提取层号
            match = re.search(r'layers\.(\d+)\.', name)
            if match:
                layer_num = int(match.group(1))
                
                # 获取矩阵维度和参数数量
                if hasattr(module, 'weight'):
                    weight_shape = module.weight.shape
                    param_count = module.weight.numel()
                    if hasattr(module, 'bias') and module.bias is not None:
                        param_count += module.bias.numel()
                else:
                    weight_shape = "未知"
                    param_count = 0
                
                layer_attention[layer_num][comp_type] = {
                    'shape': weight_shape,
                    'params': param_count,
                    'name': name
                }
    
    # 打印每层的注意力结构
    for layer_num in sorted(layer_attention.keys()):
        print(f"\n📍 第 {layer_num} 层 Transformer Block:")
        layer_data = layer_attention[layer_num]
        
        for comp_type in ['q_proj', 'k_proj', 'v_proj', 'o_proj']:
            if comp_type in layer_data:
                info = layer_data[comp_type]
                comp_name = {
                    'q_proj': 'Query (Q)',
                    'k_proj': 'Key (K)', 
                    'v_proj': 'Value (V)',
                    'o_proj': 'Output (O)'
                }[comp_type]
                
                print(f"   • {comp_name:<12}: 形状{info['shape']} | 参数{info['params']:,}")
    
    # 总结注意力机制
    print(f"\n📈 注意力机制总结:")
    print(f"   • 每层有 {config.num_attention_heads} 个注意力头")
    print(f"   • 每个头的维度: {config.hidden_size // config.num_attention_heads}")
    print(f"   • 总共 {config.num_hidden_layers} 层 × 4 种矩阵 = {config.num_hidden_layers * 4} 个注意力相关矩阵")

def analyze_mlp_details():
    """详细分析MLP (前馈网络) 的结构"""
    
    component_stats, config = analyze_qwen_components()
    
    print(f"\n" + "=" * 60)
    print("🧠 前馈网络 (MLP) 详细分析")
    print("=" * 60)
    
    # 分析每层的MLP组件
    layer_mlp = defaultdict(dict)
    
    for comp_type in ['gate_proj', 'up_proj', 'down_proj']:
        for name, module in component_stats[comp_type]:
            # 提取层号
            match = re.search(r'layers\.(\d+)\.', name)
            if match:
                layer_num = int(match.group(1))
                
                # 获取矩阵维度和参数数量
                if hasattr(module, 'weight'):
                    weight_shape = module.weight.shape
                    param_count = module.weight.numel()
                    if hasattr(module, 'bias') and module.bias is not None:
                        param_count += module.bias.numel()
                else:
                    weight_shape = "未知"
                    param_count = 0
                
                layer_mlp[layer_num][comp_type] = {
                    'shape': weight_shape,
                    'params': param_count,
                    'name': name
                }
    
    # 打印每层的MLP结构
    for layer_num in sorted(layer_mlp.keys()):
        print(f"\n📍 第 {layer_num} 层 MLP:")
        layer_data = layer_mlp[layer_num]
        
        for comp_type in ['gate_proj', 'up_proj', 'down_proj']:
            if comp_type in layer_data:
                info = layer_data[comp_type]
                comp_name = {
                    'gate_proj': 'Gate 投影',
                    'up_proj': 'Up 投影',
                    'down_proj': 'Down 投影'
                }[comp_type]
                
                print(f"   • {comp_name:<12}: 形状{info['shape']} | 参数{info['params']:,}")
    
    # MLP 总结
    print(f"\n📈 MLP 总结:")
    print(f"   • 中间层维度: {config.intermediate_size}")
    print(f"   • 每层有 3 个投影矩阵 (Gate, Up, Down)")
    print(f"   • 总共 {config.num_hidden_layers} 层 × 3 种矩阵 = {config.num_hidden_layers * 3} 个MLP矩阵")

def get_complete_component_summary():
    """获取完整的组件摘要"""
    
    component_stats, config = analyze_qwen_components()
    
    print(f"\n" + "=" * 80)
    print("📋 Qwen2.5-0.5B-Instruct 完整组件清单")
    print("=" * 80)
    
    # 计算总参数
    total_params = sum(p.numel() for p in AutoModel.from_pretrained(model_name, torch_dtype=torch.float16).parameters())
    
    print(f"\n🔢 总体统计:")
    print(f"   • 模型总参数: {total_params:,}")
    print(f"   • Transformer 层数: {config.num_hidden_layers}")
    print(f"   • 注意力头数: {config.num_attention_heads}")
    
    # 详细组件统计
    components_summary = {
        "🎯 注意力矩阵": {
            "Q (Query) 矩阵": len(component_stats['q_proj']),
            "K (Key) 矩阵": len(component_stats['k_proj']),
            "V (Value) 矩阵": len(component_stats['v_proj']),
            "O (Output) 矩阵": len(component_stats['o_proj']),
        },
        "🧠 MLP 投影矩阵": {
            "Gate 投影矩阵": len(component_stats['gate_proj']),
            "Up 投影矩阵": len(component_stats['up_proj']),
            "Down 投影矩阵": len(component_stats['down_proj']),
        },
        "📐 归一化层": {
            "输入层归一化": len(component_stats['input_layernorm']),
            "注意力后归一化": len(component_stats['post_attention_layernorm']),
            "最终归一化": len(component_stats['norm']),
        },
        "📝 嵌入和编码": {
            "词嵌入层": len(component_stats['embed_tokens']),
            "旋转位置编码": len(component_stats['rotary_emb']),
        }
    }
    
    # 打印详细统计
    for category, items in components_summary.items():
        print(f"\n{category}:")
        for item_name, count in items.items():
            print(f"   • {item_name:<20}: {count:>3} 个")
    
    # 计算各类组件的参数占比
    print(f"\n💾 参数分布分析:")
    
    # 按组件类型统计参数
    param_by_type = defaultdict(int)
    
    for name, param in model.named_parameters():
        param_count = param.numel()
        
        if any(comp in name for comp in ['q_proj', 'k_proj', 'v_proj', 'o_proj']):
            param_by_type['注意力矩阵'] += param_count
        elif any(comp in name for comp in ['gate_proj', 'up_proj', 'down_proj']):
            param_by_type['MLP矩阵'] += param_count
        elif 'layernorm' in name or 'norm' in name:
            param_by_type['归一化层'] += param_count
        elif 'embed_tokens' in name:
            param_by_type['词嵌入'] += param_count
        else:
            param_by_type['其他'] += param_count
    
    for comp_type, param_count in sorted(param_by_type.items(), 
                                       key=lambda x: x[1], reverse=True):
        percentage = (param_count / total_params) * 100
        print(f"   • {comp_type:<12}: {param_count:>12,} 参数 ({percentage:>5.1f}%)")

def analyze_layer_by_layer():
    """逐层分析每个 Transformer 层的结构"""
    
    component_stats, config = analyze_qwen_components()
    
    print(f"\n" + "=" * 80)
    print("🔍 逐层结构分析")
    print("=" * 80)
    
    # 按层组织数据
    layers_data = defaultdict(dict)
    
    # 收集每层的组件
    all_components = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 
                     'gate_proj', 'up_proj', 'down_proj',
                     'input_layernorm', 'post_attention_layernorm']
    
    for comp_type in all_components:
        for name, module in component_stats[comp_type]:
            match = re.search(r'layers\.(\d+)\.', name)
            if match:
                layer_num = int(match.group(1))
                
                # 计算参数
                param_count = 0
                shape_info = "N/A"
                if hasattr(module, 'weight'):
                    param_count = module.weight.numel()
                    shape_info = str(tuple(module.weight.shape))
                    if hasattr(module, 'bias') and module.bias is not None:
                        param_count += module.bias.numel()
                
                layers_data[layer_num][comp_type] = {
                    'params': param_count,
                    'shape': shape_info
                }
    
    # 打印每层详情
    for layer_num in sorted(layers_data.keys()):
        print(f"\n📍 Transformer Layer {layer_num}:")
        layer_data = layers_data[layer_num]
        
        # 注意力部分
        print(f"   🎯 Self-Attention:")
        for comp in ['q_proj', 'k_proj', 'v_proj', 'o_proj']:
            if comp in layer_data:
                info = layer_data[comp]
                comp_name = {'q_proj': 'Q', 'k_proj': 'K', 'v_proj': 'V', 'o_proj': 'O'}[comp]
                print(f"      • {comp_name} 矩阵: {info['shape']} | {info['params']:,} 参数")
        
        # MLP部分
        print(f"   🧠 MLP:")
        for comp in ['gate_proj', 'up_proj', 'down_proj']:
            if comp in layer_data:
                info = layer_data[comp]
                comp_name = {'gate_proj': 'Gate', 'up_proj': 'Up', 'down_proj': 'Down'}[comp]
                print(f"      • {comp_name} 投影: {info['shape']} | {info['params']:,} 参数")
        
        # 归一化
        print(f"   📐 归一化:")
        for comp in ['input_layernorm', 'post_attention_layernorm']:
            if comp in layer_data:
                info = layer_data[comp]
                comp_name = {'input_layernorm': '输入归一化', 'post_attention_layernorm': '注意力后归一化'}[comp]
                print(f"      • {comp_name}: {info['params']:,} 参数")

def create_architecture_diagram():
    """创建模型架构示意图"""
    
    _, config = analyze_qwen_components()
    
    print(f"\n" + "=" * 80)
    print("🏗️ Qwen2.5-0.5B-Instruct 架构示意图")
    print("=" * 80)
    
    print(f"""
    输入序列 (input_ids)
           ↓
    ┌─────────────────────────────────────┐
    │        词嵌入层 (Embeddings)          │  
    │     vocab_size: {config.vocab_size:,}        │
    │     hidden_size: {config.hidden_size}               │
    └─────────────────────────────────────┘
           ↓
    ┌─────────────────────────────────────┐ 
    │     旋转位置编码 (RoPE)               │
    └─────────────────────────────────────┘
           ↓
    """)
    
    # 重复的 Transformer 层
    for i in range(min(3, config.num_hidden_layers)):  # 只显示前3层作为示例
        print(f"""    ┌─────────────────────────────────────┐
    │         Transformer Layer {i}         │
    │  ┌─────────────────────────────────┐  │
    │  │        输入层归一化              │  │
    │  └─────────────────────────────────┘  │
    │               ↓                       │
    │  ┌─────────────────────────────────┐  │
    │  │      多头自注意力机制            │  │
    │  │  • Q矩阵: ({config.hidden_size}, {config.hidden_size})           │  │
    │  │  • K矩阵: ({config.hidden_size}, {config.hidden_size})           │  │  
    │  │  • V矩阵: ({config.hidden_size}, {config.hidden_size})           │  │
    │  │  • O矩阵: ({config.hidden_size}, {config.hidden_size})           │  │
    │  │  • 注意力头数: {config.num_attention_heads}              │  │
    │  └─────────────────────────────────┘  │
    │               ↓                       │
    │  ┌─────────────────────────────────┐  │
    │  │       注意力后层归一化           │  │
    │  └─────────────────────────────────┘  │
    │               ↓                       │
    │  ┌─────────────────────────────────┐  │
    │  │           MLP 网络              │  │
    │  │  • Gate: ({config.hidden_size}, {config.intermediate_size})      │  │
    │  │  • Up:   ({config.hidden_size}, {config.intermediate_size})      │  │
    │  │  • Down: ({config.intermediate_size}, {config.hidden_size})      │  │
    │  └─────────────────────────────────┘  │
    └─────────────────────────────────────┘
           ↓""")
    
    if config.num_hidden_layers > 3:
        print(f"       ... (重复 {config.num_hidden_layers - 3} 层)")
        print("           ↓")
    
    print(f"""    ┌─────────────────────────────────────┐
    │          最终层归一化                │
    └─────────────────────────────────────┘
           ↓
         输出特征
    """)

def main():
    """主函数：运行所有分析"""
    
    try:
        # 组件统计分析
        print_component_analysis()
        
        # 注意力机制详细分析
        analyze_attention_details()
        
        # MLP详细分析
        analyze_mlp_details()
        
        # 架构示意图
        create_architecture_diagram()
        
        print(f"\n✅ 分析完成！")
        print(f"💡 关键发现:")
        config = AutoConfig.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
        total_attention_matrices = config.num_hidden_layers * 4
        total_mlp_matrices = config.num_hidden_layers * 3
        
        print(f"   • 总共有 {total_attention_matrices} 个注意力相关矩阵 (Q/K/V/O)")
        print(f"   • 总共有 {total_mlp_matrices} 个MLP投影矩阵 (Gate/Up/Down)")
        print(f"   • 每层包含 7 个主要组件 (4个注意力 + 3个MLP)")
        
    except Exception as e:
        print(f"❌ 运行出错: {e}")
        print("请确保已安装: pip install transformers torch")

if __name__ == "__main__":
    main()