"""
Qwen2.5-0.5B-Instruct 模型结构输出工具
支持多种方式查看和分析模型层结构
"""

# 方法1: 使用 transformers 库查看模型结构
def view_model_structure_transformers():
    """使用 transformers 库加载并查看模型结构"""
    from transformers import AutoModel, AutoConfig
    import torch
    
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    
    # 加载配置和模型
    print("=== 方法1: 使用 transformers 库 ===")
    config = AutoConfig.from_pretrained(model_name)
    print("模型配置:")
    print(f"- 词汇表大小: {config.vocab_size}")
    print(f"- 隐藏层大小: {config.hidden_size}")
    print(f"- 注意力头数: {config.num_attention_heads}")
    print(f"- 层数: {config.num_hidden_layers}")
    print(f"- 最大位置编码: {config.max_position_embeddings}")
    
    # 加载模型
    model = AutoModel.from_pretrained(model_name, torch_dtype=torch.float16)
    
    # 打印模型结构
    print("\n模型结构概览:")
    print(model)
    
    # 详细层信息
    print("\n=== 详细层结构 ===")
    for name, module in model.named_modules():
        if name:  # 跳过根模块
            layer_type = type(module).__name__
            print(f"{name:<50} -> {layer_type}")


# 方法2: 使用 torchinfo 查看详细结构
def view_model_structure_torchinfo():
    """使用 torchinfo 库查看详细的模型结构"""
    try:
        from torchinfo import summary
        from transformers import AutoModel
        import torch
        
        print("\n=== 方法2: 使用 torchinfo 详细分析 ===")
        
        model_name = "Qwen/Qwen2.5-0.5B-Instruct"
        model = AutoModel.from_pretrained(model_name, torch_dtype=torch.float16)
        
        # 创建示例输入
        batch_size = 1
        seq_length = 128
        input_ids = torch.randint(0, 1000, (batch_size, seq_length))
        
        # 生成详细摘要
        model_summary = summary(
            model, 
            input_data=input_ids,
            col_names=["input_size", "output_size", "num_params", "trainable"],
            row_settings=["var_names"],
            verbose=2
        )
        print(model_summary)
        
    except ImportError:
        print("需要安装 torchinfo: pip install torchinfo")


# 方法3: 自定义层分析器
def analyze_model_layers():
    """自定义分析模型层结构"""
    from transformers import AutoModel
    import torch
    
    print("\n=== 方法3: 自定义层分析 ===")
    
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    model = AutoModel.from_pretrained(model_name, torch_dtype=torch.float16)
    
    # 统计不同类型的层
    layer_counts = {}
    layer_details = {}
    
    for name, module in model.named_modules():
        layer_type = type(module).__name__
        
        if layer_type not in layer_counts:
            layer_counts[layer_type] = 0
            layer_details[layer_type] = []
        
        layer_counts[layer_type] += 1
        layer_details[layer_type].append(name)
    
    # 打印层统计
    print("层类型统计:")
    for layer_type, count in sorted(layer_counts.items()):
        print(f"- {layer_type}: {count} 个")
    
    # 重点关注的层类型
    important_layers = [
        'Qwen2Model', 'Qwen2DecoderLayer', 'Qwen2Attention', 
        'Qwen2MLP', 'Linear', 'Embedding', 'LayerNorm', 'RMSNorm'
    ]
    
    print("\n=== 重要层详细信息 ===")
    for layer_type in important_layers:
        if layer_type in layer_details:
            print(f"\n{layer_type} 层:")
            for layer_name in layer_details[layer_type]:
                # 获取参数数量
                try:
                    module = dict(model.named_modules())[layer_name]
                    param_count = sum(p.numel() for p in module.parameters())
                    print(f"  - {layer_name} (参数: {param_count:,})")
                except:
                    print(f"  - {layer_name}")


# 方法4: 分层参数分析
def analyze_parameters_by_layer():
    """按层分析参数分布"""
    from transformers import AutoModel
    import torch
    
    print("\n=== 方法4: 参数分析 ===")
    
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    model = AutoModel.from_pretrained(model_name, torch_dtype=torch.float16)
    
    # 按模块层级分析参数
    total_params = 0
    layer_params = {}
    
    for name, param in model.named_parameters():
        param_count = param.numel()
        total_params += param_count
        
        # 提取层级信息
        parts = name.split('.')
        if len(parts) >= 2:
            layer_key = f"{parts[0]}.{parts[1]}"
        else:
            layer_key = parts[0]
        
        if layer_key not in layer_params:
            layer_params[layer_key] = 0
        layer_params[layer_key] += param_count
    
    print(f"总参数量: {total_params:,}")
    print("\n各层参数分布:")
    
    for layer_name, param_count in sorted(layer_params.items(), 
                                        key=lambda x: x[1], reverse=True):
        percentage = (param_count / total_params) * 100
        print(f"- {layer_name:<30}: {param_count:>10,} ({percentage:.2f}%)")


# 方法5: 可视化模型结构
def visualize_model_architecture():
    """创建模型架构的可视化表示"""
    from transformers import AutoConfig
    
    print("\n=== 方法5: 模型架构可视化 ===")
    
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    config = AutoConfig.from_pretrained(model_name)
    
    print("Qwen2.5-0.5B-Instruct 架构图:")
    print("┌" + "─" * 50 + "┐")
    print("│" + "输入嵌入层 (Input Embeddings)".center(50) + "│")
    print("├" + "─" * 50 + "┤")
    
    for i in range(config.num_hidden_layers):
        print("│" + f"Transformer Block {i+1}".center(50) + "│")
        print("│" + "  ├─ 多头自注意力 (Multi-Head Attention)".ljust(50) + "│")
        print("│" + "  ├─ 前馈网络 (Feed Forward)".ljust(50) + "│")
        print("│" + "  └─ 层归一化 (Layer Norm)".ljust(50) + "│")
        if i < config.num_hidden_layers - 1:
            print("├" + "─" * 50 + "┤")
    
    print("├" + "─" * 50 + "┤")
    print("│" + "最终层归一化 (Final Layer Norm)".center(50) + "│")
    print("└" + "─" * 50 + "┘")
    
    print(f"\n关键参数:")
    print(f"- 总层数: {config.num_hidden_layers}")
    print(f"- 注意力头数: {config.num_attention_heads}")
    print(f"- 隐藏维度: {config.hidden_size}")
    print(f"- 中间层维度: {config.intermediate_size}")


# 方法6: 保存模型结构到文件
def save_model_structure():
    """将模型结构保存到文件"""
    from transformers import AutoModel
    import torch
    
    print("\n=== 方法6: 保存模型结构 ===")
    
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    model = AutoModel.from_pretrained(model_name, torch_dtype=torch.float16)
    
    # 保存到文本文件
    with open("qwen2.5_0.5b_structure.txt", "w", encoding="utf-8") as f:
        f.write("Qwen2.5-0.5B-Instruct 模型结构\n")
        f.write("=" * 50 + "\n\n")
        f.write(str(model))
        f.write("\n\n" + "=" * 50 + "\n")
        f.write("详细层信息:\n")
        
        for name, module in model.named_modules():
            if name:
                param_count = sum(p.numel() for p in module.parameters())
                f.write(f"{name:<50} -> {type(module).__name__} (参数: {param_count:,})\n")
    
    print("模型结构已保存到 qwen2.5_0.5b_structure.txt")


# 主函数
def main():
    """运行所有分析方法"""
    print("Qwen2.5-0.5B-Instruct 模型结构分析工具")
    print("=" * 60)
    
    try:
        # 基础结构查看
        view_model_structure_transformers()
        
        # 详细结构分析 (需要 torchinfo)
        view_model_structure_torchinfo()
        
        # 自定义层分析
        analyze_model_layers()
        
        # 参数分析
        analyze_parameters_by_layer()
        
        # 架构可视化
        visualize_model_architecture()
        
        # 保存结构
        save_model_structure()
        
    except Exception as e:
        print(f"运行错误: {e}")
        print("请确保已安装必要的库:")
        print("pip install transformers torch torchinfo")


if __name__ == "__main__":
    main()


# 快速查看版本 (如果只想快速了解结构)
def quick_view():
    """快速查看模型基本结构"""
    from transformers import AutoConfig
    
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    config = AutoConfig.from_pretrained(model_name)
    
    print("Qwen2.5-0.5B-Instruct 基本信息:")
    print(f"- 模型类型: {config.model_type}")
    print(f"- 层数: {config.num_hidden_layers}")
    print(f"- 注意力头数: {config.num_attention_heads}")
    print(f"- 隐藏维度: {config.hidden_size}")
    print(f"- 词汇表大小: {config.vocab_size}")
    print(f"- 最大序列长度: {config.max_position_embeddings}")


# 如果只想快速查看，运行这个函数
quick_view()