#!/usr/bin/env python3
"""
模型结构和参数分析脚本
用于展示checkpoint中的模型结构、参数分布和统计信息
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import argparse
from pathlib import Path
from collections import OrderedDict

from model import GaussianFitter1DCNN


def analyze_model_structure(model, input_shape=(1, 1, 256)):
    """分析模型结构并生成统计信息"""
    
    print("=" * 80)
    print("模型结构分析")
    print("=" * 80)
    
    # 基本模型信息
    print(f"模型类型: {type(model).__name__}")
    print(f"模型设备: {next(model.parameters()).device}")
    
    # 计算总参数数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable_params = total_params - trainable_params
    
    print(f"\n参数统计:")
    print(f"  总参数数量: {total_params:,}")
    print(f"  可训练参数: {trainable_params:,}")
    print(f"  不可训练参数: {non_trainable_params:,}")
    print(f"  模型大小 (MB): {total_params * 4 / 1024 / 1024:.2f}")  # 假设float32
    
    # 详细层信息
    print(f"\n层结构详情:")
    print("-" * 80)
    
    layer_stats = []
    for name, module in model.named_modules():
        if len(list(module.children())) == 0:  # 叶子模块
            module_params = sum(p.numel() for p in module.parameters())
            if module_params > 0:
                layer_info = {
                    'name': name,
                    'type': type(module).__name__,
                    'params': module_params,
                    'output_shape': None
                }
                layer_stats.append(layer_info)
                print(f"  {name:30} | {type(module).__name__:20} | {module_params:,} params")
    
    return layer_stats


def analyze_parameter_distribution(model, save_dir="model_analysis"):
    """分析参数分布并生成可视化"""
    
    Path(save_dir).mkdir(exist_ok=True)
    
    # 收集所有参数
    all_weights = []
    all_biases = []
    layer_names = []
    
    for name, param in model.named_parameters():
        if 'weight' in name:
            all_weights.append(param.data.cpu().numpy().flatten())
            layer_names.append(name)
        elif 'bias' in name:
            all_biases.append(param.data.cpu().numpy().flatten())
    
    # 权重分布图
    if all_weights:
        plt.figure(figsize=(15, 10))
        
        # 权重直方图
        plt.subplot(2, 2, 1)
        for i, weights in enumerate(all_weights[:5]):  # 只显示前5层
            plt.hist(weights, bins=50, alpha=0.6, label=layer_names[i].split('.')[-2][:15])
        plt.xlabel('Weight Value')
        plt.ylabel('Frequency')
        plt.title('Weight Distribution (Top 5 Layers)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 权重统计
        plt.subplot(2, 2, 2)
        weight_stats = []
        for weights in all_weights:
            weight_stats.append([
                np.mean(weights),
                np.std(weights),
                np.min(weights),
                np.max(weights)
            ])
        
        weight_stats = np.array(weight_stats)
        x_pos = np.arange(len(weight_stats))
        
        plt.bar(x_pos, weight_stats[:, 1], alpha=0.7, label='Std Dev')
        plt.xlabel('Layer Index')
        plt.ylabel('Standard Deviation')
        plt.title('Weight Standard Deviation by Layer')
        plt.grid(True, alpha=0.3)
        
        # 偏置分布
        if all_biases:
            plt.subplot(2, 2, 3)
            for i, biases in enumerate(all_biases[:5]):
                plt.hist(biases, bins=30, alpha=0.6, label=layer_names[i].split('.')[-2][:15])
            plt.xlabel('Bias Value')
            plt.ylabel('Frequency')
            plt.title('Bias Distribution (Top 5 Layers)')
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        # 参数数量分布
        plt.subplot(2, 2, 4)
        param_counts = [len(weights) for weights in all_weights]
        plt.bar(range(len(param_counts)), param_counts)
        plt.xlabel('Layer Index')
        plt.ylabel('Parameter Count')
        plt.title('Parameter Count by Layer')
        plt.yscale('log')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f"{save_dir}/parameter_distribution.png", dpi=150, bbox_inches='tight')
        plt.close()
        print(f"参数分布图已保存: {save_dir}/parameter_distribution.png")
    
    # 生成参数统计表
    print(f"\n参数统计详情:")
    print("-" * 80)
    for name, param in model.named_parameters():
        data = param.data.cpu().numpy()
        print(f"{name:40} | Shape: {str(data.shape):20} | Mean: {np.mean(data):8.4f} | Std: {np.std(data):8.4f} | Min: {np.min(data):8.4f} | Max: {np.max(data):8.4f}")


def visualize_model_architecture(model, save_dir="model_analysis"):
    """可视化模型架构"""
    
    print(f"\n模型架构可视化:")
    print("-" * 80)
    
    # 创建架构图
    plt.figure(figsize=(12, 8))
    
    # 收集层信息
    layers = []
    layer_types = []
    output_shapes = []
    
    # 使用hook来获取每层的输出形状
    def hook_fn(module, input, output):
        if hasattr(output, 'shape'):
            output_shapes.append(output.shape)
        else:
            output_shapes.append(str(type(output)))
    
    hooks = []
    for name, module in model.named_modules():
        if len(list(module.children())) == 0 and len(name) > 0:
            hooks.append(module.register_forward_hook(hook_fn))
            layers.append(name)
            layer_types.append(type(module).__name__)
    
    # 创建一个dummy输入来获取输出形状
    dummy_input = torch.randn(1, 1, 256).to(next(model.parameters()).device)
    with torch.no_grad():
        _ = model(dummy_input)
    
    # 移除hooks
    for hook in hooks:
        hook.remove()
    
    # 绘制架构图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 10))
    
    # 左侧：层类型和参数数量
    y_pos = np.arange(len(layers))
    param_counts = []
    
    for i, (name, module) in enumerate([(name, model.get_submodule(name)) for name in layers]):
        param_count = sum(p.numel() for p in module.parameters())
        param_counts.append(param_count)
    
    colors = plt.cm.viridis(np.linspace(0, 1, len(layers)))
    bars = ax1.barh(y_pos, param_counts, color=colors)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([f"{layer[:20]}..." if len(layer) > 20 else layer for layer in layers])
    ax1.set_xlabel('Parameter Count')
    ax1.set_title('Layer Parameter Count')
    ax1.set_xscale('log')
    ax1.grid(True, alpha=0.3)
    
    # 添加数值标签
    for i, (bar, count) in enumerate(zip(bars, param_counts)):
        if count > 0:
            ax1.text(bar.get_width() + max(param_counts) * 0.01, bar.get_y() + bar.get_height()/2, 
                    f'{count:,}', va='center', fontsize=8)
    
    # 右侧：输出形状
    ax2.axis('off')
    ax2.set_xlim(0, 1)
    ax2.set_ylim(-0.5, len(layers) - 0.5)
    
    for i, (layer, layer_type, shape) in enumerate(zip(layers, layer_types, output_shapes)):
        y = len(layers) - 1 - i
        ax2.text(0.05, y/len(layers), f"{layer_type}", 
                transform=ax2.transAxes, fontsize=10, fontweight='bold')
        ax2.text(0.5, y/len(layers), f"{shape}", 
                transform=ax2.transAxes, fontsize=9, ha='center')
    
    ax2.set_title('Layer Output Shapes')
    
    plt.tight_layout()
    plt.savefig(f"{save_dir}/model_architecture.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"模型架构图已保存: {save_dir}/model_architecture.png")


def compare_checkpoints(checkpoint_paths, device=torch.device("cpu")):
    """比较多个checkpoint的模型结构和参数"""
    
    print(f"\n{'='*80}")
    print("多个Checkpoint对比分析")
    print(f"{'='*80}")
    
    comparison_data = []
    
    for ckpt_path in checkpoint_paths:
        print(f"\n分析 checkpoint: {ckpt_path}")
        
        # 加载模型
        checkpoint = torch.load(ckpt_path, map_location=device)
        
        # 创建模型并加载权重
        model = GaussianFitter1DCNN(n_chan=256, k_max=5)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        
        # 获取统计信息
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        comparison_data.append({
            'checkpoint': ckpt_path,
            'epoch': checkpoint.get('epoch', 'unknown'),
            'test_loss': checkpoint.get('test_loss', float('inf')),
            'total_params': total_params,
            'trainable_params': trainable_params,
            'model_size_mb': total_params * 4 / 1024 / 1024
        })
    
    # 打印对比表
    print(f"\n{'Checkpoint对比表':^80}")
    print(f"{'='*80}")
    print(f"{'Checkpoint':<30} {'Epoch':<10} {'Test Loss':<12} {'Total Params':<15} {'Size (MB)':<12}")
    print(f"{'='*80}")
    
    for data in comparison_data:
        print(f"{data['checkpoint']:<30} {data['epoch']:<10} {data['test_loss']:<12.4f} {data['total_params']:<15,} {data['model_size_mb']:<12.2f}")
    
    return comparison_data


def main():
    parser = argparse.ArgumentParser(description='分析模型结构和参数')
    parser.add_argument('--checkpoint', type=str, 
                       default='checkpoints/best_chi2_paramloss_bce.pt',
                       help='checkpoint文件路径')
    parser.add_argument('--compare', nargs='+', type=str,
                       help='对比多个checkpoint')
    parser.add_argument('--save-dir', type=str, default='model_analysis',
                       help='分析结果保存目录')
    parser.add_argument('--device', type=str, default='cpu',
                       choices=['cpu', 'cuda', 'auto'],
                       help='运行设备')
    
    args = parser.parse_args()
    
    # 设置设备
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    print(f"使用设备: {device}")
    
    # 创建保存目录
    Path(args.save_dir).mkdir(exist_ok=True)
    
    if args.compare:
        # 对比多个checkpoint
        compare_checkpoints(args.compare, device)
    else:
        # 分析单个checkpoint
        print(f"分析 checkpoint: {args.checkpoint}")
        
        # 加载checkpoint
        checkpoint = torch.load(args.checkpoint, map_location=device)
        
        # 创建模型
        model = GaussianFitter1DCNN(n_chan=256, k_max=5)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()
        
        print(f"Checkpoint信息:")
        print(f"  训练轮次: {checkpoint.get('epoch', 'unknown')}")
        print(f"  测试损失: {checkpoint.get('test_loss', 'unknown'):.4f}")
        
        # 分析模型结构
        layer_stats = analyze_model_structure(model)
        
        # 分析参数分布
        analyze_parameter_distribution(model, args.save_dir)
        
        # 可视化模型架构
        visualize_model_architecture(model, args.save_dir)
        
        print(f"\n✅ 分析完成！结果保存在: {args.save_dir}/")


if __name__ == "__main__":
    main()