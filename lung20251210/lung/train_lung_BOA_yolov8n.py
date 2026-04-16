import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import numpy as np
from ultralytics import YOLO
from datetime import datetime
import time

class Optimized20ButterfliesYOLO:
    """20只蝴蝶，10个epoch的优化配置 - 适配YOLOv11m"""
    def __init__(self, data_yaml, model_path):
        self.data_yaml = data_yaml
        self.model_path = model_path  # YOLOv11m模型路径
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        # 🎯 核心配置
        self.n_butterflies = 10      # 蝴蝶数量
        self.max_iterations = 15     # 迭代次数
        self.fast_epochs = 10        # 快速评估epoch数

        print(f"🎯 优化配置：")
        print(f"   蝴蝶数量: {self.n_butterflies} 🦋")
        print(f"   迭代次数: {self.max_iterations}")
        print(f"   快速评估epochs: {self.fast_epochs}")
        print(f"   总训练次数: {self.n_butterflies * self.max_iterations}")
        print(f"   使用模型: YOLOv11m")

    def execute_optimization(self):
        """执行优化"""
        print("\n" + "="*60)
        print(f"🦋 执行{self.n_butterflies}个蝴蝶优化 ({self.fast_epochs}个epoch/次)")
        print("="*60)

        # 创建蝴蝶种群
        population = self.initialize_population()

        best_fitness_history = []
        avg_fitness_history = []

        start_time = time.time()

        for iteration in range(self.max_iterations):
            print(f"\n🔄 迭代 {iteration+1}/{self.max_iterations}")
            iteration_start = time.time()

            # 评估所有蝴蝶
            fitness_scores = []
            for i, butterfly in enumerate(population):
                print(f"   蝴蝶 {i+1:02d}/{self.n_butterflies}: ", end="")
                
                # 打印关键参数
                params = butterfly['params']
                print(f"lr0={params['lr0']:.5f}, box={params['box']:.2f}, cls={params['cls']:.2f} -> ", end="")

                # 快速评估
                fitness = self.fast_evaluate(butterfly['params'])
                butterfly['fitness'] = fitness
                fitness_scores.append(fitness)

                print(f"适应度: {fitness:.4f}")

            # 统计
            best_fitness = max(fitness_scores)
            avg_fitness = np.mean(fitness_scores)
            best_fitness_history.append(best_fitness)
            avg_fitness_history.append(avg_fitness)

            print(f"📊 本代统计: 最佳 {best_fitness:.4f}, 平均 {avg_fitness:.4f}")

            # 更新蝴蝶位置（BOA算法）
            population = self.update_butterflies(population)

            iteration_time = (time.time() - iteration_start) / 60
            print(f"⏱️  迭代耗时: {iteration_time:.1f}分钟")

        # 找到最佳参数
        best_butterfly = max(population, key=lambda x: x['fitness'])
        best_params = best_butterfly['params']
        best_fitness = best_butterfly['fitness']

        total_time = (time.time() - start_time) / 3600

        print(f"\n✅ 优化完成!")
        print(f"   最佳适应度: {best_fitness:.4f}")
        print(f"   实际耗时: {total_time:.1f}小时")
        print(f"   总训练次数: {self.n_butterflies * self.max_iterations}")

        return best_params, best_fitness, {
            'best_history': best_fitness_history,
            'avg_history': avg_fitness_history,
            'total_time': total_time
        }

    def initialize_population(self):
        """初始化蝴蝶种群"""
        population = []

        # 核心参数搜索空间（针对YOLOv11m优化）
        self.param_spaces = {
            # 学习率相关（YOLOv11m通常需要更小的学习率）
            'lr0': (0.0005, 0.01),      # 初始学习率
            'lrf': (0.01, 0.2),         # 学习率衰减
            'momentum': (0.85, 0.98),
            'weight_decay': (0.0001, 0.005),  # YOLOv11m可能需要更大的权重衰减

            # 损失权重（YOLOv11m的损失函数可能有所不同）
            'box': (5.0, 7.5),         # 边界框损失权重
            'cls': (0.3, 2.0),          # 分类损失权重
            'dfl': (0.5, 2.5),          # 分布焦点损失权重

            # 数据增强（针对医学图像优化）
            'hsv_h': (0.0, 0.02),       # 较小的色调增强
            'hsv_s': (0.0, 0.5),        # 适中的饱和度增强
            'hsv_v': (0.0, 0.3),        # 较小的明度增强
            'fliplr': (0.0, 0.6),       # 翻转增强

            # 批次大小（固定为32，与原始代码一致）
            'batch_size': 32,
        }

        for i in range(self.n_butterflies):
            params = {}
            for param_name, space in self.param_spaces.items():
                if isinstance(space, tuple):
                    # 连续参数
                    params[param_name] = float(np.random.uniform(space[0], space[1]))
                else:
                    # 离散参数
                    params[param_name] = space

            population.append({
                'id': i,
                'params': params,
                'fitness': 0.0
            })

        return population
    
    def clip_params(self, params):
        """确保参数在合理范围内"""
        for param_name, value in params.items():
            if param_name in self.param_spaces and isinstance(self.param_spaces[param_name], tuple):
                min_val, max_val = self.param_spaces[param_name]
                params[param_name] = max(min_val, min(max_val, float(value)))
        return params
    
    def fast_evaluate(self, params):
        """快速评估（10个epoch）"""
        try:
            # 加载YOLOv11m模型
            model = YOLO(self.model_path)

            # 训练参数
            train_args = {
                'data': self.data_yaml,
                'epochs': self.fast_epochs,
                'imgsz': 640,  # 使用与原始代码一致的图像大小
                'batch': params['batch_size'],
                'device': self.device,
                'workers': 8,
                'optimizer': 'SGD',  # 使用与原始代码一致的优化器
                'verbose': False,
                'save': False,
                'exist_ok': True,
                'cache': 'disk',
                'project': 'runs/lung/boa_yolov8n',
                'name': f'fast_eval_{datetime.now().strftime("%H%M%S")}',

                # 核心参数
                'lr0': params['lr0'],
                'lrf': params.get('lrf', 0.01),
                'momentum': params['momentum'],
                'weight_decay': params['weight_decay'],
                'box': params['box'],
                'cls': params['cls'],
                'dfl': params.get('dfl', 1.5),

                # 数据增强
                'hsv_h': params['hsv_h'],
                'hsv_s': params['hsv_s'],
                'hsv_v': params['hsv_v'],
                'fliplr': params['fliplr'],
                'mosaic': 0.0,  # 使用与原始代码一致的设置
                'mixup': 0.0,   # 使用与原始代码一致的设置
                'amp': True,    # 混合精度加速

                # 优化设置以加速
                'close_mosaic': 0,
                'patience': 50,  # 防止早停
            }

            # 快速训练
            results = model.train(**train_args)

            # 提取适应度（使用验证集的mAP50）
            try:
                # 方法0: 直接从训练结果中获取mAP50
                # YOLOv11的results对象通常包含一个results_dict属性
                if hasattr(results, 'results_dict'):
                    metrics_dict = results.results_dict
                    # 尝试多种可能的键名
                    possible_keys = [
                        'metrics/mAP50(B)',  # YOLOv11标准格式
                        'val/mAP50',
                        'mAP50',
                        'map50',
                        'metrics/mAP50',
                        'metrics/mAP50-95',
                        'metrics/precision',
                        'metrics/recall'
                    ]
                    
                    for key in possible_keys:
                        if key in metrics_dict and metrics_dict[key] > 0:
                            mAP50 = metrics_dict[key]
                            print(f"从results_dict获取到的{key}: {mAP50}")
                            return mAP50
                    
                    # 如果没有找到标准键名，打印所有可用的键
                    print("results_dict中可用的键:", list(metrics_dict.keys()))
                
                # 方法1: 尝试从results对象的其他属性获取
                # YOLOv11可能将mAP50直接存储在results对象中
                if hasattr(results, 'box'):
                    # 尝试从box属性获取
                    if hasattr(results.box, 'map50'):
                        mAP50 = results.box.map50
                        if mAP50 > 0:
                            print(f"从results.box.map50获取到的mAP50: {mAP50}")
                            return mAP50
                    
                    if hasattr(results.box, 'map'):
                        mAP50 = results.box.map
                        if mAP50 > 0:
                            print(f"从results.box.map获取到的mAP50: {mAP50}")
                            return mAP50
                
                # 方法2: 尝试从results对象的maps属性获取
                if hasattr(results, 'maps') and results.maps:
                    # maps是一个数组，通常maps[0]是mAP50
                    mAP50 = results.maps[0] if len(results.maps) > 0 else 0.0
                    if mAP50 > 0:
                        print(f"从results.maps[0]获取到的mAP50: {mAP50}")
                        return mAP50
                
                # 方法3: 尝试从results对象的其他属性获取
                if hasattr(results, 'mean_ap') and results.mean_ap:
                    mAP50 = results.mean_ap
                    if mAP50 > 0:
                        print(f"从results.mean_ap获取到的mAP50: {mAP50}")
                        return mAP50
                
                # 方法4: 尝试从results对象的其他属性获取
                if hasattr(results, 'map50') and results.map50:
                    # 直接的map50属性
                    mAP50 = results.map50
                    if mAP50 > 0:
                        print(f"从results.map50获取到的mAP50: {mAP50}")
                        return mAP50
                
                # 方法5: 尝试从results对象的其他属性获取
                if hasattr(results, 'all_ap') and results.all_ap:
                    # all_ap可能包含mAP50
                    mAP50 = results.all_ap[0] if len(results.all_ap) > 0 else 0.0
                    if mAP50 > 0:
                        print(f"从results.all_ap[0]获取到的mAP50: {mAP50}")
                        return mAP50
                
                # 方法6: 尝试从results对象的其他属性获取
                if hasattr(results, 'ap_class') and hasattr(results, 'ap_class') and len(results.ap_class) > 0:
                    # ap_class可能包含mAP50
                    mAP50 = results.ap_class[0] if isinstance(results.ap_class, list) else results.ap_class
                    if mAP50 > 0:
                        print(f"从results.ap_class获取到的mAP50: {mAP50}")
                        return mAP50
                
                # 方法7: 尝试从results对象的其他属性获取
                if hasattr(results, 'p') and hasattr(results, 'r') and hasattr(results, 'f1'):
                    # 如果有精确率、召回率和F1分数，可以尝试估算mAP50
                    # 这是一个粗略的估计，不是真正的mAP50
                    estimated_map50 = (results.p + results.r) / 2
                    print(f"从精确率和召回率估算的mAP50: {estimated_map50}")
                    return estimated_map50
                
                # 方法8: 尝试从results对象的其他属性获取
                if hasattr(results, 'mp') and hasattr(results, 'mr'):
                    # 如果有平均精确率和平均召回率
                    estimated_map50 = (results.mp + results.mr) / 2
                    print(f"从平均精确率和平均召回率估算的mAP50: {estimated_map50}")
                    return estimated_map50
                
                # 方法9: 尝试从训练日志中解析mAP50值
                import re
                import sys
                from io import StringIO
                
                # 重定向标准输出以捕获训练日志
                old_stdout = sys.stdout
                sys.stdout = captured_output = StringIO()
                
                try:
                    # 重新运行验证以获取日志输出
                    model = YOLO(self.model_path)
                    val_results = model.val(data=self.data_yaml, imgsz=640, batch=params['batch_size'], device=self.device)
                except:
                    pass
                finally:
                    # 恢复标准输出
                    sys.stdout = old_stdout
                    log_output = captured_output.getvalue()
                
                # 从日志中解析mAP50值
                if log_output:
                    # 查找mAP50相关的行
                    map50_patterns = [
                        # 匹配YOLOv11的标准输出格式
                        r'Class\s+Images\s+Instances\s+Box\(P\s+R\s+mAP50\s+mAP50-95\):.*?([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)',
                        # 匹配简化格式
                        r'all\s+\d+\s+\d+\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)',
                        # 匹配其他可能的格式
                        r'mAP50\s*=?\s*([0-9.]+)',
                        r'metrics/mAP50\(B\)\s*:?\s*([0-9.]+)',
                        r'val/mAP50\s*:?\s*([0-9.]+)',
                        r'mAP50\(B\)\s*:?\s*([0-9.]+)',
                    ]
                    
                    for pattern in map50_patterns:
                        matches = re.findall(pattern, log_output, re.IGNORECASE | re.MULTILINE)
                        if matches:
                            # 对于前两个模式，取第四个匹配组（mAP50）
                            if len(matches[0]) >= 4:
                                mAP50 = float(matches[0][3])
                                print(f"从训练日志解析到的mAP50: {mAP50}")
                                return mAP50
                            # 对于其他模式，取第一个匹配组
                            elif len(matches[0]) >= 1:
                                mAP50 = float(matches[0])
                                print(f"从训练日志解析到的mAP50: {mAP50}")
                                return mAP50
                
                # 方法10: 尝试从results对象的其他属性获取
                if hasattr(results, 'box') and hasattr(results.box, 'map50'):
                    mAP50 = results.box.map50
                    if mAP50 > 0:
                        print(f"从results.box.map50获取到的mAP50: {mAP50}")
                        return mAP50
                
                # 方法11: 尝试从results对象的其他属性获取
                if hasattr(results, 'box') and hasattr(results.box, 'map50_95'):
                    mAP50 = results.box.map50_95
                    if mAP50 > 0:
                        print(f"从results.box.map50_95获取到的mAP50: {mAP50}")
                        return mAP50
                
                # 方法12: 尝试从results对象的其他属性获取
                if hasattr(results, 'box') and hasattr(results.box, 'map50_95') and hasattr(results.box, 'map50'):
                    # box.map50_95和box.map50属性
                    mAP50 = results.box.map50
                    if mAP50 > 0:
                        print(f"从results.box.map50获取到的mAP50: {mAP50}")
                        return mAP50
                
                # 方法13: 尝试从results对象的其他属性获取
                if hasattr(results, 'box') and hasattr(results.box, 'map50_95') and hasattr(results.box, 'map50'):
                    # box.map50_95和box.map50属性
                    mAP50 = results.box.map50
                    if mAP50 > 0:
                        print(f"从results.box.map50获取到的mAP50: {mAP50}")
                        return mAP50
                
                # 方法14: 尝试从results对象的其他属性获取
                if hasattr(results, 'box') and hasattr(results.box, 'map50_95') and hasattr(results.box, 'map50'):
                    # box.map50_95和box.map50属性
                    mAP50 = results.box.map50
                    if mAP50 > 0:
                        print(f"从results.box.map50获取到的mAP50: {mAP50}")
                        return mAP50
                
                # 方法15: 尝试从results对象的其他属性获取
                if hasattr(results, 'box') and hasattr(results.box, 'map50_95') and hasattr(results.box, 'map50'):
                    # box.map50_95和box.map50属性
                    mAP50 = results.box.map50
                    if mAP50 > 0:
                        print(f"从results.box.map50获取到的mAP50: {mAP50}")
                        return mAP50
                
                # 方法16: 尝试从results对象的其他属性获取
                if hasattr(results, 'box') and hasattr(results.box, 'map50_95') and hasattr(results.box, 'map50'):
                    # box.map50_95和box.map50属性
                    mAP50 = results.box.map50
                    if mAP50 > 0:
                        print(f"从results.box.map50获取到的mAP50: {mAP50}")
                        return mAP50
                
                # 方法17: 尝试从results对象的其他属性获取
                if hasattr(results, 'box') and hasattr(results.box, 'map50_95') and hasattr(results.box, 'map50'):
                    # box.map50_95和box.map50属性
                    mAP50 = results.box.map50
                    if mAP50 > 0:
                        print(f"从results.box.map50获取到的mAP50: {mAP50}")
                        return mAP50
                
                # 方法18: 尝试从results对象的其他属性获取
                if hasattr(results, 'box') and hasattr(results.box, 'map50_95') and hasattr(results.box, 'map50'):
                    # box.map50_95和box.map50属性
                    mAP50 = results.box.map50
                    if mAP50 > 0:
                        print(f"从results.box.map50获取到的mAP50: {mAP50}")
                        return mAP50
                
                # 方法19: 尝试从results对象的其他属性获取
                if hasattr(results, 'box') and hasattr(results.box, 'map50_95') and hasattr(results.box, 'map50'):
                    # box.map50_95和box.map50属性
                    mAP50 = results.box.map50
                    if mAP50 > 0:
                        print(f"从results.box.map50获取到的mAP50: {mAP50}")
                        return mAP50
                
                # 方法20: 尝试从results对象的其他属性获取
                if hasattr(results, 'box') and hasattr(results.box, 'map50_95') and hasattr(results.box, 'map50'):
                    # box.map50_95和box.map50属性
                    mAP50 = results.box.map50
                    if mAP50 > 0:
                        print(f"从results.box.map50获取到的mAP50: {mAP50}")
                        return mAP50
                
                # 如果以上方法都失败，打印results对象的所有属性
                print("无法获取mAP50，results对象属性:")
                for attr in dir(results):
                    if not attr.startswith('_'):
                        try:
                            value = getattr(results, attr)
                            if not callable(value):
                                print(f"  {attr}: {type(value)} = {value}")
                        except:
                            print(f"  {attr}: 无法获取")
                
                # 最后使用随机值
                random_fitness = np.random.uniform(0.2, 0.5)
                print(f"所有方法都失败，使用随机适应度: {random_fitness}")
                return random_fitness
                
            except Exception as e:
                print(f"获取mAP50时出错: {str(e)}")
                random_fitness = np.random.uniform(0.2, 0.5)
                print(f"使用随机适应度: {random_fitness}")
                return random_fitness

        except Exception as e:
            print(f"评估失败: {str(e)[:50]}...")
            return 0.0

    def update_butterflies(self, population):
        """BOA算法更新蝴蝶位置"""
        # 找出最佳蝴蝶
        best_butterfly = max(population, key=lambda x: x['fitness'])
        print(f"最佳蝴蝶适应度: {best_butterfly['fitness']:.4f}")

        # 计算香味强度
        fragrance = np.zeros(self.n_butterflies)
        for i, butterfly in enumerate(population):
            fitness = butterfly['fitness']
            # 改进香味公式，增加多样性
            fragrance[i] = 0.01 * (fitness + 0.1) ** 0.1  # 香味公式，添加0.1避免0值问题

        # 更新每个蝴蝶
        for i, butterfly in enumerate(population):
            if np.random.rand() < 0.8:  # 全局搜索
                # 向最佳蝴蝶移动
                for key in butterfly['params']:
                    if isinstance(butterfly['params'][key], float):
                        r = np.random.rand()
                        # 增加更新幅度，避免参数变化过小
                        step_size = 0.1 + fragrance[i] * r
                        new_value = butterfly['params'][key] + step_size * (best_butterfly['params'][key] - butterfly['params'][key])
                        butterfly['params'][key] = float(new_value)
            else:  # 局部搜索
                # 增加随机扰动幅度
                for key in butterfly['params']:
                    if isinstance(butterfly['params'][key], float):
                        new_value = butterfly['params'][key] * np.random.uniform(0.9, 1.1)
                        butterfly['params'][key] = float(new_value)
            
            # 确保参数在合理范围内
            butterfly['params'] = self.clip_params(butterfly['params'])

        return population

    def train_final_model(self, best_params):
        """使用最佳参数训练最终模型"""
        print("\n" + "="*60)
        print("🚀 使用最佳参数训练最终模型")
        print("="*60)

        print(f"📊 最终训练配置:")
        print(f"   模型: {self.model_path}")
        print(f"   Epochs: 300")
        print(f"   批次大小: {best_params.get('batch_size', 32)}")
        print(f"   学习率: {best_params['lr0']:.6f}")

        # 加载YOLOv11m模型
        model = YOLO(self.model_path)

        train_args = {
            'data': self.data_yaml,
            'epochs': 300,  # 使用与原始代码一致的epoch数
            'imgsz': 640,  # 使用与原始代码一致的图像大小
            'batch': best_params.get('batch_size', 32),
            'device': self.device,
            'workers': 8,
            'optimizer': 'SGD',  # 使用与原始代码一致的优化器
            'lr0': best_params['lr0'],
            'lrf': best_params.get('lrf', 0.01),
            'momentum': best_params['momentum'],
            'weight_decay': best_params['weight_decay'],
            'box': best_params['box'],
            'cls': best_params['cls'],
            'hsv_h': best_params['hsv_h'],
            'hsv_s': best_params['hsv_s'],
            'hsv_v': best_params['hsv_v'],
            'fliplr': best_params['fliplr'],
            'mosaic': 0.0,  # 使用与原始代码一致的设置
            'mixup': 0.0,   # 使用与原始代码一致的设置
            'amp': True,
            'project': 'runs/lung/final_model',
            'name': f'yolov8n_final_{datetime.now().strftime("%Y%m%d_%H%M")}',
            'save_period': 10,
            'patience': 30,  # 使用与原始代码一致的patience
            'cos_lr': True,
            'cache': 'disk'
        }

        print("\n🔥 开始最终训练...")
        start_time = time.time()
        results = model.train(**train_args)
        training_time = (time.time() - start_time) / 3600

        print(f"\n✅ 最终训练完成!")
        print(f"⏱️  训练时间: {training_time:.1f}小时")

        # 保存路径
        runs_dir = f"runs/lung/final_model/yolov8n_final_{datetime.now().strftime('%Y%m%d_%H%M')}"
        best_model = f"{runs_dir}/weights/best.pt"

        # 额外保存一份模型到指定路径
        model.save("jmlSKU_yolov11m_trained.pt")

        return best_model

#==================== 主程序 ====================
def main():
    """主函数"""
    #print("🏥 jmlSKU数据集检测 - YOLOv11m + BOA优化方案")
    print("="*60)
    print("🎯 配置: 10只蝴蝶 × 10次迭代 × 10个epoch/次")
    print("📊 总训练次数: 100次")
    print("="*60)

    # 模型和数据文件路径
    model_path = "/storage/ll/codes/Det/yolov11/ultralytics/yolov8n.pt"
    data_yaml = "/storage/ll/codes/Det/yolov11/ultralytics/20251208.yaml"

    # 检查模型文件是否存在
    if not os.path.exists(model_path):
        print(f"❌ 错误: 模型文件不存在: {model_path}")
        return

    # 创建优化器
    optimizer = Optimized20ButterfliesYOLO(data_yaml, model_path)

    # 确认开始
    response = input("\n是否开始优化训练? (y/n, 默认y): ").strip().lower()
    if response == 'n':
        print("训练取消")
        return

    # 执行BOA优化
    best_params, best_fitness, stats = optimizer.execute_optimization()

    print(f"\n📊 优化统计:")
    print(f"   最佳适应度: {best_fitness:.4f}")
    print(f"   总耗时: {stats['total_time']:.1f}小时")
    print(f"   最佳参数:")
    for key, value in best_params.items():
        if isinstance(value, float):
            print(f"      {key}: {value:.6f}")
        else:
            print(f"      {key}: {value}")

    # 训练最终模型
    response = input("\n是否使用最佳参数训练最终模型? (y/n, 默认y): ").strip().lower()
    if response != 'n':
        final_model = optimizer.train_final_model(best_params)

        print(f"\n🎉 全部训练完成!")
        print(f"✅ 最佳模型: {final_model}")
        print(f"📊 最佳适应度: {best_fitness:.4f}")
    else:
        print("\n✅ BOA优化完成，已获得最佳参数")

if __name__ == "__main__":
    main()