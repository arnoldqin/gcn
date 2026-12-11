import argparse

def get_args():
    parser = argparse.ArgumentParser(description="GCN 训练脚本")
    # 添加 --hidden 参数，nargs='+' 表示接收多个值，type=int 表示转为整数，default 是默认值
    parser.add_argument('--hidden', nargs='+', type=int, default=[64, 32], 
                        help='隐藏层维度列表，例如: --hidden 64 32 16')
    # 顺便也可以把 epochs、dropout 等参数加上，方便你以后做实验
    parser.add_argument('--epochs', type=int, default=200, help='训练轮数')
    parser.add_argument('--dropout', type=float, default=0.5, help='Dropout 比例')
    
    return parser.parse_args()