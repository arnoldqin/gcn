import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv
from utils import get_args

# ==========================================
# 1. 加载数据集
# ==========================================
# 第一次运行会自动下载数据，存放在根目录的 data/Cora 文件夹中
dataset = Planetoid(root='data/Cora', name='Cora')
data = dataset[0]

print(f"数据集: {dataset}")
print(f"图包含 {data.num_nodes} 个节点, {data.num_edges} 条边")
print(f"节点特征维度: {dataset.num_node_features}")
print(f"分类类别数: {dataset.num_classes}")

# ==========================================
# 1.1. 配置命令行参数 (新增部分)
# ==========================================
args=get_args()

# ==========================================
# 2. 定义 GCN 模型
# ==========================================
class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels_list, out_channels, activation_name='relu', dropout=0.5):
        """
        参数:
            in_channels: 输入特征维度 (如 dataset.num_node_features)
            hidden_channels_list: 隐藏层维度列表 (如 [64, 32, 16])
            out_channels: 输出类别数 (如 dataset.num_classes)
            activation_name: 激活函数名称 (字符串，支持 'relu', 'gelu', 'tanh', 'sigmoid' 等)
            dropout: Dropout 比例 (0 到 1 之间)
        """
        super(GCN, self).__init__()
        
        # 1. 拼接出完整的维度列表，例如：[1433, 64, 32, 16, 7]
        dims = [in_channels] + hidden_channels_list + [out_channels]
        
        # 2. 动态创建所有的 GCN 层
        self.convs = torch.nn.ModuleList()
        for i in range(len(dims) - 1):
            self.convs.append(GCNConv(dims[i], dims[i+1]))
            
        # 3. 获取激活函数
        # F 是 torch.nn.functional，可以通过字符串名字直接获取对应的函数
        if hasattr(F, activation_name):
            self.activation = getattr(F, activation_name)
        else:
            raise ValueError(f"不支持的激活函数: {activation_name}")
            
        self.dropout = dropout

    def forward(self, x, edge_index):
        # 遍历所有的 GCN 层
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            
            # 如果不是最后一层，就加上激活函数和 Dropout
            if i != len(self.convs) - 1:
                x = self.activation(x)
                # self.training 会自动识别当前是 train() 还是 eval() 模式
                x = F.dropout(x, p=self.dropout, training=self.training)
                
        # 最后一层直接返回，没有激活函数，正好作为分类的 Logits
        return x

# 实例化模型，隐藏层维度设为 16
model = GCN(in_channels=dataset.num_node_features,hidden_channels_list=args.hidden,out_channels=dataset.num_classes)
print("\n模型结构:\n", model)

# ==========================================
# 3. 定义优化器和损失函数
# ==========================================
# 使用 Adam 优化器，学习率 0.01，加入 L2 正则化 (weight_decay)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
# 损失函数使用交叉熵（适用于多分类任务）
criterion = torch.nn.CrossEntropyLoss()

# ==========================================
# 4. 定义训练和测试函数
# ==========================================
def train():
    model.train() # 切换到训练模式
    optimizer.zero_grad() # 梯度清零
    out = model(data.x, data.edge_index) # 前向传播，得到所有节点的预测结果
    # 计算损失：只使用训练集掩码 (data.train_mask) 对应的节点
    loss = criterion(out[data.train_mask], data.y[data.train_mask])
    loss.backward() # 反向传播计算梯度
    optimizer.step() # 更新参数
    return loss

def test():
    model.eval() # 切换到评估模式（关闭 Dropout）
    with torch.no_grad():
        out = model(data.x, data.edge_index)
        pred = out.argmax(dim=1) # 获取预测概率最大的类别
        
        # 计算训练集、验证集、测试集的准确率
        correct = pred == data.y
        
        train_acc = int(correct[data.train_mask].sum()) / int(data.train_mask.sum())
        val_acc = int(correct[data.val_mask].sum()) / int(data.val_mask.sum())
        test_acc = int(correct[data.test_mask].sum()) / int(data.test_mask.sum())
    
    return train_acc, val_acc, test_acc

# ==========================================
# 5. 开始训练循环
# ==========================================
print("\n开始训练...")
for epoch in range(1, args.epochs): # 训练 200 个 epoch
    loss = train()
    train_acc, val_acc, test_acc = test()
    
    # 每 20 轮打印一次结果
    if epoch % 20 == 0:
        print(f'Epoch: {epoch:03d}, Loss: {loss:.4f}, '
              f'Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}, Test Acc: {test_acc:.4f}')

print("\n训练完成！")