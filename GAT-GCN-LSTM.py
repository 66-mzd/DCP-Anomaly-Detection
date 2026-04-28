#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
完整实验：跨域耦合双空间图 + GAT-LSTM + 因果规则分类
数据集：SWaT 2019-07 (3h正常 + 1h攻击，6次攻击)
评价指标：Precision, Recall, F1, ACC, FPR, Detection Delay
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score
import warnings
warnings.filterwarnings('ignore')

# -------------------- 环境设置 --------------------
torch.manual_seed(42)
np.random.seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ==================== 第一部分：数据加载与预处理 ====================
def load_swat_data(normal_path='Normal_v0.csv', attack_path='Attack_v0.csv'):
    normal_df = pd.read_csv(normal_path)
    attack_df = pd.read_csv(attack_path)

    def keep_numeric_columns(df):
        numeric_cols = []
        for col in df.columns:
            converted = pd.to_numeric(df[col], errors='coerce')
            if converted.notna().sum() > len(df) * 0.5:
                numeric_cols.append(col)
        print(f"原始列数: {len(df.columns)}, 保留数值列数: {len(numeric_cols)}")
        return df[numeric_cols].apply(pd.to_numeric, errors='coerce')

    normal_df = keep_numeric_columns(normal_df)
    attack_df = keep_numeric_columns(attack_df)
    print(f"正常数据形状: {normal_df.shape}")
    print(f"攻击数据形状: {attack_df.shape}")
    return normal_df, attack_df

class SWaTDataProcessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.original_means = None
        self.original_stds = None

    def fit(self, normal_df):
        # 保留原始值用于因果规则
        self.original_df = normal_df.copy()
        normal_clean = normal_df.fillna(method='ffill').fillna(method='bfill')
        for col in normal_clean.columns:
            mean_val = normal_clean[col].mean()
            std_val = normal_clean[col].std()
            if std_val > 0:
                upper = mean_val + 3 * std_val
                lower = mean_val - 3 * std_val
                normal_clean[col] = normal_clean[col].clip(lower, upper)
        self.scaler.fit(normal_clean.values)
        self.original_means = normal_clean.mean().values
        self.original_stds = normal_clean.std().values
        return normal_clean

    def transform(self, df):
        df_clean = df.fillna(method='ffill').fillna(method='bfill')
        scaled = self.scaler.transform(df_clean.values)
        return pd.DataFrame(scaled, columns=df.columns, index=df.index)

    def inverse_transform(self, scaled_values):
        """将标准化数据逆变换回原始尺度，用于规则计算"""
        if isinstance(scaled_values, np.ndarray):
            return scaled_values * self.original_stds + self.original_means
        return scaled_values * self.original_stds + self.original_means

# -------------------- 滑动窗口生成 --------------------
class TimeSeriesWindow:
    def __init__(self, window_size=64, stride=8):
        self.window_size = window_size
        self.stride = stride

    def create_windows(self, data):
        n_samples = data.shape[0]
        windows = []
        indices = []
        for i in range(0, n_samples - self.window_size + 1, self.stride):
            windows.append(data[i:i+self.window_size])
            indices.append(i)
        return np.array(windows), np.array(indices)

# ==================== 第二部分：双空间耦合图构建 ====================
class DualSpaceGraphBuilder:
    """
    构建物理-网络双空间图，总节点数 = 2 * n_features
    物理节点索引: 0 ~ n_features-1
    网络节点索引: n_features ~ 2*n_features-1
    """
    def __init__(self, n_features, corr_threshold=0.5):
        self.n_features = n_features
        self.corr_threshold = corr_threshold
        self.n_total = 2 * n_features

    def build(self, data_windows):
        """
        基于训练数据窗口计算相关性，构建三类边：
        1. 物理域边：物理节点之间的关联（基于皮尔逊相关系数）
        2. 网络域边：网络节点之间的全连接（或基于相关性）
        3. 跨域耦合边：每个物理节点连接其对应的网络节点
        返回 edge_index: (2, num_edges) 总边索引
        """
        # 计算特征间的相关系数矩阵
        n = self.n_features
        # 将所有窗口展平计算总体相关性
        flat = data_windows.reshape(-1, n)
        corr = np.corrcoef(flat.T)

        edges = []

        # 1. 物理域边（物理节点之间，去除自环）
        for i in range(n):
            for j in range(i+1, n):
                if abs(corr[i, j]) >= self.corr_threshold:
                    edges.append([i, j])
                    edges.append([j, i])

        # 2. 网络域边（同样基于相关系数，节点索引偏移 n）
        for i in range(n):
            for j in range(i+1, n):
                if abs(corr[i, j]) >= self.corr_threshold:
                    edges.append([i + n, j + n])
                    edges.append([j + n, i + n])

        # 3. 跨域耦合边（每个物理节点与其对应的网络节点相连）
        for i in range(n):
            edges.append([i, i + n])
            edges.append([i + n, i])

        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        print(f"双空间图构建完成：{self.n_total} 个节点, {edge_index.shape[1]} 条边")
        return edge_index

# ==================== 第三部分：GAT-LSTM 编码器模型 ====================
class GATLayer(nn.Module):
    """单头图注意力层（简化自 PyG）"""
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.a = nn.Linear(2 * out_dim, 1, bias=False)
        self.leaky_relu = nn.LeakyReLU(0.2)

    def forward(self, x, edge_index):
        # x: (N, in_dim)
        Wh = self.W(x)  # (N, out_dim)
        N = Wh.size(0)

        # 注意力系数
        src, tgt = edge_index[0], edge_index[1]
        edge_h = torch.cat([Wh[src], Wh[tgt]], dim=1)  # (E, 2*out_dim)
        e = self.leaky_relu(self.a(edge_h)).squeeze(-1)  # (E,)

        # 手动 softmax per target node
        alpha = torch.zeros_like(e)
        for t in tgt.unique():
            mask = tgt == t
            alpha[mask] = torch.softmax(e[mask], dim=0)

        # 消息聚合
        out = torch.zeros(N, Wh.size(1), device=x.device)
        out.index_add_(0, tgt, Wh[src] * alpha.unsqueeze(-1))
        return out

class GATEncoder(nn.Module):
    """多层 GAT 编码器"""
    def __init__(self, in_dim, hidden_dim, out_dim, num_layers=2, heads=None):
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(GATLayer(in_dim, hidden_dim))
        for _ in range(num_layers - 2):
            self.layers.append(GATLayer(hidden_dim, hidden_dim))
        self.layers.append(GATLayer(hidden_dim, out_dim))

    def forward(self, x, edge_index):
        for layer in self.layers:
            x = F.elu(layer(x, edge_index))
        return x

class DualSpaceGATLSTM(nn.Module):
    """
    双空间图注意力 + LSTM 编码器
    输入：窗口数据 (batch, window_size, n_features)
    输出：融合表示 (batch, hidden_dim * 2)，预测值、重构窗口
    """
    def __init__(self, n_features, window_size, hidden_dim=64, lstm_hidden=64):
        super().__init__()
        self.n_features = n_features
        self.window_size = window_size

        # 图编码器：将每个时间步的特征向量作为节点特征
        # 每个时间步的节点数为 2*n_features（物理+网络），特征为该时间步下的数值（需扩展）
        # 简便起见，我们将每个特征变量视为一个节点，节点特征为其时间序列（window_size维）
        # 因此图编码器输入为 (2*n_features, window_size) -> 输出 (2*n_features, hidden_dim)
        self.gat = GATEncoder(in_dim=window_size, hidden_dim=hidden_dim, out_dim=hidden_dim)

        # LSTM 编码器：处理原始时序
        self.lstm = nn.LSTM(input_size=n_features, hidden_size=lstm_hidden,
                            num_layers=2, batch_first=True, dropout=0.2)

        # 融合层
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2 + lstm_hidden, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, hidden_dim * 2)
        )

        # 预测器（下一个时间步的特征值）
        self.predictor = nn.Linear(hidden_dim * 2, n_features)
        # 重构解码器
        self.reconstructor = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim * 4),
            nn.ReLU(),
            nn.Linear(hidden_dim * 4, window_size * n_features)
        )

    def forward(self, x, edge_index):
        """
        x: (batch, window_size, n_features)
        edge_index: (2, num_edges) 双空间图的边
        """
        batch_size = x.size(0)
        n = self.n_features

        # --- 图编码 ---
        # 构建图输入：每个节点特征为对应变量在整个窗口上的序列 (2*n_features, window_size)
        # 物理节点特征：x 的转置 (n_features, window_size)
        # 网络节点特征：同样用 x 的转置（物理特征共享）
        phys_nodes = x.permute(0, 2, 1)  # (batch, n_features, window_size)
        net_nodes = phys_nodes.clone()
        graph_input = torch.cat([phys_nodes, net_nodes], dim=1)  # (batch, 2*n_features, window_size)

        # 对每个样本独立进行图卷积（效率考虑，循环处理）
        graph_feats = []
        for i in range(batch_size):
            node_feat = graph_input[i]  # (2*n_features, window_size)
            out = self.gat(node_feat, edge_index)
            # 全局池化（取物理节点和网络节点的平均表示）
            phys_pool = out[:n].mean(dim=0)  # (hidden_dim)
            net_pool = out[n:].mean(dim=0)
            combined = torch.cat([phys_pool, net_pool])  # (2*hidden_dim)
            graph_feats.append(combined)
        graph_feats = torch.stack(graph_feats, dim=0)  # (batch, 2*hidden_dim)

        # --- LSTM 编码 ---
        lstm_out, (h_n, c_n) = self.lstm(x)  # lstm_out: (batch, window_size, lstm_hidden)
        # 取最后时间步的隐藏状态
        lstm_feat = lstm_out[:, -1, :]  # (batch, lstm_hidden)

        # --- 融合 ---
        combined_feat = torch.cat([graph_feats, lstm_feat], dim=1)
        fused = self.fusion(combined_feat)

        # --- 预测与重构 ---
        prediction = self.predictor(fused)  # (batch, n_features)
        reconstruction = self.reconstructor(fused)
        reconstruction = reconstruction.view(-1, self.window_size, self.n_features)

        return prediction, reconstruction, fused

# ==================== 第四部分：训练与异常检测 ====================
def train_model(model, train_loader, val_loader, edge_index,
                epochs=50, lr=1e-3, patience=10):
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)
    criterion = nn.MSELoss()

    best_val_loss = float('inf')
    best_state = None
    patience_cnt = 0
    train_losses, val_losses = [], []

    edge_index = edge_index.to(device)

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            x = batch[0].to(device)  # (batch, window_size, n_features)
            optimizer.zero_grad()
            pred, recon, _ = model(x, edge_index)
            # 损失：预测损失（预测下一个时间步的值） + 重构损失
            # 目标预测值：取窗口下一个时间步的值（简化：最后一步作为下一个近似）
            target_pred = x[:, -1, :]
            loss_pred = criterion(pred, target_pred)
            loss_recon = criterion(recon, x)
            loss = loss_pred + loss_recon
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)
        train_losses.append(train_loss)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                x = batch[0].to(device)
                pred, recon, _ = model(x, edge_index)
                loss = criterion(pred, x[:, -1, :]) + criterion(recon, x)
                val_loss += loss.item()
        val_loss /= len(val_loader)
        val_losses.append(val_loss)

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = model.state_dict()
            patience_cnt = 0
        else:
            patience_cnt += 1
        if patience_cnt >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break
        if (epoch+1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")

    model.load_state_dict(best_state)
    return model, train_losses, val_losses

def compute_anomaly_scores(model, data_loader, edge_index):
    """计算联合异常分数（预测误差 + 重构误差）"""
    model.eval()
    scores = []
    edge_index = edge_index.to(device)
    with torch.no_grad():
        for batch in data_loader:
            x = batch[0].to(device)
            pred, recon, _ = model(x, edge_index)
            # 预测误差
            pred_err = torch.mean((pred - x[:, -1, :])**2, dim=1)
            # 重构误差
            recon_err = torch.mean((recon - x)**2, dim=[1,2])
            score = pred_err + recon_err
            scores.extend(score.cpu().numpy())
    return np.array(scores)

def find_threshold(scores_normal, contamination=0.05):
    return np.percentile(scores_normal, 100 * (1 - contamination))

# ==================== 第五部分：因果规则分类器 ====================
class CausalRuleClassifier:
    """
    利用工业因果知识规则区分良性异常与恶意异常
    规则基于水处理物理约束（简化版，适配 SWaT 变量）
    需要原始尺度的数据，因此接收逆标准化后的值
    """
    def __init__(self):
        self.params = {
            'max_flow': 100,          # 流量上限
            'min_flow': 0,
            'max_level_change': 5,    # 液位最大变化率
            'ph_range': (6.5, 8.5),
        }

    def apply_rules(self, point_raw):
        """
        point_raw: 单个时间点的原始值（numpy数组，长度=n_features）
        返回 (is_malicious, violated_rules)
        如果任一规则违反则判定为恶意异常
        """
        violated = []
        # 这里实现几个通用规则，具体变量索引需根据实际含义调整
        # 由于列名未知，这里使用近似索引，用户可根据实际列名修改
        # 示例：假设前几列包含流量、液位、pH等
        try:
            flow = point_raw[0] if len(point_raw) > 0 else 0
            level = point_raw[1] if len(point_raw) > 1 else 0
            ph = point_raw[2] if len(point_raw) > 2 else 7.0

            # 规则1：流量范围
            if not (self.params['min_flow'] <= flow <= self.params['max_flow']):
                violated.append('flow_range')

            # 规则2：液位范围（假设合理范围 0~1000）
            if not (0 <= level <= 1000):
                violated.append('level_range')

            # 规则3：pH范围
            if not (self.params['ph_range'][0] <= ph <= self.params['ph_range'][1]):
                violated.append('ph_range')

            # 可根据需要添加更多规则，例如流量与阀门开度的协调等
        except:
            pass

        return len(violated) > 0, violated

# ==================== 第六部分：评估指标 ====================
def compute_metrics(y_true, y_pred, window_end_indices, attack_start_time):
    tn, fp, fn, tp = 0, 0, 0, 0
    for t, p in zip(y_true, y_pred):
        if t == 0 and p == 0: tn += 1
        elif t == 0 and p == 1: fp += 1
        elif t == 1 and p == 0: fn += 1
        elif t == 1 and p == 1: tp += 1

    total = len(y_true)
    acc = (tp + tn) / total if total > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    # 攻击发现延迟：攻击开始后第一个被正确检测的窗口
    detection_delay = None
    for i in range(len(y_pred)):
        if window_end_indices[i] >= attack_start_time and y_pred[i] == 1:
            delay = window_end_indices[i] - attack_start_time
            detection_delay = delay
            break

    return acc, fpr, detection_delay

# ==================== 第七部分：主实验流程 ====================
def main_experiment(window_size=64, stride=8, epochs=50, batch_size=64):
    print("=" * 60)
    print(" 跨域耦合双空间图 + GAT-LSTM 实验")
    print("=" * 60)

    # ---------- 加载数据 ----------
    normal_df, attack_df = load_swat_data('Normal_v0.csv', 'Attack_v0.csv')
    n_features = normal_df.shape[1]

    # ---------- 预处理 ----------
    processor = SWaTDataProcessor()
    normal_clean = processor.fit(normal_df)
    normal_scaled = processor.transform(normal_clean).values
    attack_scaled = processor.transform(attack_df).values

    N_normal = len(normal_scaled)   # 正常样本数
    N_attack = len(attack_scaled)

    # 保存原始数据副本用于因果规则（逆变换）
    normal_raw = processor.inverse_transform(normal_scaled)
    attack_raw = processor.inverse_transform(attack_scaled)

    # ---------- 创建窗口 ----------
    window_maker = TimeSeriesWindow(window_size=window_size, stride=stride)
    normal_windows, normal_indices = window_maker.create_windows(normal_scaled)
    attack_windows, attack_indices = window_maker.create_windows(attack_scaled)

    # 训练/验证集划分（正常数据的前80%训练，后20%验证）
    split_idx = int(len(normal_windows) * 0.8)
    train_windows = normal_windows[:split_idx]
    val_windows = normal_windows[split_idx:]
    print(f"训练窗口数: {len(train_windows)}, 验证窗口数: {len(val_windows)}")

    # 构建双空间图（使用训练窗口）
    graph_builder = DualSpaceGraphBuilder(n_features=n_features, corr_threshold=0.5)
    edge_index = graph_builder.build(train_windows)

    # ---------- 准备 DataLoader ----------
    train_dataset = TensorDataset(torch.FloatTensor(train_windows))
    val_dataset = TensorDataset(torch.FloatTensor(val_windows))
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # 测试数据（正常全量 + 攻击全量）
    end_normal = normal_indices + window_size
    end_attack = attack_indices + window_size + N_normal
    test_windows = np.concatenate([normal_windows, attack_windows], axis=0)
    test_labels = np.hstack([np.zeros(len(normal_windows)),
                             np.ones(len(attack_windows))])
    window_end_indices = np.concatenate([end_normal, end_attack])

    test_dataset = TensorDataset(torch.FloatTensor(test_windows))
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # ---------- 初始化模型 ----------
    model = DualSpaceGATLSTM(n_features=n_features, window_size=window_size,
                             hidden_dim=64, lstm_hidden=64).to(device)
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    # ---------- 训练 ----------
    print("\n开始训练模型...")
    model, train_losses, val_losses = train_model(
        model, train_loader, val_loader, edge_index,
        epochs=epochs, lr=1e-3, patience=10
    )

    # ---------- 异常检测 ----------
    print("计算异常分数...")
    val_scores = compute_anomaly_scores(model, val_loader, edge_index)
    threshold = find_threshold(val_scores, contamination=0.05)
    print(f"异常阈值 (95%分位数): {threshold:.6f}")

    test_scores = compute_anomaly_scores(model, test_loader, edge_index)
    pred_binary = (test_scores > threshold).astype(int)

    # ---------- 传统指标 ----------
    precision = precision_score(test_labels, pred_binary, zero_division=0)
    recall = recall_score(test_labels, pred_binary, zero_division=0)
    f1 = f1_score(test_labels, pred_binary, zero_division=0)

    attack_start_time = N_normal
    acc, fpr, detection_delay = compute_metrics(
        test_labels, pred_binary, window_end_indices, attack_start_time
    )

    print("\n" + "=" * 60)
    print(" 模型性能指标")
    print("=" * 60)
    print(f"Precision:      {precision:.4f}")
    print(f"Recall:         {recall:.4f}")
    print(f"F1-Score:       {f1:.4f}")
    print(f"Accuracy:       {acc:.4f}")
    print(f"FPR (误报率):    {fpr:.4f}")
    if detection_delay is not None:
        print(f"首次发现延迟:    {detection_delay} 秒")
    else:
        print("首次发现延迟:    未检测到攻击")

    # ---------- 因果规则分类（基于原始数据） ----------
    print("\n" + "=" * 60)
    print(" 因果规则分类（良性/恶意异常）")
    print("=" * 60)
    classifier = CausalRuleClassifier()

    # 为每个被检测为异常的窗口分配类型
    anomalous_indices = np.where(pred_binary == 1)[0]
    benign_count = 0
    malicious_count = 0

    for idx in anomalous_indices:
        # 获取窗口结束时刻对应的原始数据点
        # 窗口结束索引对应的是 window_end_indices[idx]，它是全局样本索引
        global_idx = window_end_indices[idx] - 1  # 窗口最后一个样本点
        if global_idx < N_normal:
            # 正常区域的误报，无攻击，但我们也进行分类（将规则违反视为设备异常）
            raw_point = normal_raw[global_idx]
        else:
            raw_point = attack_raw[global_idx - N_normal]
        is_malicious, violated = classifier.apply_rules(raw_point)
        if is_malicious:
            malicious_count += 1
        else:
            benign_count += 1

    print(f"检测到的异常总数: {len(anomalous_indices)}")
    print(f"恶意异常（违反物理规则）: {malicious_count}")
    print(f"良性异常（满足物理规则）: {benign_count}")

    # ---------- 保存详细结果 ----------
    results_df = pd.DataFrame({
        'Window_End_Index': window_end_indices,
        'True_Label': test_labels,
        'Pred_Label': pred_binary,
        'Anomaly_Score': test_scores
    })
    results_df.to_csv('my_method_results.csv', index=False)
    print("\n详细结果已保存至 'my_method_results.csv'")

    return {
        'precision': precision, 'recall': recall, 'f1': f1,
        'acc': acc, 'fpr': fpr, 'detection_delay': detection_delay,
        'benign': benign_count, 'malicious': malicious_count
    }

if __name__ == "__main__":
    results = main_experiment(window_size=64, stride=8, epochs=50)