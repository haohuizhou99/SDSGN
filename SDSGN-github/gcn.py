import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Linear, LayerNorm, ModuleList
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops
import torch_geometric.transforms as T
from utils import get_dataset, set_train_val_test_split

# ---------------------------------------------------------------------------

class ONGNNConv(MessagePassing):
    def __init__(self, tm_net, tm_norm, hidden_channel, **kwargs):
        super(ONGNNConv, self).__init__(aggr='mean', **kwargs)
        self.tm_net, self.tm_norm, self.hidden_channel, self.add_self_loops = tm_net, tm_norm, hidden_channel, True
        self.device = next(self.tm_net.parameters()).device

    def forward(self, x, edge_index, last_tm_signal):
        if self.add_self_loops: edge_index, _ = add_self_loops(edge_index, num_nodes=x.size(0))
        m = self.propagate(edge_index, x=x)
        tm_signal_raw = F.softmax(self.tm_net(torch.cat((x, m), dim=1)), dim=-1)
        tm_signal_raw = torch.cumsum(tm_signal_raw, dim=-1)
        tm_signal_raw = last_tm_signal + (1 - last_tm_signal) * tm_signal_raw
        chunk_size = self.tm_net.out_features
        tm_signal = tm_signal_raw.repeat_interleave(repeats=int(self.hidden_channel / chunk_size), dim=1)
        out = x * tm_signal + m * (1 - tm_signal)
        return self.tm_norm(out), tm_signal_raw


class GatedGNN(nn.Module):
    def __init__(self, in_features, hidden_features, out_features, num_layers=5, dropout=0.5):
        super().__init__()
        self.num_layers, self.dropout_p = num_layers, dropout
        self.linear_in, self.norm_in = Linear(in_features, hidden_features), LayerNorm(hidden_features)
        self.convs, self.tm_nets, self.tm_norms = ModuleList(), ModuleList(), ModuleList()
        for _ in range(num_layers):
            self.tm_nets.append(Linear(2 * hidden_features, 16))
            self.tm_norms.append(LayerNorm(hidden_features))
            self.convs.append(
                ONGNNConv(tm_net=self.tm_nets[-1], tm_norm=self.tm_norms[-1], hidden_channel=hidden_features))
        self.linear_out = Linear(hidden_features, hidden_features)

    def forward(self, x, edge_index):
        x = F.relu(self.norm_in(self.linear_in(x)))
        x = F.dropout(x, p=self.dropout_p, training=self.training)
        tm_signal = x.new_zeros(self.tm_nets[0].out_features)
        for i in range(self.num_layers):
            x, tm_signal = self.convs[i](x, edge_index, tm_signal)
            x = F.relu(x)
        return self.linear_out(x)


class Net(nn.Module):
    def __init__(self, nfeat, nhid, dropout=0.5):
        super(Net, self).__init__()
        self.l1, self.bn1 = Linear(nfeat, nhid), nn.BatchNorm1d(nhid)
        self.l2, self.dropout = Linear(nhid, nhid), dropout

    def forward(self, x):
        x = F.relu(self.bn1(self.l1(x)))
        return self.l2(F.dropout(x, self.dropout, training=self.training))


# ---------------------------------------------------------------------------
# --- 消融实验模型: ADEPT w/ Average Fusion ---
# ---------------------------------------------------------------------------

class SDSGN(nn.Module):
    """
    消融实验模型：使用对称的平均融合策略。

    这个版本移除了门控机制(gate_linear)，转而使用简单的逐元素平均来
    融合静态路径和动态路径的输出，旨在验证自适应门控的有效性。
    """

    def __init__(self, in_features, hidden_dim, out_features, static_layers=5, dropout=0.5):
        super().__init__()
        # 静态路径和动态路径的定义保持不变
        self.static_path = GatedGNN(in_features, hidden_dim, hidden_dim, num_layers=static_layers, dropout=dropout)
        self.dynamic_path_mlp = Net(in_features, hidden_dim, dropout=dropout)

        # --- 消融改动 ---
        # 移除了原有的门控线性层: self.gate_linear = nn.Linear(hidden_dim * 2, hidden_dim)

        # 最终分类器保持不变
        self.final_classifier = nn.Linear(hidden_dim, out_features)

    def forward(self, x, edge_index, aggregated_features, batch_indexes):
        # 1. 静态路径输出 (与原版一致)
        h_static_all_nodes = self.static_path(x, edge_index)
        h_static = h_static_all_nodes[batch_indexes]

        # 2. 动态路径输出 (与原版一致)
        h_dynamic = self.dynamic_path_mlp(aggregated_features)

        # --- 消融改动 ---
        # 3. 融合机制：从门控融合改为平均融合
        # 原版门控融合逻辑:
        #   gate_input = torch.cat([h_static, h_dynamic], dim=1)
        #   gate = torch.sigmoid(self.gate_linear(gate_input))
        #   h_fused = gate * h_static + (1 - gate) * h_dynamic

        # 新版平均融合逻辑:
        h_fused = (h_static + h_dynamic) * 0.5

        # 4. 最终分类 (与原版一致)
        output = self.final_classifier(h_fused)
        return F.log_softmax(output, dim=1)

# --- v5.0: 混合训练环境 ---
class gcn_env:
    # 1. 修改 __init__ 方法以接收新参数
    def __init__(self, dataset='Cora', lr=0.005, weight_decay=5e-4, static_layers=5, hidden_dim=64, dropout=0.6,
                 reward_mode='original', reward_alpha=0.1):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dataset_obj = get_dataset(dataset)
        data = dataset_obj.data.to(self.device)
        self.data = data
        n_class = self.data.y.max().item() + 1
        num_nodes = self.data.x.shape[0]
        self.data = set_train_val_test_split(0, self.data, int(num_nodes * 0.2),
                                             int((num_nodes * 0.4) / n_class) if n_class > 0 else 20)
        self.train_indexes = torch.where(self.data.train_mask)[0]
        self.val_indexes = torch.where(self.data.val_mask)[0]
        self.test_indexes = torch.where(self.data.test_mask)[0]

        self.model = SDSGN(in_features=self.data.x.shape[1], hidden_dim=hidden_dim, out_features=n_class,
                                static_layers=static_layers, dropout=dropout).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.state_dim, self.action_dim = self.data.x.shape[1], 1

        # 存储奖励机制参数
        self.reward_mode = reward_mode
        self.reward_alpha = reward_alpha
        # 为 'delta_acc' 模式初始化上一步的验证准确率
        self.last_val_acc = 0.0

        self.init_k_hop_features(max_hop=8)

    def init_k_hop_features(self, max_hop):
        print("Pre-calculating k-hop features...")
        self.feature_list = [self.data.x]
        transform = T.Compose([T.ToSparseTensor(), T.GCNNorm()])
        normalized_data = transform(self.data.clone())
        current_features = self.data.x
        for i in range(max_hop):
            current_features = normalized_data.adj_t @ current_features
            self.feature_list.append(current_features)
        print(f"Pre-calculation for {max_hop}-hop features finished.")

    def agg(self, actions, indexes):
        input_feature = []
        if isinstance(indexes, torch.Tensor):
            indexes_list = indexes.tolist()
        else:
            indexes_list = indexes
        for k, i in enumerate(indexes_list):
            action_val = np.clip(actions[k][0], 0, len(self.feature_list) - 1.001)
            hop = int(action_val)
            alpha = action_val - hop
            fea = (1 - alpha) * self.feature_list[hop][i].unsqueeze(0) + alpha * self.feature_list[hop + 1][
                i].unsqueeze(0)
            input_feature.append(fea)
        return torch.cat(input_feature, dim=0)

    # 2. 修改 step 方法以实现新的奖励计算逻辑
    def step(self, batch_indexes, actions, agent):
        # --- 监督学习部分 (GNN训练) ---
        aggregated_features = self.agg(actions, batch_indexes)
        self.model.train()
        self.optimizer.zero_grad()
        output = self.model(self.data.x, self.data.edge_index, aggregated_features, batch_indexes)
        loss = F.nll_loss(output, self.data.y[batch_indexes])  # GNN的训练损失
        loss.backward()
        self.optimizer.step()

        # --- 评估部分 (使用当前agent的确定性策略) ---
        self.model.eval()
        with torch.no_grad():
            # --- 在验证集上评估 ---
            val_states = self.data.x[self.val_indexes].cpu().numpy()
            val_actions = agent.select_action(val_states)
            val_agg_features = self.agg(val_actions, self.val_indexes)
            val_output = self.model(self.data.x, self.data.edge_index, val_agg_features, self.val_indexes)
            pred_val = val_output.max(1)[1]
            val_acc = pred_val.eq(self.data.y[self.val_indexes]).sum().item() / len(self.val_indexes)

            # --- 在测试集上评估 ---
            test_states = self.data.x[self.test_indexes].cpu().numpy()
            test_actions = agent.select_action(test_states)
            test_agg_features = self.agg(test_actions, self.test_indexes)
            test_output = self.model(self.data.x, self.data.edge_index, test_agg_features, self.test_indexes)
            pred_test = test_output.max(1)[1]
            test_acc = pred_test.eq(self.data.y[self.test_indexes]).sum().item() / len(self.test_indexes)

        # --- 新的奖励计算逻辑 ---
        if self.reward_mode == 'loss_penalty':
            # 模式1: 验证准确率 - alpha * 训练损失
            reward = val_acc - self.reward_alpha * loss.item()
        elif self.reward_mode == 'delta_acc':
            # 模式2: 验证准确率的变化量
            reward = val_acc - self.last_val_acc
            self.last_val_acc = val_acc  # 更新上一步的准确率
        else:  # 'original' 或其他默认情况
            # 原始模式: 直接使用验证准确率
            reward = val_acc

        next_state = self.data.x[batch_indexes].cpu().numpy()
        done = True
        info = {"val_acc": val_acc, "test_acc": test_acc}
        return next_state, reward, done, info

    def final_test(self, agent):
        # final_test方法现在与step中的评估逻辑完全一致，保证了最终结果的公正性
        self.model.eval()
        with torch.no_grad():
            test_states = self.data.x[self.test_indexes].cpu().numpy()
            test_actions = agent.select_action(test_states)
            test_agg_features = self.agg(test_actions, self.test_indexes)
            test_output = self.model(self.data.x, self.data.edge_index, test_agg_features, self.test_indexes)
            pred = test_output.max(1)[1]
            test_acc = pred.eq(self.data.y[self.test_indexes]).sum().item() / len(self.test_indexes)
        return test_acc