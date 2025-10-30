import argparse
import torch.nn.functional as F
import numpy as np
import torch
import os
import torch_geometric.transforms as T
from ogb.nodeproppred import  PygNodePropPredDataset
from torch_geometric.datasets import Planetoid, Amazon, Coauthor, Actor, WikipediaNetwork, WebKB
import scipy.io
from torch_geometric.data import Data, InMemoryDataset

DATA_PATH = 'data'


def evaluate_policy(env, model, render, turns=5):
    scores = 0
    for j in range(turns):
        s, done, ep_r, steps = env.reset2(), False, 0, 0
        while not done:
            steps += 1
            # Take deterministic actions at test time
            a = model.select_action(s)
            a = a.reshape(-1, 1)

            s_prime, r, done, info = env.step2(a)
            if (done and steps != 5):
                done = False
            else:
                done = True

            ep_r += r
            s = s_prime
            if render: env.render()

        scores += ep_r
    return scores / turns


def str2bool(v):
    '''transfer str to bool for argparse'''
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'True', 'true', 'TRUE', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'False', 'false', 'FALSE', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


# reward engineering for better training
def Reward_adapter(r, EnvIdex):
    # For Pendulum-v0
    if EnvIdex == 0:
        r = (r + 8) / 8

    # For LunarLander
    elif EnvIdex == 1:
        if r <= -100: r = -10

    # For BipedalWalker
    elif EnvIdex == 4 or EnvIdex == 5:
        if r <= -100: r = -1
    return r


def get_dataset(name: str, use_lcc: bool = True) -> InMemoryDataset:
    """
    根据名称加载PyTorch Geometric支持的各种图数据集
    """
    path = os.path.join(DATA_PATH, name)
    if name in ['CiteSeer', 'Cora', 'PubMed']:
        dataset = Planetoid(path, name)
        use_lcc = False
    elif name in ['Computers','Photo']:
        # 修复：创建名称映射字典
        amazon_mapping = {
            'Computers': 'computers',
            'Photo': 'photo'
        }
        amazon_name = amazon_mapping[name]
        dataset = Amazon(path, amazon_name)
    elif name in ['Chameleon', 'Squirrel']:
        dataset = WikipediaNetwork(path, geom_gcn_preprocess=True, name=name,
                                   transform=T.Compose([T.NormalizeFeatures(), T.ToSparseTensor()]))
    elif name in ['Cornell', 'Texas', 'Wisconsin']:
        dataset = WebKB(root=path, name=name, transform=T.Compose([T.NormalizeFeatures(), T.ToSparseTensor()]))
    elif name in ['Actor']:
        dataset = Actor(path, transform=T.Compose([T.NormalizeFeatures(), T.ToSparseTensor()]))
    elif name in { 'physics', 'CS'}:
        dataset = Coauthor(path, name)
    elif name in { 'ogbn-arxiv'}:
        dataset = PygNodePropPredDataset(name=name, root=path)
    else:
        raise Exception('Unknown dataset.', name)

    if use_lcc:
        lcc = get_largest_connected_component(dataset)
        x_new = dataset.data.x[lcc]
        y_new = dataset.data.y[lcc]

        row, col = dataset.data.edge_index.numpy()
        edges = [[i, j] for i, j in zip(row, col) if i in lcc and j in lcc]
        edges = remap_edges(edges, get_node_mapper(lcc))

        data = Data(
            x=x_new,
            edge_index=torch.LongTensor(edges),
            y=y_new,
            train_mask=torch.zeros(y_new.size()[0], dtype=torch.bool),
            test_mask=torch.zeros(y_new.size()[0], dtype=torch.bool),
            val_mask=torch.zeros(y_new.size()[0], dtype=torch.bool)
        )
        dataset.data = data

    return dataset


def get_component(dataset: InMemoryDataset, start: int = 0) -> set:
    visited_nodes = set()
    queued_nodes = set([start])
    row, col = dataset.data.edge_index.numpy()
    while queued_nodes:
        current_node = queued_nodes.pop()
        visited_nodes.update([current_node])
        neighbors = col[np.where(row == current_node)[0]]
        neighbors = [n for n in neighbors if n not in visited_nodes and n not in queued_nodes]
        queued_nodes.update(neighbors)
    return visited_nodes


def get_largest_connected_component(dataset: InMemoryDataset) -> np.ndarray:
    remaining_nodes = set(range(dataset.data.x.shape[0]))
    comps = []
    while remaining_nodes:
        start = min(remaining_nodes)
        comp = get_component(dataset, start)
        comps.append(comp)
        remaining_nodes = remaining_nodes.difference(comp)
    return np.array(list(comps[np.argmax(list(map(len, comps)))]))


def remap_edges(edges: list, mapper: dict) -> list:
    row = [e[0] for e in edges]
    col = [e[1] for e in edges]
    row = list(map(lambda x: mapper[x], row))
    col = list(map(lambda x: mapper[x], col))
    return [row, col]


def get_node_mapper(lcc: np.ndarray) -> dict:
    mapper = {}
    counter = 0
    for node in lcc:
        mapper[node] = counter
        counter += 1
    return mapper


def set_train_val_test_split(
        seed: int,
        data: Data,
        num_development: int = 1500,
        num_per_class: int = 20) -> Data:
    """
    为数据集创建训练、验证和测试集的掩码(mask)
    """
    num_nodes = data.y.shape[0]
    development_idx = np.arange(num_nodes)

    rnd_state = np.random.RandomState(seed)

    val_idx = rnd_state.choice(development_idx, num_development, replace=False)

    train_idx = []
    for c in range(data.y.max() + 1):
        class_idx = np.where(data.y.cpu() == c)[0]
        if len(class_idx) < num_per_class:
            train_idx.extend(class_idx)
        else:
            train_idx.extend(rnd_state.choice(class_idx, num_per_class, replace=False))

    test_idx = [i for i in development_idx if i not in val_idx and i not in train_idx]

    def get_mask(idx):
        mask = torch.zeros(num_nodes, dtype=torch.bool)
        mask[idx] = 1
        return mask

    data.train_mask = get_mask(train_idx)
    data.val_mask = get_mask(val_idx)
    data.test_mask = get_mask(test_idx)

    return data