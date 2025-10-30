# 文件名: train_ablation_avg.py

import torch
import numpy as np
import random
import os
from gcn import gcn_env, SDSGN
from agent import TD3_Agent, ReplayBuffer



def main():
    # ===================================================================================
    # --- v5.0 消融实验：对称平均融合 ---
    # 所有超参数均与原始 train.py 保持一致
    seed = 400
    dataset = 'Cornell'
    num_episodes = 1000
    gnn_lr = 0.05
    weight_decay = 5e-4
    dropout_rate = 0.8
    static_gnn_layers = 4
    hidden_dim =128
    agent_lr = 5e-4
    rl_exploration_noise = 0.8
    reward_mode = 'loss_penalty'
    reward_alpha = 0.1
    batch_size =8
    patience = 1000
    # ===================================================================================

    print("\n--- Study Run: SDSGN ---")
    print(f"GNN Params: lr={gnn_lr}, wd={weight_decay}, dropout={dropout_rate}")
    print(f"Arch Params: layers={static_gnn_layers}, hidden_dim={hidden_dim}")

    # --- 初始化 ---
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # --- 环境和智能体初始化 ---
    env = gcn_env(
        dataset=dataset, lr=gnn_lr, weight_decay=weight_decay,
        static_layers=static_gnn_layers, hidden_dim=hidden_dim, dropout=dropout_rate,
        reward_mode=reward_mode, reward_alpha=reward_alpha
    )

    model = SDSGN(
        in_features=env.data.x.shape[1],
        hidden_dim=hidden_dim,
        out_features=env.data.y.max().item() + 1,
        static_layers=static_gnn_layers,
        dropout=dropout_rate
    ).to(env.device)
    env.model = model

    env.optimizer = torch.optim.Adam(env.model.parameters(), lr=gnn_lr, weight_decay=weight_decay)

    agent = TD3_Agent(
        state_dim=env.state_dim, action_dim=env.action_dim, max_action=5.0,
        a_lr=agent_lr, c_lr=agent_lr
    )
    replay_buffer = ReplayBuffer(env.state_dim, env.action_dim, max_size=2000)

    # --- 状态追踪 ---
    patience_counter = 0
    best_val_acc = 0
    test_acc_at_best_val = 0
    # <<< 新增: 用于追踪训练过程中出现的最高测试准确率 >>>
    best_test_acc_so_far = 0
    if not os.path.exists("models"): os.makedirs("models")

    # --- 混合训练主循环 ---
    for i_episode in range(num_episodes):
        batch_indexes_np = np.random.choice(env.train_indexes.cpu().numpy(), batch_size, replace=False)
        batch_indexes = torch.from_numpy(batch_indexes_np).to(env.device)
        state = env.data.x[batch_indexes].cpu().numpy()
        action = (
                agent.select_action(state)
                + np.random.normal(0, rl_exploration_noise, size=(batch_size, env.action_dim))
        ).clip(0, agent.max_action)
        next_state, reward, done, info = env.step(batch_indexes, action, agent)
        for i in range(batch_size):
            replay_buffer.add(state[i], action[i], reward, next_state[i], done)
        if i_episode > 10: agent.train(replay_buffer)

        val_acc = info['val_acc']
        current_test_acc = info['test_acc']
        print(
            f"Episode {i_episode + 1:03d}/{num_episodes} | Val Acc: {val_acc:.4f} | Test Acc: {current_test_acc:.4f} | Reward: {reward:.4f}")

        # 早停逻辑基于验证集，保持不变
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            test_acc_at_best_val = current_test_acc
            patience_counter = 0
            print(f"*** New best Val Acc! Saving model... Test Acc at this point: {test_acc_at_best_val:.4f} ***")
            torch.save(env.model.state_dict(), "models/best_avg_fusion_model.pth")
            agent.save("models/best_td3_agent_avg_fusion")
        else:
            patience_counter += 1

        # <<< 新增: 持续更新整个训练过程中的最高测试准确率 >>>
        if current_test_acc > best_test_acc_so_far:
            best_test_acc_so_far = current_test_acc
            # 这条打印信息可以帮助你实时观察到测试集峰值的出现
            print(f"    (New absolute best Test Acc observed: {best_test_acc_so_far:.4f})")

        if patience_counter >= patience:
            print(f"\nEarly stopping at episode {i_episode + 1}.")
            break

    # --- 最终测试 ---
    if best_val_acc > 0:
        print("\nLoading best model (based on validation set) for final test...")
        best_model_state = torch.load("models/best_avg_fusion_model.pth")

        final_test_model = SDSGN(
            in_features=env.data.x.shape[1], hidden_dim=hidden_dim, out_features=env.data.y.max().item() + 1,
            static_layers=static_gnn_layers, dropout=dropout_rate
        ).to(env.device)
        final_test_model.load_state_dict(best_model_state)
        env.model = final_test_model

        best_agent = TD3_Agent(state_dim=env.state_dim, action_dim=env.action_dim, max_action=5.0)
        best_agent.load("models/best_td3_agent_avg_fusion")

        final_test_acc = env.final_test(best_agent)

        # <<< 修改: 输出更详细的最终结果报告 >>>
        print(f"\n-------------------------------------------------------------")
        print(f"         Final Result for ADEPT w/ Average Fusion          ")
        print(f"-------------------------------------------------------------")
        print(f"Best Validation Accuracy during training:                 {best_val_acc:.4f}")
        print(f"Test Acc of Best-Validation-Model (Standard Result):      {final_test_acc:.6f}")
        print(f"Absolute Best Test Accuracy during training (Peak Result):  {best_test_acc_so_far:.6f}")
        print(f"-------------------------------------------------------------")
        print("\n* Note: 'Standard Result' is the academically preferred metric for evaluation.")
        print(f"* 'Peak Result' represents the highest potential shown during training.")

    else:
        print("No best model was saved during training.")


if __name__ == "__main__":
    main()