import os
import random
import math
import numpy as np
import pandas as pd
from scipy.linalg import fractional_matrix_power
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, HeteroConv
from torch_geometric.data import HeteroData, Data
from torch.utils.data import DataLoader, Dataset, TensorDataset


# =====================
# Set random seed and device
# =====================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(17)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# =====================
# Improved LapRLS pre-screening module
# =====================
class LapRLSModel:
    def __init__(self, drug_s1, target_s1, drug_s2, target_s2, A, pair_index, eps=1e-6):
        self.drug_s1 = np.array(drug_s1, dtype=float)
        self.target_s1 = np.array(target_s1, dtype=float)
        self.drug_s2 = np.array(drug_s2, dtype=float)
        self.target_s2 = np.array(target_s2, dtype=float)
        self.A = np.array(A, dtype=float)
        self.pair_index = pair_index
        self.eps = eps

    def linear_fusion(self, w1=0.5, w2=0.5):
        self.S_drug = w1 * self.drug_s1 + w2 * self.drug_s2
        self.S_target = w1 * self.target_s1 + w2 * self.target_s2

    def normalize_similarity_matrix(self, add_eps=True):
        def normalize(S):
            row_sum = np.sum(S, axis=1)
            if add_eps:
                row_sum += self.eps
            D_inv_sqrt = np.diag(1.0 / np.sqrt(row_sum))
            return D_inv_sqrt @ S @ D_inv_sqrt

        self.S_nor_drug = normalize(self.S_drug)
        self.S_nor_target = normalize(self.S_target)

    def compute_interaction_predictor(self, p1=0.1, p2=0.1, reg=1e-5):
        def laplacian(S_nor):
            row_sum = np.sum(S_nor, axis=1)
            D = np.diag(row_sum)
            L = D - S_nor
            return L

        Ld = laplacian(self.S_nor_drug)
        Lt = laplacian(self.S_nor_target)

        n_d = self.S_nor_drug.shape[0]
        n_t = self.S_nor_target.shape[0]

        A = self.A
        try:
            M_d = self.S_nor_drug + p1 * (Ld @ self.S_nor_drug) + reg * np.eye(n_d)
            inv_Md = np.linalg.inv(M_d)
        except np.linalg.LinAlgError:
            inv_Md = np.linalg.pinv(M_d)

        try:
            M_t = self.S_nor_target + p2 * (Lt @ self.S_nor_target) + reg * np.eye(n_t)
            inv_Mt = np.linalg.inv(M_t)
        except np.linalg.LinAlgError:
            inv_Mt = np.linalg.pinv(M_t)

        F_drug = self.S_nor_drug @ (inv_Md @ A)
        F_target = self.S_nor_target @ (inv_Mt @ A.T)
        self.F = ((F_drug + F_target.T) / 2).flatten()

    def run(self):
        self.linear_fusion()
        self.normalize_similarity_matrix()
        self.compute_interaction_predictor()
        return pd.DataFrame(self.F, index=self.pair_index, columns=['pre'])


# =====================
# Autoencoder: for nonlinear dimensionality reduction
# =====================
class DeepAutoencoder(nn.Module):
    def __init__(self, input_dim, bottleneck_dim, hidden_dims=[512, 256], dropout=0.2):
        super(DeepAutoencoder, self).__init__()
        enc_layers = []
        prev = input_dim
        for h in hidden_dims:
            enc_layers.append(nn.Linear(prev, h))
            enc_layers.append(nn.ReLU())
            enc_layers.append(nn.Dropout(dropout))
            prev = h
        enc_layers.append(nn.Linear(prev, bottleneck_dim))
        self.encoder = nn.Sequential(*enc_layers)

        dec_layers = []
        prev = bottleneck_dim
        for h in reversed(hidden_dims):
            dec_layers.append(nn.Linear(prev, h))
            dec_layers.append(nn.ReLU())
            dec_layers.append(nn.Dropout(dropout))
            prev = h
        dec_layers.append(nn.Linear(prev, input_dim))
        self.decoder = nn.Sequential(*dec_layers)

    def forward(self, x):
        z = self.encoder(x)
        recon = self.decoder(z)
        return recon, z


def train_autoencoder(features_np, bottleneck_dim, device=DEVICE,
                      epochs=200, batch_size=64, lr=1e-3, weight_decay=1e-5, patience=20):
    x = torch.tensor(features_np, dtype=torch.float)
    dataset = TensorDataset(x)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    input_dim = features_np.shape[1]
    hidden_dims = [max(min(512, input_dim), 64), max(min(256, input_dim // 2), 32)]
    model = DeepAutoencoder(input_dim=input_dim, bottleneck_dim=bottleneck_dim,
                            hidden_dims=hidden_dims).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    best_loss = float('inf')
    counter = 0

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        for (batch_x,) in loader:
            batch_x = batch_x.to(device)
            optimizer.zero_grad()
            recon, _ = model(batch_x)
            loss = loss_fn(recon, batch_x)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * batch_x.size(0)
        epoch_loss /= len(dataset)

        if epoch_loss < best_loss - 1e-6:
            best_loss = epoch_loss
            counter = 0
        else:
            counter += 1

        if epoch % 10 == 0:
            print(f"[AE] Epoch {epoch:03d} | Recon Loss: {epoch_loss:.6f}")

        if counter >= patience:
            print(f"[AE] Early stopping at epoch {epoch}")
            break

    model.eval()
    with torch.no_grad():
        all_x = torch.tensor(features_np, dtype=torch.float).to(device)
        _, z = model(all_x)
        z_np = z.cpu().numpy()
    return z_np


# =====================
# Heterogeneous graph construction function
# =====================
def build_hetero_graph(drug_feat, target_feat, pair_index, labels, drug_ids, target_ids):
    data = HeteroData()

    # add node features
    data['drug'].x = torch.tensor(drug_feat, dtype=torch.float)
    data['target'].x = torch.tensor(target_feat, dtype=torch.float)

    # create mapping dictionaries
    drug2idx = {d: i for i, d in enumerate(drug_ids)}
    target2idx = {t: i for i, t in enumerate(target_ids)}

    # collect positive and negative sample edges
    pos_edges, neg_edges = [], []
    all_pairs = []
    all_labels = []

    for pid, label in zip(pair_index, labels):
        drug, target = pid.split('-')
        if drug in drug2idx and target in target2idx:
            d_idx, t_idx = drug2idx[drug], target2idx[target]
            edge = [d_idx, t_idx]

            if label == 1:
                pos_edges.append(edge)
            else:
                neg_edges.append(edge)

            all_pairs.append((d_idx, t_idx))
            all_labels.append(label)

    # add positive edges (bidirectional)
    if pos_edges:
        pos_edge_index = torch.tensor(pos_edges, dtype=torch.long).t().contiguous()
        data['drug', 'interacts', 'target'].edge_index = pos_edge_index
        rev_pos_edges = [[v, u] for u, v in pos_edges]
        rev_pos_edge_index = torch.tensor(rev_pos_edges, dtype=torch.long).t().contiguous()
        data['target', 'rev_interacts', 'drug'].edge_index = rev_pos_edge_index

    # add negative edges (bidirectional)
    if neg_edges:
        neg_edge_index = torch.tensor(neg_edges, dtype=torch.long).t().contiguous()
        data['drug', 'no_interact', 'target'].edge_index = neg_edge_index
        rev_neg_edges = [[v, u] for u, v in neg_edges]
        rev_neg_edge_index = torch.tensor(rev_neg_edges, dtype=torch.long).t().contiguous()
        data['target', 'rev_no_interact', 'drug'].edge_index = rev_neg_edge_index

    return data, drug2idx, target2idx, all_pairs, all_labels


# =====================
# Heterogeneous GraphSAGE model
# =====================
class HeteroGraphSAGE(nn.Module):
    def __init__(self, drug_feat_dim, target_feat_dim, hidden_dim=128, num_layers=3, dropout=0.3):
        super().__init__()
        self.convs = nn.ModuleList()
        self.num_layers = num_layers
        self.dropout = dropout

        # initial linear transforms for drugs and targets
        self.drug_lin = nn.Linear(drug_feat_dim, hidden_dim)
        self.target_lin = nn.Linear(target_feat_dim, hidden_dim)

        # heterogeneous convolution layers
        for _ in range(num_layers):
            conv = HeteroConv({
                ('drug', 'interacts', 'target'): SAGEConv((-1, -1), hidden_dim),
                ('target', 'rev_interacts', 'drug'): SAGEConv((-1, -1), hidden_dim),
                ('drug', 'no_interact', 'target'): SAGEConv((-1, -1), hidden_dim),
                ('target', 'rev_no_interact', 'drug'): SAGEConv((-1, -1), hidden_dim),
            }, aggr='mean')
            self.convs.append(conv)

        # Pair-level predictor
        pair_in = hidden_dim * 4
        self.mlp = nn.Sequential(
            nn.Linear(pair_in, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, x_dict, edge_index_dict, pairs):
        # initial feature transforms
        x_dict['drug'] = F.relu(self.drug_lin(x_dict['drug']))
        x_dict['target'] = F.relu(self.target_lin(x_dict['target']))

        # message passing
        for conv in self.convs:
            x_dict = conv(x_dict, edge_index_dict)
            x_dict = {key: F.relu(x) for key, x in x_dict.items()}
            x_dict = {key: F.dropout(x, p=self.dropout, training=self.training)
                      for key, x in x_dict.items()}

        # handle pairs
        u_idx = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=x_dict['drug'].device)
        v_idx = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=x_dict['target'].device)

        hu = x_dict['drug'][u_idx]
        hv = x_dict['target'][v_idx]

        # combine pair features
        pair_feat = torch.cat([hu, hv, torch.abs(hu - hv), hu * hv], dim=1)
        logits = self.mlp(pair_feat).squeeze(1)
        return logits


# =====================
# Early stopping utility
# =====================
class EarlyStopping:
    def __init__(self, patience=10, mode='max'):
        self.patience = patience
        self.mode = mode
        self.best = None
        self.counter = 0

    def step(self, metric):
        if self.best is None:
            self.best = metric
            return False
        if (self.mode == 'max' and metric > self.best) or (self.mode == 'min' and metric < self.best):
            self.best = metric
            self.counter = 0
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience


# =====================
# Training and evaluation pipeline
# =====================
def train_hetero_model(data, pairs, labels, test_ratio=0.3, batch_size=128,
                       epochs=200, lr=1e-3, weight_decay=1e-5, patience=20):
    # split train/test sets
    idx = np.arange(len(pairs))
    idx_train, idx_test = train_test_split(idx, test_size=test_ratio, stratify=labels, random_state=42)

    train_pairs = [pairs[i] for i in idx_train]
    test_pairs = [pairs[i] for i in idx_test]
    train_labels = torch.tensor([labels[i] for i in idx_train], dtype=torch.float)
    test_labels = torch.tensor([labels[i] for i in idx_test], dtype=torch.float)

    # compute class weight
    pos = train_labels.sum().item()
    neg = len(train_labels) - pos
    pos_weight = (neg / (pos + 1e-8)) if pos > 0 else 1.0

    # initialize model
    drug_feat_dim = data['drug'].x.shape[1]
    target_feat_dim = data['target'].x.shape[1]
    model = HeteroGraphSAGE(drug_feat_dim, target_feat_dim).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=DEVICE))

    data = data.to(DEVICE)
    train_labels = train_labels.to(DEVICE)
    test_labels = test_labels.to(DEVICE)

    earlystop = EarlyStopping(patience=patience, mode='max')

    # training loop
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0

        # train in batches
        for i in range(0, len(train_pairs), batch_size):
            batch_pairs = train_pairs[i:i + batch_size]
            batch_labels = train_labels[i:i + batch_size]

            optimizer.zero_grad()
            logits = model(data.x_dict, data.edge_index_dict, batch_pairs)
            loss = loss_fn(logits, batch_labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(batch_labels)

        # validation
        model.eval()
        with torch.no_grad():
            logits_test = model(data.x_dict, data.edge_index_dict, test_pairs)
            probs = torch.sigmoid(logits_test).cpu().numpy()
            pred_labels = (probs >= 0.5).astype(int)
            true = test_labels.cpu().numpy()

            auc = roc_auc_score(true, probs) if len(np.unique(true)) > 1 else 0.5
            acc = accuracy_score(true, pred_labels)
            f1 = f1_score(true, pred_labels, zero_division=0)

        scheduler.step(auc)

        if epoch % 10 == 0:
            print(f"Epoch {epoch:03d} | Loss: {epoch_loss / len(train_pairs):.6f} | AUC: {auc:.4f} | F1: {f1:.4f}")

        if earlystop.step(auc):
            print(f"Early stopping at epoch {epoch}")
            break

    # final evaluation
    model.eval()
    with torch.no_grad():
        logits_test = model(data.x_dict, data.edge_index_dict, test_pairs)
        probs = torch.sigmoid(logits_test).cpu().numpy()
        pred_labels = (probs >= 0.5).astype(int)
        true = test_labels.cpu().numpy()

        auc = roc_auc_score(true, probs) if len(np.unique(true)) > 1 else 0.5
        acc = accuracy_score(true, pred_labels)
        precision = precision_score(true, pred_labels, zero_division=0)
        recall = recall_score(true, pred_labels, zero_division=0)
        f1 = f1_score(true, pred_labels, zero_division=0)

        print("\n===== Test Metrics =====")
        print(f"AUC: {auc:.4f}")
        print(f"ACC: {acc:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")

    return model


# =====================
# Predict unlabeled samples
# =====================
def predict_unlabeled(model, data, drug2idx, target2idx, labeled_pairs):
    # generate all possible drug-target pairs
    all_pairs = []
    for d_idx in range(len(drug2idx)):
        for t_idx in range(len(target2idx)):
            all_pairs.append((d_idx, t_idx))

    # filter already labeled pairs
    unlabeled_pairs = [p for p in all_pairs if p not in labeled_pairs]

    # batch prediction
    model.eval()
    results = []
    batch_size = 2048

    with torch.no_grad():
        for i in range(0, len(unlabeled_pairs), batch_size):
            batch = unlabeled_pairs[i:i + batch_size]
            probs = torch.sigmoid(model(data.x_dict, data.edge_index_dict, batch)).cpu().numpy()

            for (d_idx, t_idx), prob in zip(batch, probs):
                drug_name = list(drug2idx.keys())[d_idx]
                target_name = list(target2idx.keys())[t_idx]
                results.append({'Drug_ID': drug_name, 'Target_ID': target_name,
                                'Predicted_Prob': float(prob)})

    return pd.DataFrame(results)


# =====================
# Main pipeline
# =====================
if __name__ == '__main__':
    # load data
    from data_processing.data_load import load_data

    lap_data = load_data('data/nr.xlsx')
    lap_model = LapRLSModel(*lap_data)
    pred_df = lap_model.run()
    pred_df = pred_df.dropna()

    # select positive and negative samples
    total = len(pred_df)
    top_k = max(1, int(total * 0.10))
    bottom_k = max(1, int(total * 0.10))
    pred_df_sorted = pred_df.sort_values('pre', ascending=False)

    selected_df = pd.concat([
        pred_df_sorted.head(top_k).assign(label=1),
        pred_df_sorted.tail(bottom_k).assign(label=0)
    ])
    os.makedirs('./output', exist_ok=True)
    selected_df.to_excel("./output/labeled_map_nr.xlsx", index=True)

    # load feature data
    df_drug1 = pd.read_excel("./data/nr.xlsx", sheet_name='drug_s1', index_col=0)
    df_drug2 = pd.read_excel("./data/nr.xlsx", sheet_name='drug_s2', index_col=0)
    df_target1 = pd.read_excel("./data/nr.xlsx", sheet_name='target_s1', index_col=0)
    df_target2 = pd.read_excel("./data/nr.xlsx", sheet_name='target_s2', index_col=0)

    drug_feature = np.array(df_drug1) + np.array(df_drug2)
    target_feature = np.array(df_target1) + np.array(df_target2)
    drug_ids = np.array(df_drug1.index)
    target_ids = np.array(df_target1.index)

    # dimensionality reduction
    unified_dim = min(32, drug_feature.shape[0], drug_feature.shape[1],
                      target_feature.shape[0], target_feature.shape[1])

    print(f"Autoencoder reducing drug features {drug_feature.shape} -> {unified_dim}")
    drug_feature_ae = train_autoencoder(drug_feature, unified_dim)

    print(f"Autoencoder reducing target features {target_feature.shape} -> {unified_dim}")
    target_feature_ae = train_autoencoder(target_feature, unified_dim)

    # normalization
    drug_feature_ae = (drug_feature_ae - drug_feature_ae.mean(0)) / (drug_feature_ae.std(0) + 1e-8)
    target_feature_ae = (target_feature_ae - target_feature_ae.mean(0)) / (target_feature_ae.std(0) + 1e-8)

    # build heterogeneous graph
    data, drug2idx, target2idx, pairs, labels = build_hetero_graph(
        drug_feature_ae, target_feature_ae,
        selected_df.index, selected_df['label'].values,
        drug_ids, target_ids
    )

    # train model
    model = train_hetero_model(data, pairs, labels)

    # predict unlabeled samples
    labeled_set = set(pairs)
    unlabeled_results = predict_unlabeled(model, data, drug2idx, target2idx, labeled_set)
    unlabeled_results.to_excel('./output/hetero_unlabeled_predictions_nr.xlsx', index=False)

    print('Predictions saved to ./output/hetero_unlabeled_predictions_nr.xlsx')
