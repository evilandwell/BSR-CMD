"""Shared-prototype-guided cross-modal mutual distillation with five losses."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import numpy as np

from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics import normalized_mutual_info_score

from scipy.optimize import linear_sum_assignment

import json
import matplotlib.pyplot as plt

from dis_config import DistillationConfig

from tqdm import tqdm

import time


class ImageProjector(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=512):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.bn = nn.BatchNorm1d(hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.use_residual = input_dim == output_dim
        if self.use_residual:
            # 同维CLIP空间从恒等映射开始，避免随机投影破坏预训练结构。
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        projected = self.fc2(self.relu(self.bn(self.fc1(x))))
        if self.use_residual:
            projected = x + projected
        return F.normalize(projected, dim=1)


class TextProjector(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=512):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.bn = nn.BatchNorm1d(hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.use_residual = input_dim == output_dim
        if self.use_residual:
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        projected = self.fc2(self.relu(self.bn(self.fc1(x))))
        if self.use_residual:
            projected = x + projected
        return F.normalize(projected, dim=1)


class DeepClusterClassifier(nn.Module):
    def __init__(self, input_dim, n_clusters, hidden_dim=256, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.bn = nn.BatchNorm1d(hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, n_clusters)

    def forward(self, x):
        feat = self.dropout(self.relu(self.bn(self.fc1(x))))   # [N, 256]
        logits = self.fc2(feat)                                  # [N, K]
        return feat, logits


class ClusteringGuidedMutualDistillation:

    def __init__(self, image_dim, text_dim, config):

        self.config = config
        self.random_seed = getattr(config, 'RANDOM_SEED', 42)
        np.random.seed(self.random_seed)
        torch.manual_seed(self.random_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_seed)
        self.n_clusters = config.N_CLUSTERS
        self.temperature = config.TEMPERATURE
        configured_common_dim = int(getattr(config, 'V2_COMMON_DIM', 0))
        self.common_dim = (
            image_dim if configured_common_dim <= 0 and image_dim == text_dim
            else (configured_common_dim if configured_common_dim > 0 else 256)
        )
        if self.n_clusters < 2:
            raise ValueError("N_CLUSTERS 必须至少为 2")
        if self.temperature <= 0:
            raise ValueError("TEMPERATURE 必须大于 0")

        # 损失权重（V2尺度修复）
        self.lambda_align = getattr(config, 'V2_LAMBDA_ALIGN', 1.0)
        self.lambda_mutual = getattr(config, 'LAMBDA_MUTUAL', 0.5)
        self.lambda_pseudo = 0.3
        self.lambda_entropy = 0.5  # 熵正则化权重, 防止在线NN聚类坍塌

        self.center_momentum_init = 0.5
        self.center_momentum_final = 0.95
        self.center_momentum_warmup = 30  # 前30轮从0.5过渡到0.95

        # 互蒸馏温度
        self.mutual_temperature = getattr(config, 'MUTUAL_TEMPERATURE', 0.5)
        if self.mutual_temperature <= 0:
            raise ValueError("MUTUAL_TEMPERATURE 必须大于 0")
        self.balance_temperature = getattr(
            config, 'V2_BALANCE_TEMPERATURE', 0.1)
        self.assignment_temperature = getattr(
            config, 'V2_ASSIGNMENT_TEMPERATURE', 0.2)
        self.lambda_assignment_consistency = getattr(
            config, 'V2_LAMBDA_ASSIGNMENT_CONSISTENCY', 0.2)
        self.contrastive_chunk_size = getattr(
            config, 'V2_CONTRASTIVE_CHUNK_SIZE', 2048)
        self.false_negative_start_epoch = int(getattr(
            config, 'V2_FALSE_NEGATIVE_START_EPOCH', 10))
        self.false_negative_min_reliability = float(getattr(
            config, 'V2_FALSE_NEGATIVE_MIN_RELIABILITY', 0.2))
        self.reliability_floor = float(getattr(
            config, 'V2_RELIABILITY_FLOOR', 0.05))
        self.log_interval = getattr(config, 'V2_LOG_INTERVAL', 10)
        self.kmeans_n_init = getattr(config, 'V2_KMEANS_N_INIT', 10)
        self.kmeans_max_iter = getattr(config, 'V2_KMEANS_MAX_ITER', 300)

        # 在线聚类参数
        self.grad_clip_norm = 5.0

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        print(f"使用设备: {self.device}")
        print(f"Tier 1 优化: 余弦LR | 中心动量调度 | 损失权重调优")
        print(f"  align={self.lambda_align}, pseudo={self.lambda_pseudo}, "
              f"mutual={self.lambda_mutual}, balance={self.lambda_entropy}")
        print(f"  balance_T={self.balance_temperature}, "
              f"assignment_T={self.assignment_temperature}, "
              f"λ_assign={self.lambda_assignment_consistency}, "
              f"InfoNCE chunk={self.contrastive_chunk_size}")
        print(
            f"  公共空间={self.common_dim}, 共享原型={self.n_clusters}, "
            f"假负样本屏蔽起始轮={self.false_negative_start_epoch + 1}")

        # Projectors
        self.image_projector = ImageProjector(
            image_dim, self.common_dim).to(self.device)
        self.text_projector = TextProjector(
            text_dim, self.common_dim).to(self.device)

        # DeepCluster Classifiers
        self.cluster_classifier_img = DeepClusterClassifier(
            self.common_dim, self.n_clusters,
            hidden_dim=self.common_dim).to(self.device)
        self.cluster_classifier_txt = DeepClusterClassifier(
            self.common_dim, self.n_clusters,
            hidden_dim=self.common_dim).to(self.device)

        # Optimizer
        self.optimizer = torch.optim.Adam([
            {'params': self.image_projector.parameters(), 'lr': config.LEARNING_RATE},
            {'params': self.text_projector.parameters(), 'lr': config.LEARNING_RATE},
            {'params': self.cluster_classifier_img.parameters(), 'lr': config.LEARNING_RATE * 2},
            {'params': self.cluster_classifier_txt.parameters(), 'lr': config.LEARNING_RATE * 2},
        ])

        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=config.EPOCHS, eta_min=1e-6)

        self.history = []
        self.img_tensor = None
        self.txt_tensor = None
        self.epoch = 0
        self._previous_consensus_assignments = None

        # 图像与文本共用一套公共空间原型，簇编号不会独立漂移。
        self.shared_prototypes = None  # [K, common_dim]
        self.last_image_reliability = None
        self.last_text_reliability = None

    def _get_center_momentum(self):
        """前期0.5快速适应, 线性过渡到0.95稳定"""
        t = min(1.0, self.epoch / self.center_momentum_warmup)
        return self.center_momentum_init + t * (
            self.center_momentum_final - self.center_momentum_init
        )

    def contrastive_loss(self, features_a, features_b,
                         cluster_assignments=None,
                         cluster_reliability=None):
        """双向InfoNCE；稳定后屏蔽同一伪簇中的非配对假负样本。"""
        norm_a = F.normalize(features_a, dim=1)
        norm_b = F.normalize(features_b, dim=1)

        def directional_loss(queries, keys):
            sample_count = len(queries)

            def masked_cross_entropy(logits, start, end):
                if cluster_assignments is not None:
                    row_clusters = cluster_assignments[start:end, None]
                    column_clusters = cluster_assignments[None, :]
                    false_negative_mask = row_clusters.eq(column_clusters)
                    if cluster_reliability is not None:
                        reliable_rows = (
                            cluster_reliability[start:end, None]
                            >= self.false_negative_min_reliability)
                        reliable_columns = (
                            cluster_reliability[None, :]
                            >= self.false_negative_min_reliability)
                        false_negative_mask &= (
                            reliable_rows & reliable_columns)
                    row_ids = torch.arange(
                        end - start, device=logits.device)
                    positive_ids = torch.arange(
                        start, end, device=logits.device)
                    false_negative_mask[row_ids, positive_ids] = False
                    logits = logits.masked_fill(
                        false_negative_mask,
                        -torch.finfo(logits.dtype).max)
                labels = torch.arange(start, end, device=logits.device)
                return F.cross_entropy(logits, labels, reduction='sum')

            if sample_count <= self.contrastive_chunk_size:
                logits = queries @ keys.T / self.temperature
                return masked_cross_entropy(
                    logits, 0, sample_count) / sample_count

            total = queries.new_zeros(())
            for start in range(0, sample_count,
                               self.contrastive_chunk_size):
                end = min(start + self.contrastive_chunk_size,
                          sample_count)

                def chunk_cross_entropy(query_tensor, key_tensor,
                                        chunk_start=start, chunk_end=end):
                    logits = (
                        query_tensor[chunk_start:chunk_end]
                        @ key_tensor.T / self.temperature
                    )
                    return masked_cross_entropy(
                        logits, chunk_start, chunk_end)

                # 反向传播时重算分块logits，避免保留完整N×N矩阵。
                total = total + checkpoint(
                    chunk_cross_entropy, queries, keys,
                    use_reentrant=False)
            return total / sample_count

        return (directional_loss(norm_a, norm_b)
                + directional_loss(norm_b, norm_a)) / 2

    def _init_centers(self, features_np):
        kmeans = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_seed,
            n_init=self.kmeans_n_init,
            max_iter=self.kmeans_max_iter)
        kmeans.fit(features_np)
        centers = torch.tensor(
            kmeans.cluster_centers_, dtype=torch.float32, device=self.device)
        return F.normalize(centers, dim=1)

    @torch.no_grad()
    def _update_centers(self, features, assignments, old_centers, momentum):
        new_centers = torch.zeros_like(old_centers)
        for c in range(self.n_clusters):
            mask = (assignments == c)
            if mask.sum() > 0:
                new_c = features[mask].mean(dim=0)
                if torch.norm(old_centers[c]) < 1e-6:
                    new_centers[c] = new_c
                else:
                    new_centers[c] = (momentum * old_centers[c]
                                      + (1 - momentum) * new_c)
            else:
                new_centers[c] = old_centers[c]
        return F.normalize(new_centers, dim=1)

    def mutual_distill_loss(self, img_logits, txt_logits):
        """双向蒸馏；T²补偿避免高温把梯度缩得过小。"""
        T = self.mutual_temperature
        img_lp = F.log_softmax(img_logits / T, dim=1)
        img_p = F.softmax(img_logits / T, dim=1)
        txt_lp = F.log_softmax(txt_logits / T, dim=1)
        txt_p = F.softmax(txt_logits / T, dim=1)
        img_from_txt = F.kl_div(
            img_lp, txt_p.detach(), reduction='batchmean') * (T ** 2)
        txt_from_img = F.kl_div(
            txt_lp, img_p.detach(), reduction='batchmean') * (T ** 2)
        return (img_from_txt + txt_from_img) / 2, img_from_txt, txt_from_img

    def _prototype_logits(self, features, temperature):
        return (
            F.normalize(features, dim=1)
            @ F.normalize(self.shared_prototypes.detach(), dim=1).T
        ) / temperature

    def _prototype_probabilities(self, features, temperature=None):
        temperature = (
            self.assignment_temperature
            if temperature is None else temperature)
        return F.softmax(
            self._prototype_logits(features, temperature), dim=1)

    def _modality_reliability(self, probabilities):
        """以归一化预测熵估计每个样本的无标签模态可靠性。"""
        entropy = -(
            probabilities
            * torch.log(probabilities.clamp_min(1e-8))
        ).sum(dim=1, keepdim=True)
        max_entropy = np.log(self.n_clusters)
        reliability = 1.0 - entropy / max(max_entropy, 1e-8)
        return reliability.clamp(
            min=self.reliability_floor, max=1.0)

    def _reliability_weighted_fusion(self, img_features, txt_features):
        img_prob = self._prototype_probabilities(img_features)
        txt_prob = self._prototype_probabilities(txt_features)
        img_reliability = self._modality_reliability(img_prob)
        txt_reliability = self._modality_reliability(txt_prob)
        denominator = (
            img_reliability + txt_reliability).clamp_min(1e-8)
        fused = F.normalize(
            (img_reliability * img_features
             + txt_reliability * txt_features) / denominator,
            dim=1)
        return fused, img_reliability, txt_reliability

    def entropy_regularization(self, img_features, txt_features):
        """在共享原型上约束两个模态的批级边际分配。"""
        def balance_loss(features):
            probabilities = self._prototype_probabilities(
                features, self.balance_temperature)
            marginal = probabilities.mean(dim=0)
            return (
                marginal
                * torch.log(marginal * self.n_clusters + 1e-8)
            ).sum()

        return (balance_loss(img_features)
                + balance_loss(txt_features)) / 2

    def assignment_consistency_loss(self, img_features, txt_features):
        """直接对齐最终公共表示在共享原型上的软分配。"""
        img_scores = self._prototype_logits(
            img_features, self.assignment_temperature)
        txt_scores = self._prototype_logits(
            txt_features, self.assignment_temperature)
        img_log_prob = F.log_softmax(img_scores, dim=1)
        txt_log_prob = F.log_softmax(txt_scores, dim=1)
        img_prob = img_log_prob.exp()
        txt_prob = txt_log_prob.exp()
        return (
            F.kl_div(
                img_log_prob, txt_prob.detach(), reduction='batchmean')
            + F.kl_div(
                txt_log_prob, img_prob.detach(), reduction='batchmean')
        ) / 2

    def _cluster_occupancy(self, assignments):
        """返回硬分配占用率，用于区分软均衡与真实硬簇均衡。"""
        counts = torch.bincount(
            assignments, minlength=self.n_clusters).float()
        fractions = counts / counts.sum().clamp_min(1.0)
        return {
            'min_fraction': fractions.min().item(),
            'max_fraction': fractions.max().item(),
            'empty_clusters': int((counts == 0).sum().item()),
        }

    def train_step(self):
        # 公共空间投影特征
        img_proj = self.image_projector(self.img_tensor)
        txt_proj = self.text_projector(self.txt_tensor)

        # 不再detach：伪标签和互蒸馏梯度可直接更新最终使用的投影器。
        _, img_logits = self.cluster_classifier_img(img_proj)
        _, txt_logits = self.cluster_classifier_txt(txt_proj)

        # 共享原型上的可靠性加权共识伪标签
        with torch.no_grad():
            img_proto_prob = self._prototype_probabilities(img_proj)
            txt_proto_prob = self._prototype_probabilities(txt_proj)
            img_reliability = self._modality_reliability(img_proto_prob)
            txt_reliability = self._modality_reliability(txt_proto_prob)
            reliability_sum = (
                img_reliability + txt_reliability).clamp_min(1e-8)
            consensus_prob = (
                img_reliability * img_proto_prob
                + txt_reliability * txt_proto_prob
            ) / reliability_sum
            consensus_assign = consensus_prob.argmax(dim=1)

        # 两个模态共同更新唯一的共享原型
        mom = self._get_center_momentum()
        fused_for_centers = F.normalize(
            (img_reliability * img_proj.detach()
             + txt_reliability * txt_proj.detach())
            / reliability_sum,
            dim=1)
        self.shared_prototypes = self._update_centers(
            fused_for_centers, consensus_assign,
            self.shared_prototypes, mom)

        # 公共空间对齐；共享原型稳定后屏蔽同簇假负样本
        false_negative_labels = (
            consensus_assign
            if self.epoch >= self.false_negative_start_epoch else None)
        false_negative_reliability = (
            torch.maximum(img_reliability, txt_reliability).squeeze(1)
            if false_negative_labels is not None else None)
        align_loss_raw = self.contrastive_loss(
            img_proj, txt_proj, false_negative_labels,
            false_negative_reliability)
        # 单个双向InfoNCE的随机基线为log(N)。
        align_scale = max(np.log(len(self.img_tensor)), 1.0)
        align_loss = align_loss_raw / align_scale

        # 共享共识伪标签 → 分类器与投影器
        pseudo_img_loss = F.cross_entropy(
            img_logits, consensus_assign, label_smoothing=0.1)
        pseudo_txt_loss = F.cross_entropy(
            txt_logits, consensus_assign, label_smoothing=0.1)
        pseudo_loss = (pseudo_img_loss + pseudo_txt_loss) / 2

        # 互蒸馏损失 → 分类器
        mutual_loss, mutual_img_from_txt, mutual_txt_from_img = \
            self.mutual_distill_loss(img_logits, txt_logits)

        # 熵正则化(防坍塌)
        entropy_loss = self.entropy_regularization(img_proj, txt_proj)

        # 中心分配一致性（直接修复两模态硬簇漂移）
        assignment_loss = self.assignment_consistency_loss(
            img_proj, txt_proj)

        img_assign = img_proto_prob.argmax(dim=1)
        txt_assign = txt_proto_prob.argmax(dim=1)
        img_occupancy = self._cluster_occupancy(img_assign)
        txt_occupancy = self._cluster_occupancy(txt_assign)
        hard_assignment_agreement = (
            img_assign == txt_assign).float().mean().item()

        # 汇总
        total_loss = (
            self.lambda_align * align_loss
            + self.lambda_pseudo * pseudo_loss
            + self.lambda_mutual * mutual_loss
            + self.lambda_entropy * entropy_loss
            + self.lambda_assignment_consistency * assignment_loss
        )

        self.optimizer.zero_grad()
        total_loss.backward()
        # 梯度裁剪：防止align_loss主导的梯度冲垮其他信号
        torch.nn.utils.clip_grad_norm_(
            list(self.image_projector.parameters())
            + list(self.text_projector.parameters())
            + list(self.cluster_classifier_img.parameters())
            + list(self.cluster_classifier_txt.parameters()),
            self.grad_clip_norm
        )
        self.optimizer.step()

        return {
            'total': total_loss.item(),
            'align': align_loss.item(),
            'align_raw': align_loss_raw.item(),
            # Retain zero-valued fields for existing history readers.
            'cls_cluster': 0.0,
            'proj_cluster': 0.0,
            'pseudo': pseudo_loss.item(),
            'pseudo_img': pseudo_img_loss.item(),
            'pseudo_txt': pseudo_txt_loss.item(),
            'mutual': mutual_loss.item(),
            'mutual_img_from_txt': mutual_img_from_txt.item(),
            'mutual_txt_from_img': mutual_txt_from_img.item(),
            'consist': 0.0,
            'entropy': entropy_loss.item(),
            'assignment_consistency': assignment_loss.item(),
            'weighted_align': self.lambda_align * align_loss.item(),
            'weighted_cls_cluster': 0.0,
            'weighted_proj_cluster': 0.0,
            'weighted_pseudo': self.lambda_pseudo * pseudo_loss.item(),
            'weighted_mutual': self.lambda_mutual * mutual_loss.item(),
            'weighted_consist': 0.0,
            'weighted_entropy': self.lambda_entropy * entropy_loss.item(),
            'weighted_assignment_consistency': (
                self.lambda_assignment_consistency
                * assignment_loss.item()),
            'img_min_cluster_fraction': img_occupancy['min_fraction'],
            'img_max_cluster_fraction': img_occupancy['max_fraction'],
            'img_empty_clusters': img_occupancy['empty_clusters'],
            'txt_min_cluster_fraction': txt_occupancy['min_fraction'],
            'txt_max_cluster_fraction': txt_occupancy['max_fraction'],
            'txt_empty_clusters': txt_occupancy['empty_clusters'],
            'hard_assignment_agreement': hard_assignment_agreement,
            'target_cluster_fraction': 1.0 / self.n_clusters,
        }

    @torch.no_grad()
    def _evaluate_training_state(self, true_labels=None):
        """评估在线状态；真实标签只用于报告，不参与训练或早停。"""
        model_states = (
            self.image_projector.training,
            self.text_projector.training,
            self.cluster_classifier_img.training,
            self.cluster_classifier_txt.training,
        )
        self.image_projector.eval()
        self.text_projector.eval()
        self.cluster_classifier_img.eval()
        self.cluster_classifier_txt.eval()
        try:
            img_proj = self.image_projector(self.img_tensor)
            txt_proj = self.text_projector(self.txt_tensor)
            img_prob = self._prototype_probabilities(img_proj)
            txt_prob = self._prototype_probabilities(txt_proj)
            img_reliability = self._modality_reliability(img_prob)
            txt_reliability = self._modality_reliability(txt_prob)
            consensus_scores = (
                img_reliability * img_prob
                + txt_reliability * txt_prob)
            img_assign = img_prob.argmax(dim=1).cpu().numpy()
            txt_assign = txt_prob.argmax(dim=1).cpu().numpy()
            consensus_assign = consensus_scores.argmax(dim=1).cpu().numpy()
            if self._previous_consensus_assignments is None:
                consensus_change_fraction = 1.0
            else:
                consensus_change_fraction = float(np.mean(
                    consensus_assign
                    != self._previous_consensus_assignments))
            self._previous_consensus_assignments = consensus_assign.copy()

            fused, _, _ = self._reliability_weighted_fusion(
                img_proj, txt_proj)

            fused_np = fused.cpu().numpy()
            kmeans = KMeans(
                n_clusters=self.n_clusters,
                random_state=self.random_seed,
                n_init=self.kmeans_n_init,
                max_iter=self.kmeans_max_iter)
            fused_clusters = kmeans.fit_predict(fused_np)
            metrics = {
                'consensus_change_fraction': consensus_change_fraction,
            }

            if true_labels is None:
                return metrics

            labels = np.asarray(true_labels)

            def assignment_metrics(assignments, prefix):
                return {
                    f'{prefix}_acc': cluster_accuracy(labels, assignments),
                    f'{prefix}_ari': adjusted_rand_score(labels, assignments),
                    f'{prefix}_nmi': normalized_mutual_info_score(
                        labels, assignments),
                }

            metrics.update(assignment_metrics(img_assign, 'online_img'))
            metrics.update(assignment_metrics(txt_assign, 'online_txt'))
            metrics.update(assignment_metrics(
                consensus_assign, 'online_consensus'))
            metrics.update(assignment_metrics(fused_clusters, 'fused_kmeans'))
            return metrics
        finally:
            self.image_projector.train(model_states[0])
            self.text_projector.train(model_states[1])
            self.cluster_classifier_img.train(model_states[2])
            self.cluster_classifier_txt.train(model_states[3])

    @torch.no_grad()
    def get_online_clusters(self):
        """返回训练所得中心的图像、文本和跨模态共识硬分配。"""
        if self.img_tensor is None or self.txt_tensor is None:
            raise RuntimeError("请先调用 train()")
        model_states = (
            self.image_projector.training,
            self.text_projector.training,
            self.cluster_classifier_img.training,
            self.cluster_classifier_txt.training,
        )
        self.image_projector.eval()
        self.text_projector.eval()
        self.cluster_classifier_img.eval()
        self.cluster_classifier_txt.eval()
        try:
            img_proj = self.image_projector(self.img_tensor)
            txt_proj = self.text_projector(self.txt_tensor)
            img_prob = self._prototype_probabilities(img_proj)
            txt_prob = self._prototype_probabilities(txt_proj)
            img_reliability = self._modality_reliability(img_prob)
            txt_reliability = self._modality_reliability(txt_prob)
            return {
                'image': img_prob.argmax(dim=1).cpu().numpy(),
                'text': txt_prob.argmax(dim=1).cpu().numpy(),
                'consensus': (
                    img_reliability * img_prob
                    + txt_reliability * txt_prob
                ).argmax(dim=1).cpu().numpy(),
            }
        finally:
            self.image_projector.train(model_states[0])
            self.text_projector.train(model_states[1])
            self.cluster_classifier_img.train(model_states[2])
            self.cluster_classifier_txt.train(model_states[3])

    def train(self, image_features, text_features, true_labels=None):

        print("\n开始训练...")

        image_features = np.asarray(image_features, dtype=np.float32)
        text_features = np.asarray(text_features, dtype=np.float32)
        if image_features.ndim != 2 or text_features.ndim != 2:
            raise ValueError("image_features 和 text_features 必须是二维数组")
        if len(image_features) != len(text_features):
            raise ValueError("图像与文本特征的样本数必须一致")
        if true_labels is not None and len(true_labels) != len(image_features):
            raise ValueError("真实标签数必须与特征样本数一致")
        if len(image_features) < self.n_clusters:
            raise ValueError("样本数不能少于聚类数")
        if not (np.isfinite(image_features).all()
                and np.isfinite(text_features).all()):
            raise ValueError("输入特征包含 NaN 或无穷值")

        torch.manual_seed(self.random_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_seed)

        # 允许安全地重复调用 train，避免沿用上一次的 EMA 和历史。
        self.history = []
        self._previous_consensus_assignments = None
        self.image_projector.train()
        self.text_projector.train()
        self.cluster_classifier_img.train()
        self.cluster_classifier_txt.train()

        image_features = image_features / (
            np.linalg.norm(image_features, axis=1, keepdims=True) + 1e-8)
        text_features = text_features / (
            np.linalg.norm(text_features, axis=1, keepdims=True) + 1e-8)

        self.img_tensor = torch.tensor(image_features).float().to(self.device)
        self.txt_tensor = torch.tensor(text_features).float().to(self.device)

        # 一次性、确定性的共享原型KMeans初始化
        # 不经过随机分类器；所有含Dropout的分类器均处于eval模式。
        self.image_projector.eval()
        self.text_projector.eval()
        self.cluster_classifier_img.eval()
        self.cluster_classifier_txt.eval()
        with torch.no_grad():
            init_img_proj = self.image_projector(self.img_tensor)
            init_txt_proj = self.text_projector(self.txt_tensor)
            init_fused = F.normalize(
                (init_img_proj + init_txt_proj) / 2, dim=1)
        self.shared_prototypes = self._init_centers(
            init_fused.cpu().numpy())
        self.image_projector.train()
        self.text_projector.train()
        self.cluster_classifier_img.train()
        self.cluster_classifier_txt.train()

        print(f"  共享原型中心: {self.shared_prototypes.shape}")

        start_time = time.time()

        pbar = tqdm(range(self.config.EPOCHS), desc="训练进度", ncols=170)

        for epoch in pbar:
            self.epoch = epoch
            losses = self.train_step()
            current_epoch = epoch + 1
            should_log = (
                current_epoch % self.log_interval == 0
                or current_epoch == self.config.EPOCHS)
            self.history.append(losses)
            self.scheduler.step()

            if should_log:
                pbar.set_postfix({
                    'Total': f"{losses['total']:.4f}",
                    'Align': f"{losses['align']:.4f}",
                    'Pseudo': f"{losses['pseudo']:.4f}",
                })
                tqdm.write(
                    f"Epoch {epoch + 1:3d}/{self.config.EPOCHS} | "
                    f"Total: {losses['total']:.4f} | "
                    f"Align: {losses['align']:.4f} | "
                    f"Pseudo: {losses['pseudo']:.4f} | "
                    f"Mutual: {losses['mutual']:.4f} | "
                    f"Entropy: {losses['entropy']:.3e} | "
                    f"Assign: {losses['assignment_consistency']:.4f}"
                )

        elapsed = time.time() - start_time
        pbar.close()
        print(f"\n训练完成! 耗时: {elapsed:.1f}秒")

    def get_distilled_features(self, image_features, text_features):
        print("\n提取蒸馏特征...")
        image_features = np.asarray(image_features, dtype=np.float32)
        text_features = np.asarray(text_features, dtype=np.float32)
        if image_features.ndim != 2 or text_features.ndim != 2:
            raise ValueError("image_features 和 text_features 必须是二维数组")
        if len(image_features) != len(text_features):
            raise ValueError("图像与文本特征的样本数必须一致")
        image_features = image_features / (
            np.linalg.norm(image_features, axis=1, keepdims=True) + 1e-8)
        text_features = text_features / (
            np.linalg.norm(text_features, axis=1, keepdims=True) + 1e-8)
        img_tensor = torch.tensor(image_features).float().to(self.device)
        txt_tensor = torch.tensor(text_features).float().to(self.device)
        projector_modes = (self.image_projector.training,
                           self.text_projector.training)
        self.image_projector.eval()
        self.text_projector.eval()
        try:
            with torch.no_grad():
                img_common = self.image_projector(img_tensor)
                txt_common = self.text_projector(txt_tensor)
                fused, img_reliability, txt_reliability = \
                    self._reliability_weighted_fusion(
                        img_common, txt_common)
                self.last_image_reliability = (
                    img_reliability.squeeze(1).cpu().numpy())
                self.last_text_reliability = (
                    txt_reliability.squeeze(1).cpu().numpy())
        finally:
            self.image_projector.train(projector_modes[0])
            self.text_projector.train(projector_modes[1])
        return fused.cpu().numpy()


def cluster_accuracy(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("y_true 和 y_pred 必须是一维数组")
    if len(y_true) != len(y_pred):
        raise ValueError("y_true 和 y_pred 的长度必须一致")
    if len(y_true) == 0:
        raise ValueError("不能评估空标签数组")

    _, true_ids = np.unique(y_true, return_inverse=True)
    _, pred_ids = np.unique(y_pred, return_inverse=True)
    cm = np.zeros((true_ids.max() + 1, pred_ids.max() + 1), dtype=np.int64)
    np.add.at(cm, (true_ids, pred_ids), 1)
    row_ind, col_ind = linear_sum_assignment(cm.max() - cm)
    return cm[row_ind, col_ind].sum() / len(y_true)


def evaluate_clustering(
    features, true_labels, n_clusters, random_seed=42, n_init=10, max_iter=300
):
    features = np.asarray(features)
    true_labels = np.asarray(true_labels)
    if features.ndim != 2:
        raise ValueError("features 必须是二维数组")
    if len(features) != len(true_labels):
        raise ValueError("特征数与真实标签数必须一致")
    if len(features) < n_clusters:
        raise ValueError("样本数不能少于聚类数")
    if not np.isfinite(features).all():
        raise ValueError("待评估特征包含 NaN 或无穷值")
    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=random_seed,
        n_init=n_init,
        max_iter=max_iter)
    clusters = kmeans.fit_predict(features)
    ari = adjusted_rand_score(true_labels, clusters)
    nmi = normalized_mutual_info_score(true_labels, clusters)
    acc = cluster_accuracy(np.array(true_labels), clusters)
    return clusters, ari, nmi, acc


def plot_loss_curve(history, save_path):
    epochs = np.arange(1, len(history) + 1)
    figure, axes = plt.subplots(2, 1, figsize=(14, 11), sharex=True)

    raw_series = (
        ('align', 'Align'),
        ('pseudo', 'Pseudo'),
        ('mutual', 'Mutual'),
        ('entropy', 'Balance'),
        ('assignment_consistency', 'Assignment Consistency'),
    )
    axes[0].plot(epochs, [h['total'] for h in history],
                 label='Total (weighted sum)', linewidth=2)
    for key, label in raw_series:
        axes[0].plot(epochs, [h[key] for h in history],
                     label=label, linewidth=1)
    axes[0].set_title('Raw losses')
    axes[0].set_ylabel('Loss')
    axes[0].legend(ncol=3)
    axes[0].grid(True, alpha=0.3)

    weighted_series = (
        ('weighted_align', 'Align'),
        ('weighted_pseudo', 'Pseudo'),
        ('weighted_mutual', 'Mutual'),
        ('weighted_entropy', 'Balance'),
        ('weighted_assignment_consistency', 'Assignment Consistency'),
    )
    for key, label in weighted_series:
        values = np.maximum([h[key] for h in history], 1e-8)
        axes[1].plot(epochs, values, label=label, linewidth=1.2)
    axes[1].set_yscale('log')
    axes[1].set_title('Weighted loss contributions (log scale)')
    axes[1].set_ylabel('Weighted loss')
    axes[1].legend(ncol=3)
    axes[1].grid(True, alpha=0.3, which='both')

    axes[1].set_xlabel('Epoch')

    figure.suptitle(
        'V2 Scale-Balanced Online Clustering Losses', y=0.995)
    figure.tight_layout(rect=(0, 0, 1, 0.98), h_pad=2.0)
    figure.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(figure)
    print(f"损失曲线已保存: {save_path}")


def main():
    config = DistillationConfig()
    print("\n加载数据...")
    text_vectors = np.load(config.TEXT_VECTOR_FILE)['text_vectors']
    image_features = np.load(config.IMAGE_FEATURE_FILE)

    with open(config.TEXT_DESC_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)
    true_labels = [item['true_label_index'] for item in data['results']]

    n = min(len(image_features), len(text_vectors), len(true_labels), config.NUM_SAMPLES)
    image_features = image_features[:n]
    text_vectors = text_vectors[:n]
    true_labels = true_labels[:n]
    print(f"数据加载完成: {n} 样本")

    distiller = ClusteringGuidedMutualDistillation(
        image_features.shape[1], text_vectors.shape[1], config)
    distiller.train(image_features, text_vectors, true_labels=true_labels)

    print("\n评估聚类结果...")
    combined_features = distiller.get_distilled_features(image_features, text_vectors)
    clusters, ari, nmi, acc = evaluate_clustering(
        combined_features,
        true_labels,
        config.N_CLUSTERS,
        random_seed=config.RANDOM_SEED,
        n_init=config.V2_KMEANS_N_INIT,
        max_iter=config.V2_KMEANS_MAX_ITER)
    # 保持结果文件向后兼容，但命令行只展示一个最终 Fused KMeans 结果。
    online_clusters = distiller.get_online_clusters()

    def assignment_metrics(assignments):
        return (
            cluster_accuracy(true_labels, assignments),
            adjusted_rand_score(true_labels, assignments),
            normalized_mutual_info_score(true_labels, assignments),
        )

    img_acc, img_ari, img_nmi = assignment_metrics(
        online_clusters['image'])
    txt_acc, txt_ari, txt_nmi = assignment_metrics(
        online_clusters['text'])
    consensus_acc, consensus_ari, consensus_nmi = assignment_metrics(
        online_clusters['consensus'])

    print("\n" + "=" * 60)
    print("最终结果:")
    print(f"ACC: {acc:.4f}")
    print(f"ARI: {ari:.4f}")
    print(f"NMI: {nmi:.4f}")
    print("=" * 60)

    np.savez(
        config.RESULT_FILE,
        features=combined_features,
        clusters=clusters,
        kmeans_clusters=clusters,
        online_image_clusters=online_clusters['image'],
        online_text_clusters=online_clusters['text'],
        online_consensus_clusters=online_clusters['consensus'],
        shared_prototypes=distiller.shared_prototypes.cpu().numpy(),
        image_reliability=distiller.last_image_reliability,
        text_reliability=distiller.last_text_reliability,
        ari=ari, nmi=nmi, acc=acc,
        online_image_acc=img_acc,
        online_image_ari=img_ari,
        online_image_nmi=img_nmi,
        online_text_acc=txt_acc,
        online_text_ari=txt_ari,
        online_text_nmi=txt_nmi,
        online_consensus_acc=consensus_acc,
        online_consensus_ari=consensus_ari,
        online_consensus_nmi=consensus_nmi)
    print(f"\n结果已保存: {config.RESULT_FILE}")

    loss_curve_file = config.RESULT_FILE.replace('.npz', '_loss_curve.png')
    plot_loss_curve(distiller.history, loss_curve_file)
    print("\n完成！")


if __name__ == "__main__":
    main()
