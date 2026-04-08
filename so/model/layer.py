#!/usr/bin/env python
import math
import torch
import numpy as np
import torch.nn.functional as F
import torch.distributed as dist
from dgl.nn.pytorch import GATConv
from typing import Optional, Dict, Tuple
from torch import nn, Tensor


class ZScoreDeZScore(nn.Module):
    def __init__(self, mu_bg, std_bg):
        super().__init__()
        self.register_buffer("mu_bg", torch.from_numpy(mu_bg))
        self.register_buffer("std_bg", torch.from_numpy(std_bg))
    def zscore(self, x, bidx):
        mu, std = self.mu_bg[bidx], self.std_bg[bidx]
        return (x - mu) / std

    def dezscore(self, z, bidx):
        mu, std = self.mu_bg[bidx], self.std_bg[bidx]
        return z * std + mu


class Encoder(nn.Module):
    """
    Encoder
    """

    def __init__(self, input_dim, h_dim=16, multiple=8, n_domain=None, num_heads=2):
        """

        :param input_dim:
        :param h_dim:
        :param multiple:
        :param num_heads:
        """
        super().__init__()
        input_dim = input_dim
        input_dim2 = h_dim * multiple
        h_dim = h_dim
        # encode
        self.conv1 = GATConv(input_dim + h_dim, input_dim2, num_heads=1, bias=True, activation=None)
        self.conv2 = GATConv(input_dim2, input_dim2, num_heads=num_heads, bias=True, activation=None)

        # reparameterize
        self.conv_mean = GATConv(input_dim2, input_dim2, num_heads=num_heads, bias=True, activation=None)
        self.conv_var = GATConv(input_dim2, input_dim2, num_heads=num_heads, bias=True, activation=None)
        self.batch_embedding = nn.Embedding(n_domain + 1, h_dim)
        # reset_parameters
        self.reset_parameters()

    def reset_parameters(self):
        self.conv1.reset_parameters()
        self.conv2.reset_parameters()
        self.conv_mean.reset_parameters()
        self.conv_var.reset_parameters()

    def forward(self, x, y, block=None, mask=None):
        """
        """
        batch_o = self.batch_embedding(y)
        x = torch.hstack([batch_o, x])
        o = self.conv1(block, x, edge_weight=mask).mean(-2).view(x.shape[0], -1)
        o = self.conv2(block, o, edge_weight=mask).mean(-2).view(x.shape[0], -1) + o
        mean = self.conv_mean(block, o, edge_weight=mask).mean(-2).view(x.shape[0], -1)
        var = torch.exp(self.conv_var(block, o, edge_weight=mask).mean(-2).view(x.shape[0], -1))

        return mean, mean, var


class Decoder(nn.Module):
    """
    Decoder
    """

    def __init__(self, h_dim, input_dim, multiple=8, n_domain=None, num_heads=2):
        """

        :param h_dim:
        :param input_dim:
        :param multiple:
        :param n_domain:
        """
        super().__init__()
        input_dim2 = h_dim * multiple
        h_dim = h_dim
        # encode
        self.conv1 = GATConv(h_dim, input_dim2, num_heads=num_heads, bias=True, activation=None)
        self.norm1 = nn.BatchNorm1d(input_dim2)
        self.act1 = nn.LeakyReLU()
        self.conv2 = GATConv(input_dim2, input_dim, num_heads=1, bias=True, activation=None)
        self.act2 = nn.ReLU()
        self.act3 = nn.Sigmoid()
        self.batch_embedding = nn.Embedding(n_domain, h_dim)
        self.gamma_gen = nn.Linear(h_dim, h_dim)
        self.beta_gen = nn.Linear(h_dim, h_dim)
        # reset_parameters
        self.reset_parameters()

    def reset_parameters(self):
        self.conv1.reset_parameters()
        self.conv2.reset_parameters()
        self.norm1.reset_parameters()

    def forward(self, x, block=None):
        o = self.conv1(block, x).mean(-2).view(x.shape[0], -1)
        o = self.act1(self.norm1(o))  # LeakyReLU
        o = self.conv2(block, o).mean(-2).view(x.shape[0], -1)
        o_sig = self.act3(o)
        return o, o_sig


class Header(nn.Module):
    """
    Decoder
    """

    def __init__(self, input_dim=128, h_dim=16, n_domain=None):
        """

        :param h_dim:
        :param input_dim:
        :param multiple:
        :param n_domain:
        """
        super().__init__()
        # encode
        self.fc1 = nn.Linear(input_dim, h_dim, bias=True)
        self.fc2 = nn.Linear(h_dim, h_dim, bias=True)
        # reset_parameters
        self.reset_parameters()
        self.batch_embedding = nn.Embedding(n_domain, h_dim)
        self.W = nn.Linear(h_dim, input_dim, bias=False)

    def reset_parameters(self):
        self.fc1.reset_parameters()
        self.fc2.reset_parameters()

    def forward(self, x, y):
        batch_o = self.batch_embedding(y)
        x = x - self.W(batch_o)
        o = self.fc1(x)
        o = self.fc2(o)
        return o


def l2norm(mat: np.ndarray) -> np.ndarray:
    r"""
    L2 norm of numpy array
    """
    stats = np.sqrt(np.sum(mat ** 2, axis=1, keepdims=True)) + 1e-9
    mat = mat / stats
    return mat


class BioAugFastSimple:
    """
    极速版生物学增广（z-score 域）：
      - 子空间遮挡：独立伯努利采样，保留比例 keep_frac
      - 全局仿射：每样本小幅 scale + shift
      - 特征级掉落：逐元素极小概率置零
    说明：
      - 完全 GPU 化，无 Python 循环
      - 如需保护关键 marker，不让它们被遮挡/置零，传入 gene_keep_mask=(D,) bool
    """

    def __init__(
            self,
            keep_frac: float = 0.5,  # 每个视图保留的基因比例（其余置零）
            elem_drop_prob: float = 0.02,  # 逐元素随机置零
            add_noise_std: float = 0.02,  # 轻度加性噪声（逐元素）
            mult_noise_std: float = 0.02,  # 轻度乘性噪声（逐元素）
            shift_std: float = 0.01,  # 每样本全局偏移（对所有基因相同）
            gene_keep_mask: torch.Tensor | None = None,  # (D,) bool，保护 marker
            device: str = "cuda",
    ):
        self.keep_frac = keep_frac
        self.elem_drop_prob = elem_drop_prob
        self.add_noise_std = add_noise_std
        self.mult_noise_std = mult_noise_std
        self.shift_std = shift_std
        self.gene_keep_mask = gene_keep_mask
        self.device = device

    @torch.no_grad()
    def _mask_and_noise(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, D)  已为 z-score
        B, D = x.shape

        # 1) 子空间遮挡（独立伯努利；最快）
        keep = torch.rand(B, D, device=x.device) < self.keep_frac
        if self.gene_keep_mask is not None:
            keep[:, self.gene_keep_mask] = True
        y = x * keep  # 不 clone，直接构造新张量

        # 2) 全局仿射：每样本 scale + shift（模拟文库/归一化差异）
        if self.shift_std > 0:
            y = y + torch.randn(B, 1, device=x.device) * self.shift_std
        if self.mult_noise_std > 0:
            y = y * (1.0 + torch.randn_like(y) * self.mult_noise_std)

        # 3) 逐元素轻度加性噪声 + 稀疏掉落
        if self.add_noise_std > 0:
            y = y + torch.randn_like(y) * self.add_noise_std
        if self.elem_drop_prob > 0:
            # 用 F.dropout 的高效 kernel；training=True 强制执行
            y = F.dropout(y, p=self.elem_drop_prob, training=True)
        return y

    @torch.no_grad()
    def two_views(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # 生成两个相互独立的视图（最快）
        return self._mask_and_noise(x), self._mask_and_noise(x)


def random_edge_weight(block,
                       drop_prob: float = 0.2,
                       seed: int | None = None,
                       keep_self_loops: bool = True) -> torch.Tensor:
    """
    随机生成 edge_weight 掩码：
    - 长度等于 block.num_edges()
    - 其中 (1 - drop_prob) 比例的边权为 1，其余为 0
    - 可选择保留所有自环
    """
    gen = None
    if seed is not None:
        gen = torch.Generator(device=block.device).manual_seed(seed)

    num_edges = block.num_edges()
    # 随机丢边（保留=1，丢弃=0）
    mask = (torch.rand(num_edges, device=block.device, generator=gen) > drop_prob)

    if keep_self_loops:
        # 找出自环（u == v），并强制保留
        u, v = block.edges()
        mask |= (u == v)

    edge_weight = mask.float()
    return edge_weight


@torch.no_grad()
def drop_node_features(x: torch.Tensor, drop_prob: float = 0.2, seed: int | None = None):
    """
    随机选择一部分节点（drop_prob 比例），把它们的全部特征置 0。
    x: (N, F) 节点特征
    return: 置零后的特征
    """
    gen = None
    if seed is not None:
        gen = torch.Generator(device=x.device).manual_seed(seed)

    num_nodes = x.size(0)
    # 生成随机掩码：True 表示保留，False 表示丢弃整个节点特征
    keep_mask = torch.rand(num_nodes, device=x.device, generator=gen) > drop_prob
    # 把 keep_mask 变成 (N,1) 以便广播到每个特征维度
    x_dropped = x * keep_mask.unsqueeze(1).float()
    return x_dropped, keep_mask


def _dist_ready() -> bool:
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


@torch.no_grad()
def _all_gather_no_grad(x: Tensor) -> Tensor:
    if not _dist_ready():
        return x
    ws = dist.get_world_size()
    xs = [torch.empty_like(x) for _ in range(ws)]
    dist.all_gather(xs, x)
    return torch.cat(xs, dim=0)


class GroupMemoryBank(nn.Module):
    """
    按 group_id 维护独立环形队列（可选半精度存储；支持消融的 sample_ids=None）。
    支持“先采样后入队”，避免当前 batch 被当作历史负样本。
    """

    def __init__(
            self,
            size_per_group: int = 1024,
            sample_k: int = 64,
            storage_dtype: Optional[torch.dtype] = None,  # e.g., torch.float16 / bfloat16
            default_replacement: bool = False,  # 采样默认“有放回”
    ):
        super().__init__()
        self.size_per_group = int(size_per_group)
        self.sample_k = int(sample_k)
        self.storage_dtype = storage_dtype
        self.default_replacement = bool(default_replacement)

        self.banks = nn.ModuleDict()  # gid -> Module(bank_feats, bank_ids)
        self.ptrs: Dict[str, int] = {}
        self.filled: Dict[str, int] = {}

    def _ensure_group(self, gid: str, dim: int, device, feats_dtype):
        if gid not in self.banks:
            mod = nn.Module()
            sdtype = self.storage_dtype or feats_dtype
            # 先用 fp32 归一化，再 cast
            bank_feats = torch.randn(self.size_per_group, dim, device=device, dtype=torch.float32)
            bank_feats = nn.functional.normalize(bank_feats, dim=-1).to(sdtype)
            bank_ids = torch.full(
                (self.size_per_group,), -1, device=device, dtype=torch.long
            )
            mod.register_buffer("bank_feats", bank_feats, persistent=False)
            mod.register_buffer("bank_ids", bank_ids, persistent=False)
            self.banks[gid] = mod
            self.ptrs[gid] = 0
            self.filled[gid] = 0

    @torch.no_grad()
    def enqueue(
            self,
            feats: Tensor,  # (N, dim) 约定：已 L2 归一化
            group_ids: Tensor,  # (N,)
            sample_ids: Optional[Tensor] = None,  # (N,) 或 None（消融）
    ):
        """
        高效按组写入：一次 argsort → 分段循环写入环形队列（安全覆盖 n >> S）。
        """
        if feats.numel() == 0:
            return
        device, feats_dtype = feats.device, feats.dtype
        N, dim = feats.shape

        # ---- 用一次排序确定各组区间，避免 G 次 (group_ids == g) ----
        order = torch.argsort(group_ids)  # (N,)
        gid_sorted = group_ids[order]
        feats_sorted = feats[order]
        ids_sorted = None if sample_ids is None else sample_ids[order].long()

        # 找 run 的起止位置
        diff = torch.ones_like(gid_sorted, dtype=torch.bool)
        diff[1:] = gid_sorted[1:] != gid_sorted[:-1]
        starts = diff.nonzero(as_tuple=False).squeeze(1)
        ends = torch.cat([starts[1:], torch.tensor([gid_sorted.numel()], device=device)])

        # 分段写入
        for s, e in zip(starts.tolist(), ends.tolist()):
            g_val = int(gid_sorted[s].item())
            key = str(g_val)
            chunk_f = feats_sorted[s:e]  # (n_g, dim)
            if chunk_f.numel() == 0:
                continue

            self._ensure_group(key, dim, device, feats_dtype)
            bank_f = self.banks[key].bank_feats  # (S, dim_storage)
            bank_i = self.banks[key].bank_ids  # (S,)
            S, p = self.size_per_group, self.ptrs[key]

            if sample_ids is None:
                chunk_i = torch.full((chunk_f.size(0),), -1, device=device, dtype=torch.long)
            else:
                chunk_i = ids_sorted[s:e]

            # 环形循环写（n >> S 安全）
            n = chunk_f.size(0)
            # 若存储 dtype 非 fp32，写入前小转（避免重复 cast）
            chunk_f_store = chunk_f.to(bank_f.dtype)
            start, remain = 0, n
            while remain > 0:
                write = min(S - p, remain)
                bank_f[p:p + write] = chunk_f_store[start:start + write].detach()
                bank_i[p:p + write] = chunk_i[start:start + write].detach()
                p = (p + write) % S
                start += write
                remain -= write

            self.ptrs[key] = p
            self.filled[key] = S if (self.filled[key] + n) >= S else (self.filled[key] + n)

    @torch.no_grad()
    def sample_group_negatives(
            self,
            group_ids: Tensor,  # (N,)
            k: Optional[int] = None,
            min_bank_for_use: int = 0,
            exclude_ids: Optional[Tensor] = None,  # None => 不做ID过滤
            replacement: Optional[bool] = None,  # None => 用 default_replacement
    ) -> Dict[str, Tensor]:
        """
        返回 { gid_str: (k_g, dim) }；当 exclude_ids=None 时不看 bank_ids，直接从 [0, filled) 采样。
        可选无放回采样（replacement=False）。
        """
        out: Dict[str, Tensor] = {}
        if group_ids.numel() == 0:
            return out

        k = int(k) if k is not None else self.sample_k
        repl = self.default_replacement if replacement is None else bool(replacement)

        # 唯一组列表（不转 list，减少 Python 往返）
        uniq = torch.unique(group_ids)

        # 预处理排除集
        excl = None
        if exclude_ids is not None and exclude_ids.numel() > 0:
            excl = exclude_ids.long().unique()

        for g_t in uniq:
            key = str(int(g_t.item()))
            if key not in self.banks:
                continue

            filled = self.filled[key]
            if filled < max(0, int(min_bank_for_use)):
                continue

            bank_feats = self.banks[key].bank_feats[:filled]  # (filled, dim_stored)
            bank_ids = self.banks[key].bank_ids[:filled]  # (filled,)

            # A) 不做 ID 过滤
            if excl is None:
                cand_idx = torch.arange(filled, device=bank_feats.device)

            else:
                # B) 做 ID 过滤（仅当 bank_ids 中存在有效 id）
                has_valid_ids = (bank_ids != -1).any()
                if has_valid_ids:
                    valid_mask = bank_ids != -1
                    valid_mask = valid_mask & (~torch.isin(bank_ids, excl))
                    cand_idx = valid_mask.nonzero(as_tuple=False).squeeze(1)
                else:
                    cand_idx = torch.arange(filled, device=bank_feats.device)

            if cand_idx.numel() == 0:
                continue

            kk = min(k, cand_idx.numel()) if not repl else k
            if repl:
                pick = cand_idx[torch.randint(0, cand_idx.numel(), (kk,), device=cand_idx.device)]
            else:
                # 无放回更合理：避免重复负样本
                perm = torch.randperm(cand_idx.numel(), device=cand_idx.device)
                pick = cand_idx[perm[:kk]]

            # bank_feats 可能是半精度；下游 matmul 会在 AMP 下自动转型
            out[key] = bank_feats[pick]  # (k_g, dim_stored)

        return out


class NTXentLoss(nn.Module):
    """
    SimCLR 风格 NT-Xent：
      (1) in-batch 对比 + 可选 batch_mask（仅作用在本地列，正样本不屏蔽）
      (2) 同组共享负样本列（先采样后入队；可选无放回采样）
    分布式：仅 in-batch 部分 all_gather；组内 bank 各卡独立采样。
    """

    def __init__(
            self,
            temperature: float = 0.05,
            gather_distributed: bool = False,
            mask_fill: float = float("-inf"),
            # group bank
            memory_bank_size_per_group: int = 2048,
            bank_sample_k: int = 1024,
            min_bank_for_use: int = 0,
            bank_storage_dtype: Optional[torch.dtype] = None,  # e.g., torch.float16/bfloat16
            bank_default_replacement: bool = False,  # 采样默认是否“有放回”
    ):
        super().__init__()
        assert temperature > 1e-8, "temperature too small."
        self.temperature = float(temperature)
        self.gather_distributed = bool(gather_distributed)
        self.mask_fill = float(mask_fill)

        self.cross_entropy = nn.CrossEntropyLoss(reduction="mean")

        self.group_bank = GroupMemoryBank(
            size_per_group=memory_bank_size_per_group,
            sample_k=bank_sample_k,
            storage_dtype=bank_storage_dtype,
            default_replacement=bank_default_replacement,
        )
        self.min_bank_for_use = int(min_bank_for_use)

        # 小缓存：减少小张量频繁分配
        self._eye_cache: Dict[Tuple[torch.device, int], Tensor] = {}
        self._zeros_cache: Dict[Tuple[torch.device, int, int], Tensor] = {}
        self._labels_cache: Dict[Tuple[torch.device, int], Tensor] = {}

    # ---- 小缓存工具 ----
    def _eye(self, N: int, device) -> Tensor:
        key = (device, N)
        t = self._eye_cache.get(key)
        if t is None or t.device != device:
            t = torch.eye(N, device=device, dtype=torch.bool)
            self._eye_cache[key] = t
        return t

    def _zeros_nt(self, N: int, tail: int, device) -> Tensor:
        key = (device, N, tail)
        t = self._zeros_cache.get(key)
        if t is None or t.device != device:
            t = torch.zeros(N, tail, dtype=torch.bool, device=device)
            self._zeros_cache[key] = t
        return t

    def _arangeN(self, N: int, device) -> Tensor:
        key = (device, N)
        t = self._labels_cache.get(key)
        if t is None or t.device != device:
            t = torch.arange(N, device=device, dtype=torch.long)
            self._labels_cache[key] = t
        return t

    @staticmethod
    def _split_local_tail(x: Tensor, N_local: int) -> Tuple[Tensor, Tensor]:
        m = x.size(1)
        if m == N_local:
            return x, x.new_zeros(x.size(0), 0)
        return x[:, :N_local], x[:, N_local:]

    def forward(
            self,
            out0: Tensor,  # (N, dim)
            out1: Tensor,  # (N, dim)
            batch_mask: Optional[Tensor] = None,  # (N, N) True=屏蔽
            group_ids: Optional[Tensor] = None,  # (N,)
            exclude_ids: Optional[Tensor] = None,  # (N,) 或 None
            bank_replacement: Optional[bool] = None,  # 临时覆写：采样是否放回
            temperature=None,
    ) -> Tensor:
        device = out0.device
        N, D = out0.shape
        assert out1.shape == (N, D)

        # 归一化（点积即 cos 相似）
        out0 = nn.functional.normalize(out0, dim=1)
        out1 = nn.functional.normalize(out1, dim=1)

        # 分布式 in-batch 扩大负样本池
        if self.gather_distributed and _dist_ready():
            out0_large = _all_gather_no_grad(out0)
            out1_large = _all_gather_no_grad(out1)
            m = out0_large.size(0)
            rank = dist.get_rank()
            labels_base = self._arangeN(N, device) + rank * N
        else:
            out0_large, out1_large = out0, out1
            m = N
            labels_base = self._arangeN(N, device)

        if temperature is None:
            T = self.temperature
        else:
            T = temperature

        # 四块相似度
        logits_00 = (out0 @ out0_large.T) / T  # (N, m)
        logits_01 = (out0 @ out1_large.T) / T  # (N, m)
        logits_10 = (out1 @ out0_large.T) / T  # (N, m)
        logits_11 = (out1 @ out1_large.T) / T  # (N, m)

        # 去 00/11 的本地对角
        eye_local = self._eye(N, device)
        l00_local, l00_tail = self._split_local_tail(logits_00, N)
        l11_local, l11_tail = self._split_local_tail(logits_11, N)
        l00_local = l00_local[~eye_local].view(N, -1)  # (N, N-1)
        l11_local = l11_local[~eye_local].view(N, -1)  # (N, N-1)
        logits_00 = torch.cat([l00_local, l00_tail], dim=1)  # (N, m-1)
        logits_11 = torch.cat([l11_local, l11_tail], dim=1)  # (N, m-1)

        # in-batch 的 batch_mask（仅作用本地列；正样本不屏蔽）
        if batch_mask is not None:
            assert batch_mask.shape == (N, N)
            bm = batch_mask.to(device=device, dtype=torch.bool)

            bm_no_diag = bm[~eye_local].view(N, -1)  # (N, N-1)
            if m == N:
                bm_0011 = bm_no_diag
            else:
                tail = m - N
                zeros_tail = self._zeros_nt(N, tail, device)
                bm_0011 = torch.cat([bm_no_diag, zeros_tail], dim=1)[:, :logits_00.size(1)]
            logits_00 = logits_00.masked_fill(bm_0011, self.mask_fill)
            logits_11 = logits_11.masked_fill(bm_0011, self.mask_fill)

            if m == N:
                bm_01 = bm.clone()
                bm_10 = bm.clone()
            else:
                tail = m - N
                zeros_tail = self._zeros_nt(N, tail, device)
                bm_01 = torch.cat([bm, zeros_tail], dim=1)
                bm_10 = torch.cat([bm, zeros_tail], dim=1)

            eye_m = torch.zeros_like(bm_01, dtype=torch.bool, device=device)
            eye_m[:, :N] = eye_local
            bm_01 = bm_01 & (~eye_m)
            bm_10 = bm_10 & (~eye_m)
            logits_01 = logits_01.masked_fill(bm_01, self.mask_fill)
            logits_10 = logits_10.masked_fill(bm_10, self.mask_fill)

        # 组共享负样本列：先采样→后入队；不再二次 normalize
        extra0 = None
        extra1 = None
        if group_ids is not None and self.group_bank.size_per_group > 0:
            sampled = self.group_bank.sample_group_negatives(
                group_ids,
                k=self.group_bank.sample_k,
                min_bank_for_use=self.min_bank_for_use,
                exclude_ids=exclude_ids,
                replacement=bank_replacement,
            )

            if len(sampled) > 0:
                gids = group_ids.to(device=device)

                # 用一次排序得到各组的行索引（减少 G 次比较）
                order = torch.argsort(gids)
                gid_sorted = gids[order]
                diff = torch.ones_like(gid_sorted, dtype=torch.bool)
                diff[1:] = gid_sorted[1:] != gid_sorted[:-1]
                starts = diff.nonzero(as_tuple=False).squeeze(1)
                ends = torch.cat([starts[1:], torch.tensor([gid_sorted.numel()], device=device)])

                sims0_per_group: Dict[int, Tensor] = {}
                sims1_per_group: Dict[int, Tensor] = {}
                ks = []

                for s, e in zip(starts.tolist(), ends.tolist()):
                    g_val = int(gid_sorted[s].item())
                    key = str(g_val)
                    if key not in sampled:
                        continue
                    rows = order[s:e]  # (n_g,)
                    negs = sampled[key]  # (k_g, dim_stored)，已是单位向量
                    # matmul 让混合精度自动处理 dtype
                    s0 = (out0[rows] @ negs.T) / T  # (n_g, k_g)
                    s1 = (out1[rows] @ negs.T) / T  # (n_g, k_g)
                    sims0_per_group[g_val] = s0
                    sims1_per_group[g_val] = s1
                    ks.append(s0.size(1))

                if len(ks) > 0:
                    k_max = max(ks)
                    pad_val = self.mask_fill
                    extra0_full = out0.new_full((N, k_max), pad_val)
                    extra1_full = out1.new_full((N, k_max), pad_val)

                    for s, e in zip(starts.tolist(), ends.tolist()):
                        g_val = int(gid_sorted[s].item())
                        if g_val not in sims0_per_group:
                            continue
                        rows = order[s:e]
                        s0 = sims0_per_group[g_val]
                        s1 = sims1_per_group[g_val]
                        k_g = s0.size(1)
                        extra0_full[rows, :k_g] = s0
                        extra1_full[rows, :k_g] = s1

                    if k_max > 0:
                        extra0, extra1 = extra0_full, extra1_full

            # 入队（使用 out1 一侧；可为 None 以做消融）
            self.group_bank.enqueue(out1.detach(), group_ids.detach(), sample_ids=exclude_ids)

        # 拼接最终 logits
        left = [logits_01, logits_00]
        right = [logits_10, logits_11]
        if extra0 is not None:
            left.append(extra0)
        if extra1 is not None:
            right.append(extra1)
        logits_0100 = torch.cat(left, dim=1)
        logits_1011 = torch.cat(right, dim=1)
        logits = torch.cat([logits_0100, logits_1011], dim=0)

        labels = labels_base.repeat(2)
        loss = self.cross_entropy(logits, labels)
        return loss


class DCLLoss(nn.Module):
    """
    Debiased Contrastive Loss (Chuang et al., NeurIPS'20)
    在 NT-Xent 的分母里对所有负样本乘 (1 - p)，正样本不变。
    这里用对数域实现：对所有负样本 logits 加上 log(1 - p)。
    - 当 tau_plus=0 时，与 NT-Xent 一致。
    - 与原实现保持一致：支持分布式 gather、batch_mask、group memory bank。
    """

    def __init__(
            self,
            temperature: float = 0.05,
            tau_plus: float = 0.1,  # 假负样本比例 p∈[0,1)
            gather_distributed: bool = False,
            mask_fill: float = float("-inf"),
            # group bank
            memory_bank_size_per_group: int = 2048,
            bank_sample_k: int = 1024,
            min_bank_for_use: int = 0,
            bank_storage_dtype: Optional[torch.dtype] = None,
            bank_default_replacement: bool = False,
    ):
        super().__init__()
        assert temperature > 1e-8
        assert 0.0 <= tau_plus < 1.0
        self.temperature = float(temperature)
        self.tau_plus = float(tau_plus)
        self.gather_distributed = bool(gather_distributed)
        self.mask_fill = float(mask_fill)

        self.cross_entropy = nn.CrossEntropyLoss(reduction="mean")

        # 与你的 NTXentLoss 保持一致的 group memory bank
        self.group_bank = GroupMemoryBank(
            size_per_group=memory_bank_size_per_group,
            sample_k=bank_sample_k,
            storage_dtype=bank_storage_dtype,
            default_replacement=bank_default_replacement,
        )
        self.min_bank_for_use = int(min_bank_for_use)

        # 缓存
        self._eye_cache: Dict[Tuple[torch.device, int], Tensor] = {}
        self._zeros_cache: Dict[Tuple[torch.device, int, int], Tensor] = {}
        self._labels_cache: Dict[Tuple[torch.device, int], Tensor] = {}

    # ---- 缓存工具，与原版一致 ----
    def _eye(self, N: int, device) -> Tensor:
        key = (device, N)
        t = self._eye_cache.get(key)
        if t is None or t.device != device:
            t = torch.eye(N, device=device, dtype=torch.bool)
            self._eye_cache[key] = t
        return t

    def _zeros_nt(self, N: int, tail: int, device) -> Tensor:
        key = (device, N, tail)
        t = self._zeros_cache.get(key)
        if t is None or t.device != device:
            t = torch.zeros(N, tail, dtype=torch.bool, device=device)
            self._zeros_cache[key] = t
        return t

    def _arangeN(self, N: int, device) -> Tensor:
        key = (device, N)
        t = self._labels_cache.get(key)
        if t is None or t.device != device:
            t = torch.arange(N, device=device, dtype=torch.long)
            self._labels_cache[key] = t
        return t

    @staticmethod
    def _split_local_tail(x: Tensor, N_local: int) -> Tuple[Tensor, Tensor]:
        m = x.size(1)
        if m == N_local:
            return x, x.new_zeros(x.size(0), 0)
        return x[:, :N_local], x[:, N_local:]

    def forward(
            self,
            out0: Tensor,  # (N, dim)
            out1: Tensor,  # (N, dim)
            batch_mask: Optional[Tensor] = None,  # (N, N) True=屏蔽
            group_ids: Optional[Tensor] = None,  # (N,)
            exclude_ids: Optional[Tensor] = None,  # (N,) 或 None
            bank_replacement: Optional[bool] = None,
            temperature=None,
    ) -> Tensor:
        device = out0.device
        N, D = out0.shape
        assert out1.shape == (N, D)

        out0 = nn.functional.normalize(out0, dim=1)
        out1 = nn.functional.normalize(out1, dim=1)

        # 分布式 gather
        if self.gather_distributed and _dist_ready():
            out0_large = _all_gather_no_grad(out0)
            out1_large = _all_gather_no_grad(out1)
            m = out0_large.size(0)
            rank = dist.get_rank()
            labels_base = self._arangeN(N, device) + rank * N
        else:
            out0_large, out1_large = out0, out1
            m = N
            labels_base = self._arangeN(N, device)

        T = float(self.temperature if temperature is None else temperature)

        # 四块相似度
        logits_00 = (out0 @ out0_large.T) / T  # (N, m)
        logits_01 = (out0 @ out1_large.T) / T  # (N, m)
        logits_10 = (out1 @ out0_large.T) / T  # (N, m)
        logits_11 = (out1 @ out1_large.T) / T  # (N, m)

        # 去除 00/11 本地对角（不允许自己作为负样本）
        eye_local = self._eye(N, device)
        l00_local, l00_tail = self._split_local_tail(logits_00, N)
        l11_local, l11_tail = self._split_local_tail(logits_11, N)
        l00_local = l00_local[~eye_local].view(N, -1)  # (N, N-1)
        l11_local = l11_local[~eye_local].view(N, -1)  # (N, N-1)
        logits_00 = torch.cat([l00_local, l00_tail], dim=1)  # (N, m-1)
        logits_11 = torch.cat([l11_local, l11_tail], dim=1)  # (N, m-1)

        # in-batch mask（仅作用本地列；正样本不屏蔽）
        if batch_mask is not None:
            assert batch_mask.shape == (N, N)
            bm = batch_mask.to(device=device, dtype=torch.bool)

            bm_no_diag = bm[~eye_local].view(N, -1)  # (N, N-1)
            if m == N:
                bm_0011 = bm_no_diag
            else:
                tail = m - N
                zeros_tail = self._zeros_nt(N, tail, device)
                bm_0011 = torch.cat([bm_no_diag, zeros_tail], dim=1)[:, :logits_00.size(1)]
            logits_00 = logits_00.masked_fill(bm_0011, self.mask_fill)
            logits_11 = logits_11.masked_fill(bm_0011, self.mask_fill)

            if m == N:
                bm_01 = bm.clone()
                bm_10 = bm.clone()
            else:
                tail = m - N
                zeros_tail = self._zeros_nt(N, tail, device)
                bm_01 = torch.cat([bm, zeros_tail], dim=1)
                bm_10 = torch.cat([bm, zeros_tail], dim=1)

            eye_m = torch.zeros_like(bm_01, dtype=torch.bool, device=device)
            eye_m[:, :N] = eye_local
            bm_01 = bm_01 & (~eye_m)
            bm_10 = bm_10 & (~eye_m)
            logits_01 = logits_01.masked_fill(bm_01, self.mask_fill)
            logits_10 = logits_10.masked_fill(bm_10, self.mask_fill)

        # 组共享负样本
        extra0 = None
        extra1 = None
        if group_ids is not None and self.group_bank.size_per_group > 0:
            sampled = self.group_bank.sample_group_negatives(
                group_ids,
                k=self.group_bank.sample_k,
                min_bank_for_use=self.min_bank_for_use,
                exclude_ids=exclude_ids,
                replacement=bank_replacement,
            )

            if len(sampled) > 0:
                gids = group_ids.to(device=device)

                order = torch.argsort(gids)
                gid_sorted = gids[order]
                diff = torch.ones_like(gid_sorted, dtype=torch.bool)
                diff[1:] = gid_sorted[1:] != gid_sorted[:-1]
                starts = diff.nonzero(as_tuple=False).squeeze(1)
                ends = torch.cat([starts[1:], torch.tensor([gid_sorted.numel()], device=device)])

                sims0_per_group: Dict[int, Tensor] = {}
                sims1_per_group: Dict[int, Tensor] = {}
                ks = []

                for s, e in zip(starts.tolist(), ends.tolist()):
                    g_val = int(gid_sorted[s].item())
                    key = str(g_val)
                    if key not in sampled:
                        continue
                    rows = order[s:e]
                    negs = sampled[key]  # 已单位化
                    s0 = (out0[rows] @ negs.T) / T
                    s1 = (out1[rows] @ negs.T) / T
                    sims0_per_group[g_val] = s0
                    sims1_per_group[g_val] = s1
                    ks.append(s0.size(1))

                if len(ks) > 0:
                    k_max = max(ks)
                    pad_val = self.mask_fill
                    extra0_full = out0.new_full((N, k_max), pad_val)
                    extra1_full = out1.new_full((N, k_max), pad_val)

                    for s, e in zip(starts.tolist(), ends.tolist()):
                        g_val = int(gid_sorted[s].item())
                        if g_val not in sims0_per_group:
                            continue
                        rows = order[s:e]
                        s0 = sims0_per_group[g_val]
                        s1 = sims1_per_group[g_val]
                        k_g = s0.size(1)
                        extra0_full[rows, :k_g] = s0
                        extra1_full[rows, :k_g] = s1

                    if k_max > 0:
                        extra0, extra1 = extra0_full, extra1_full

            # 入队
            self.group_bank.enqueue(out1.detach(), group_ids.detach(), sample_ids=exclude_ids)

        # ====== Debias 关键步骤：给“负样本列”加 log(1 - p) ======
        eps = 1e-12
        neg_bias = math.log(max(1.0 - self.tau_plus, eps))

        # 构造“第一半（out0作为查询）的正样本列掩码”：
        # 在 logits_01 的前 m 列中，第 labels_base[i] 列是正样本；其余列 + 后续拼接的 00/extra 全是负样本
        def apply_debias(logits_pos_block, logits_neg_blocks) -> Tensor:
            """给一组 [pos_block | neg_blocks...] 拼接的矩阵加上 debias。
            仅 pos_block 的每行第 labels_base 列不加；其它全部加 log(1-p)。"""
            N, m_ = logits_pos_block.shape
            bias_all = logits_pos_block.new_full((N, m_), neg_bias)
            bias_all[torch.arange(N, device=device), labels_base] = 0.0  # 保留正样本列
            debiased = logits_pos_block + bias_all
            for blk in logits_neg_blocks:
                debiased = torch.cat([debiased, blk + neg_bias], dim=1)
            return debiased

        left_blocks = [logits_01, [logits_00] + ([extra0] if extra0 is not None else [])]
        right_blocks = [logits_10, [logits_11] + ([extra1] if extra1 is not None else [])]

        logits_0100 = apply_debias(left_blocks[0], left_blocks[1])
        logits_1011 = apply_debias(right_blocks[0], right_blocks[1])

        # 拼接两半 & 交叉熵
        logits = torch.cat([logits_0100, logits_1011], dim=0)
        labels = labels_base.repeat(2)
        loss = self.cross_entropy(logits, labels)
        return loss


# def mat_log(matrix):
#     matrix = matrix.to(torch.float32)
#     n = matrix.shape[0]
#     U, S, V = torch.linalg.svd(matrix, full_matrices=False)
#     T = torch.zeros(n).cuda()
#     for i in range(n):
#         T[i] = torch.log(S[i])
#     res = U @ torch.diag(T) @ V
#     return res
#
#
# def mat_pow(matrix, alpha):
#     n = matrix.shape[0]
#     res = torch.eye(n).cuda()
#     for i in range(alpha):
#         res = res @ matrix
#     return res
#
#
# def renyi_entropy(matrix, alpha):
#     assert matrix.shape[0] == matrix.shape[1]
#     n = matrix.shape[0]
#
#     # Calculate the Renyi entropy
#     if alpha == 1:
#         entropy = -torch.trace((matrix / n) @ mat_log(matrix / n))
#     else:
#         entropy = 1 / (1 - alpha) * torch.log(torch.trace(mat_pow(matrix / n, alpha)))
#     return entropy


# def matrix_mutual_information(Z1, Z2, alpha):
#     matrix1 = Z1 @ Z1.T
#     matrix2 = Z2 @ Z2.T
#
#     # Calculate individual entropies
#     h1 = renyi_entropy(matrix1, alpha)
#     h2 = renyi_entropy(matrix2, alpha)
#
#     # Calculate the Hadamard product of the two matrices
#     hadamard_product = torch.mul(matrix1, matrix2)
#
#     # Calculate the joint Renyi entropy
#     joint_entropy = renyi_entropy(hadamard_product, alpha)
#
#     # Calculate mutual information
#     mutual_info = h1 + h2 - joint_entropy
#     return mutual_info
