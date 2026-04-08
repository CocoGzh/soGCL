import numpy as np
import scanpy as sc
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.neighbors import NearestNeighbors


def compute_CHAOS_fast(clusterlabel, location, scale=True, algorithm="auto"):
    y = np.asarray(clusterlabel)
    X = np.asarray(location)

    if scale:
        X = StandardScaler().fit_transform(X)

    total = 0.0
    N = len(y)

    for lab in np.unique(y):
        mask = (y == lab)
        Xc = X[mask]
        nc = Xc.shape[0]
        if nc <= 2:
            continue

        nn = NearestNeighbors(n_neighbors=2, algorithm=algorithm)
        nn.fit(Xc)
        dists, _ = nn.kneighbors(Xc, return_distance=True)
        total += dists[:, 1].sum()

    return float(total / N)


def compute_PAS_fast(clusterlabel, location, k=10, algorithm="auto"):
    clusterlabel = np.asarray(clusterlabel)
    X = np.asarray(location)

    nn = NearestNeighbors(n_neighbors=k+1, algorithm=algorithm)
    nn.fit(X)
    inds = nn.kneighbors(return_distance=False)[:, 1:]  # 去掉自己

    neigh_labels = clusterlabel[inds]
    self_labels = clusterlabel[:, None]

    diff_cnt = np.sum(neigh_labels != self_labels, axis=1)

    pas_i = (diff_cnt > (k / 2)).astype(np.float32)
    return float(pas_i.mean())


def compute_ARI(adata, anno_key, pred_key):
    return adjusted_rand_score(adata.obs[anno_key], adata.obs[pred_key])


def compute_NMI(adata, anno_key, pred_key):
    return normalized_mutual_info_score(adata.obs[anno_key], adata.obs[pred_key])


def compute_CHAOS(adata, pred_key, spatial_key='spatial'):
    return compute_CHAOS_fast(adata.obs[pred_key], adata.obsm[spatial_key])


def compute_PAS(adata, pred_key, spatial_key='spatial'):
    return compute_PAS_fast(adata.obs[pred_key], adata.obsm[spatial_key])


def compute_scib_batch_bio_scores(
    adata,
    emb_key='X_soGCL',
    batch_key='batch',
    anno_key='annotation',
    pred_key='prediction',
    n_neighbors=15,
    lisi_subsample=0.5,
    n_cores=8,
):
    import scib
    import warnings
    warnings.filterwarnings("ignore")
    assert emb_key in adata.obsm, f"adata.obsm['{emb_key}'] "
    assert anno_key in adata.obs, f"adata.obs['{anno_key}'] "
    assert batch_key in adata.obs, f"adata.obs['{batch_key}'] "

    adata_int = adata.copy()
    adata_int.obsm[emb_key] = np.asarray(adata.obsm[emb_key])
    adata_int.obsm['X_emb'] = np.asarray(adata.obsm[emb_key])
    sc.pp.neighbors(adata_int, use_rep=emb_key, n_neighbors=n_neighbors)

    res = scib.metrics.metrics(
        adata=adata,
        adata_int=adata_int,
        batch_key=batch_key,
        label_key=anno_key,
        embed=emb_key,

        ari_=False,
        nmi_=False,
        silhouette_=True,          # label ASW (bio) + batch ASW (batch)
        pcr_=True,                  # batch
        cell_cycle_=False,
        hvg_score_=True,            # Bio
        isolated_labels_=False,
        isolated_labels_f1_=False,
        isolated_labels_asw_=False,
        graph_conn_=True,           # Batch
        trajectory_=False,
        kBET_=False,
        lisi_graph_=True,          # iLISI (Batch) + cLISI (Bio)
        subsample=lisi_subsample,
        n_cores=n_cores,
        type_="embed",
        verbose=False,
        )

    return res