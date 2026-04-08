#!/usr/bin/env python
import torch
import numpy as np
import os
import random

from .model import Model
from .model_utils import generate_dataloader


def GCL(
        adata=None,
        h_dim=16,
        multiple=8,
        num_heads=2,
        n_epoch=500,
        batch_size=256,
        train_shuffle=True,
        lr=1e-3,
        evaluate=False,
        verbose=False,
        gpu=0,
        reconstruct_loss='orig',
        graph_loss=True,
        random_seed=42,
        output_dir='output/',
):
    """
    :param adata:
    :param h_dim:
    :param multiple:
    :param num_heads:
    :param n_epoch:
    :param batch_size:
    :param train_shuffle:
    :param lr:
    :param alpha:
    :param beta:
    :param evaluate:
    :param impute:
    :param verbose:
    :param gpu:
    :param reconstruct_loss:
    :param graph_loss:
    :param random_seed:
    :param output_dir:
    :return: adata
    """

    random.seed(random_seed)
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)
    np.random.seed(random_seed)

    assert n_epoch >= 1
    assert batch_size >= 1

    if adata is None:
        print('adata is None!')
        raise TypeError
    if torch.cuda.is_available():
        device = 'cuda'
        torch.cuda.set_device(gpu)
    else:
        device = 'cpu'

    os.makedirs(output_dir + 'checkpoint', exist_ok=True)

    train_loader, test_loader, dgl_graph, mode = generate_dataloader(adata, batch_size, train_shuffle, random_seed)
    if 'image_embedding' in adata.obsm.keys():
        x_dim, n_domain = adata.shape[1], len(adata.obs['batch'].cat.categories)
    else:
        x_dim, n_domain = adata.shape[1], len(adata.obs['batch'].cat.categories)

    # model config
    model = Model(x_dim, h_dim, multiple=multiple, num_heads=num_heads, n_domain=n_domain, mu_t=adata.uns['mu_bg'], std_t=adata.uns['std_bg'])

    # train
    model.fit(
        adata,
        train_loader,
        n_epoch=n_epoch,
        lr=lr,
        mode=mode,
        dgl_graph=dgl_graph,
        device=device,
        verbose=verbose,
        random_seed=random_seed,
        reconstruct_loss=reconstruct_loss,
        graph_loss=graph_loss,
    )

    adata.obsm['X_soGCL'] = model.encode_batch(test_loader, out='latent', device=device, evaluate=evaluate,
                                              size=len(adata))
    # save model
    model.to('cpu')
    torch.save(model.state_dict(), output_dir + '/checkpoint/model.pt')
    torch.cuda.empty_cache()
    del model

    return adata
