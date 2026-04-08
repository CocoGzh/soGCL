#!/usr/bin/env python
import random
import numpy as np
import torch.nn.functional as F
from tqdm import tqdm
from collections import defaultdict
from .layer import Encoder, Decoder, ZScoreDeZScore, NTXentLoss, Header, random_edge_weight, DCLLoss
from .loss import *
from .model_utils import get_linear_schedule_with_warmup, column_drop, dropout_no_scale


class Model(nn.Module):
    """
    model framework
    """

    def __init__(self, input_dim, h_dim, multiple=8, num_heads=2, n_domain=1, mu_t=None, std_t=None):
        """
        :param input_dim:
        :param h_dim:
        :param multiple:
        :param n_domain:
        """
        super().__init__()
        self.z_layer = ZScoreDeZScore(mu_t, std_t)
        self.n_domain = n_domain
        self.input_dim = input_dim
        self.h_dim = h_dim
        self.multiple = multiple

        self.encoder = Encoder(input_dim, h_dim, multiple=multiple, n_domain=n_domain, num_heads=num_heads)
        self.decoder = Decoder(h_dim, input_dim, multiple=multiple, n_domain=n_domain, num_heads=num_heads)
        self.header = Header(h_dim * multiple, h_dim, n_domain=n_domain)

    def load_model(self, path):
        """
        :param path:
        :return:
        """
        pretrained_dict = torch.load(path, map_location=lambda storage, loc: storage)
        model_dict = self.state_dict()
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
        model_dict.update(pretrained_dict)
        self.load_state_dict(model_dict)

    def encode_batch(
            self,
            dataloader,
            device='cuda',
            out='latent',
            size=None,
            evaluate=False
    ):
        """

        :param dataloader:
        :param device:
        :param out:
        :param size:
        :param evaluate:
        :return:
        """
        self.to(device)
        if evaluate:
            self.eval()
            print('evaluate mode')
        else:
            self.train()

        if out == 'latent':
            # print('latent 16')
            output = np.zeros((size, self.h_dim), dtype=np.float64)
            # output = np.memmap('temp_latent.dat', dtype='float32', mode='w+', shape=(size, self.h_dim))
            # for i, (input_nodes, output_nodes, block) in enumerate(dataloader):
            for i, (input_nodes, output_nodes, block) in enumerate(tqdm(dataloader, desc="Infer latent", total=len(dataloader))):
                block = block.to(device)
                x, y, idx = block.ndata['feature'], block.ndata['batch'], block.ndata['index']
                x = self.z_layer.zscore(x, y)
                z = self.encoder(x, y, block)[1]  # z, mu, var
                z = self.header(z, y)
                z = nn.functional.normalize(z, dim=1)
                if len(dataloader) == 1:  # full batch
                    output[idx.detach().cpu().numpy()] = z.detach().cpu().numpy()
                else:
                    condition = torch.isin(idx, output_nodes.to(device))
                    output[output_nodes.detach().cpu().numpy()] = z[condition].detach().cpu().numpy()

        else:
            raise NotImplementedError
        return output

    def fit(
            self,
            adata,
            dataloader,
            lr=1e-3,
            n_epoch=500,
            device='cuda',
            verbose=False,
            mode='full',
            dgl_graph=None,
            random_seed=42,
            reconstruct_loss='orig',
            graph_loss=True,
    ):
        """

        :param adata:
        :param dataloader:
        :param lr:
        :param n_epoch:
        :param device:
        :param verbose:
        :param mode:
        :param dgl_graph:
        :param random_seed:
        :param reconstruct_loss:
        :param graph_loss:
        :return:
        """
        random.seed(random_seed)
        np.random.seed(random_seed)
        torch.manual_seed(random_seed)
        torch.cuda.manual_seed_all(random_seed)
        self.to(device)
        if mode == 'full_batch':
            dgl_graph = dgl_graph.to(device)
        if reconstruct_loss == 'orig':
            print('reconstruct_loss == orig')
        elif reconstruct_loss == 'zscore':
            print('reconstruct_loss == zscore')
        elif reconstruct_loss == 'mix':
            print('reconstruct_loss == mix')
        elif reconstruct_loss is None:
            print('reconstruct_loss is None')
        else:
            raise NotImplementedError
        if graph_loss:
            print('graph_loss is True')
        else:
            print('graph_loss is False')
        optim = torch.optim.Adam([
            {'params': self.encoder.parameters(), 'lr': lr, 'weight_decay': 5e-4},
            {'params': self.decoder.parameters(), 'lr': lr, 'weight_decay': 5e-4},
            {'params': self.header.parameters(), 'lr': lr, 'weight_decay': 5e-4},
        ])
        scheduler = get_linear_schedule_with_warmup(optim, num_warmup_steps=int(n_epoch * 0.1),
                                                    num_training_steps=n_epoch)
        criterion = NTXentLoss(temperature=0.1,
                               gather_distributed=False,
                               mask_fill=float("-inf"),
                               memory_bank_size_per_group=1024,
                               bank_sample_k=1024,
                               min_bank_for_use=0,
                               bank_default_replacement=False,
                               )
        # criterion = DCLLoss(temperature=0.1,
        #                     tau_plus=0.0,
        #                     gather_distributed=False,
        #                     mask_fill=float("-inf"),
        #                     memory_bank_size_per_group=1024,
        #                     bank_sample_k=1024,
        #                     min_bank_for_use=0,
        #                     bank_default_replacement=False,
        #                     )

        with tqdm(range(n_epoch), total=n_epoch, desc='Epochs') as tq:
            for epoch in tq:
                if mode == 'mini_batch':
                    tk0 = tqdm(enumerate(dataloader), total=len(dataloader), leave=False, desc='Iterations', ncols=None,
                               disable=(not verbose))
                    scheduler = get_linear_schedule_with_warmup(optim, num_warmup_steps=int(len(dataloader) * 0.1), num_training_steps=len(dataloader))
                    epoch_loss = defaultdict(float)
                    for i, (input_nodes, output_nodes, block) in tk0:
                        block = block.to(device)
                        x_orig, y, idx = block.ndata['feature'], block.ndata['batch'], block.ndata['index']
                        spot_quality_mask = block.ndata['spot_quality']
                        x = self.z_layer.zscore(x_orig, y)
                        v0 = F.dropout(x.clone().detach(), p=0.5, training=True)
                        v1 = F.dropout(x.clone().detach(), p=0.5, training=True)
                        # v0 = dropout_no_scale(x.clone().detach(), p=0.5, training=True)
                        # v1 = dropout_no_scale(x.clone().detach(), p=0.5, training=True)
                        mask1 = random_edge_weight(block, drop_prob=0.0, seed=1, keep_self_loops=True)
                        mask2 = random_edge_weight(block, drop_prob=0.0, seed=2, keep_self_loops=True)
                        _, mean0_, _ = self.encoder(v0, y, block, mask1)
                        _, mean1_, _ = self.encoder(v1, y, block, mask2)
                        mean0 = self.header(mean0_, y)
                        mean1 = self.header(mean1_, y)
                        batch_mask = y.unsqueeze(0) != y.unsqueeze(1)
                        temperature = 0.1
                        contrastive_loss = criterion(mean0[spot_quality_mask], mean1[spot_quality_mask], batch_mask=batch_mask, group_ids=y, exclude_ids=idx, temperature=temperature)
                        if graph_loss:
                            graph_loss_ce = graph_rl(block, mean0, device)
                        else:
                            graph_loss_ce = torch.tensor(0.0, device=device, requires_grad=True)
                        recon_x, recon_x_scale = self.decoder(mean0, block)
                        recon_x_orig = self.z_layer.dezscore(recon_x, y)
                        if reconstruct_loss == 'orig':
                            recon_loss_mse = F.mse_loss(recon_x_orig[spot_quality_mask], x_orig[spot_quality_mask]) * x_orig.size(-1) / 1
                        elif reconstruct_loss == 'zscore':
                            recon_loss_mse = F.mse_loss(recon_x[spot_quality_mask], x[spot_quality_mask]) * x.size(-1) / 1
                        elif reconstruct_loss == 'mix':
                            recon_loss_mse = F.mse_loss(recon_x[spot_quality_mask], x_orig[spot_quality_mask]) * x.size(-1) / 1
                        elif reconstruct_loss is None:
                            recon_loss_mse = torch.tensor(0.0, device=device, requires_grad=True)
                        loss = {
                            'CL_loss': contrastive_loss,
                            'graph_loss': graph_loss_ce,
                            'recon_loss': recon_loss_mse,
                        }

                        optim.zero_grad()
                        sum(loss.values()).backward()
                        torch.nn.utils.clip_grad_norm_(parameters=self.parameters(), max_norm=10, norm_type=2)
                        optim.step()

                        for k, v in loss.items():
                            epoch_loss[k] += loss[k].item()
                        scheduler.step()
                        epoch_info = ', '.join(['{}={:.4f}'.format(k, v / (i + 1)) for k, v in epoch_loss.items()])
                        epoch_info += f', lr: {round(optim.param_groups[0]["lr"], 8)}'
                        tq.set_postfix_str(epoch_info)
                else:
                    # if epoch == 2:
                    #     print(epoch)
                    epoch_loss = defaultdict(float)
                    x_orig, y = dgl_graph.ndata['feature'], dgl_graph.ndata['batch']
                    spot_quality_mask = dgl_graph.ndata['spot_quality']
                    x = self.z_layer.zscore(x_orig, y)
                    v0 = F.dropout(x.clone().detach(), p=0.5, training=True)
                    v1 = F.dropout(x.clone().detach(), p=0.5, training=True)
                    _, mean0, _ = self.encoder(v0, y, dgl_graph)
                    _, mean1, _ = self.encoder(v1, y, dgl_graph)
                    mean0 = self.header(mean0, y)
                    mean1 = self.header(mean1, y)
                    batch_mask = y.unsqueeze(0) != y.unsqueeze(1)
                    # batch_mask = None
                    contrastive_loss = criterion(mean0[spot_quality_mask], mean1[spot_quality_mask], batch_mask=batch_mask, group_ids=y)
                    if graph_loss:
                        graph_loss = graph_rl(dgl_graph, mean0, device)
                    else:
                        graph_loss = torch.tensor(0.0, device=device, requires_grad=True)
                    recon_x, recon_x_scale = self.decoder(mean0, dgl_graph)
                    recon_x_orig = self.z_layer.dezscore(recon_x, y)
                    if reconstruct_loss == 'orig':
                        recon_loss_mse = F.mse_loss(recon_x_orig[spot_quality_mask], x_orig[spot_quality_mask]) * x_orig.size(-1) / 1
                    elif reconstruct_loss == 'zscore':
                        recon_loss_mse = F.mse_loss(recon_x[spot_quality_mask], x[spot_quality_mask]) * x.size(-1) / 1
                    elif reconstruct_loss == 'mix':
                        recon_loss_mse = F.mse_loss(recon_x[spot_quality_mask], x_orig[spot_quality_mask]) * x.size(-1) / 1
                    elif reconstruct_loss is None:
                        recon_loss_mse = torch.tensor(0.0, device=device, requires_grad=True)
                    loss = {
                        'CL_loss': contrastive_loss,
                        'graph_loss': graph_loss,
                        'recon_loss': recon_loss_mse,
                    }
                    optim.zero_grad()
                    sum(loss.values()).backward()
                    torch.nn.utils.clip_grad_norm_(parameters=self.parameters(), max_norm=10, norm_type=2)
                    optim.step()

                    for k, v in loss.items():
                        epoch_loss[k] += loss[k].item()
                    scheduler.step()
                    epoch_info = ', '.join(['{}={:.4f}'.format(k, v) for k, v in epoch_loss.items()])
                    epoch_info += f', lr: {round(optim.param_groups[0]["lr"], 8)}'
                    tq.set_postfix_str(epoch_info)

        return adata
