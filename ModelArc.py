from typing import Callable, Any, Dict

import lightning as L
import pytorch_lightning as pl
import torch
import torchmetrics
# from pl_bolts.optimizers import LinearWarmupCosineAnnealingLR
from torch import nn

from cellm.components.cell_to_cell import CellToCellPytorchTransformer
from cellm.components.cell_to_output import CellToOutputMLP
from cellm.components.gene_to_cell import GeneToCellLinear,GeneToCellMLP,GeneToCellGMLP
from cellm.components.masking import Masking
from cellm.data.data_structures import CellSample
import pickle
import json
from torch.nn import functional as F
from torchmetrics.regression import MeanAbsolutePercentageError

# class CellClassifyModel(pl.LightningModule):
#     def __init__(self, num_genes, lr: float = 1e-03, weight_decay: float = 0., dropout: float = 0., text_emb = False, attn = 'linear_attn', n_dim = 1024, classify_mode = 'binary', num_layers=2, label_smoothing=0.0, logit_adjustment=False, residual=False, batchnorm = False, include_tissue=False, uncertainty=False, noise_robust=False, label_weight = False, mask_training = False, decoupling = False, n_hidden = 512, n_hidden_num = 2, contras=False, contras_ct = False, gmlp_seqlen = 100, disease_number=2, age_test=True):
#         super().__init__()
#         self.num_genes = num_genes
#         self.disease_number = disease_number
#         self.mask_training = mask_training
#         self.lr = lr
#         self.weight_decay = weight_decay
#         self.attn = attn
        
#         if age_test:
#             self.age_test = 0.001
#             self.age_loss = nn.MSELoss()
#         else:
#             self.age_test = 0
#         if residual:
#                 self.gene_to_cell_encoder = GeneToCellMLP(self.num_genes, latent_dim=n_dim, hidden_dim = [n_hidden] * n_hidden_num, residual=residual, batchnorm=batchnorm, dropout = dropout)
#         else:
#                 self.gene_to_cell_encoder = GeneToCellLinear(self.num_genes, latent_dim=n_dim)

#         if attn  == 'transformer':
#             self.cell_to_cell_encoder = CellToCellPytorchTransformer(n_dim , n_heads=4, num_layers=num_layers, single_cell_only=False)

#         self.cell_to_output_encoder = CellToOutputMLP(input_dim=n_dim , output_dim=self.disease_number, hidden_dim=[n_hidden] * n_hidden_num, dropout=dropout,residual=residual, batchnorm=batchnorm) # can be 512, 512
#         if age_test:
#             self.cell_to_output_encoder_age = CellToOutputMLP(input_dim=n_dim , output_dim=1, hidden_dim=[n_hidden] * n_hidden_num, dropout=dropout,residual=residual, batchnorm=batchnorm) # can be 512, 512
        
#         self.classify_mode = classify_mode


#         self.uncertainty = uncertainty 

#         self.logit_adjustment = logit_adjustment
#         self.include_tissue = include_tissue
#         self.label_weight = label_weight
#         self.text_emb = text_emb
#         self.contras = False
#         self.contras_ct = False

#         if attn == 'nonlinear_attn':
#             self.attention = nn.Sequential(
#                 nn.Linear(n_dim , n_dim ), # matrix V
#                 nn.Tanh(),
#                 # nn.PReLU(),
#                 nn.Linear(n_dim, 1) # matrix w (or vector w if self.ATTENTION_BRANCHES==1)
#             )

#         self.noise_robust = noise_robust
#         self.mask_training = mask_training

#         if self.mask_training:
#             self.mask_loss = nn.MSELoss(reduction='none')
#             self.cell_to_rec = CellToOutputMLP(input_dim=n_dim, output_dim=self.num_genes, hidden_dim=[n_hidden] * n_hidden_num)

#         self.decoupling = decoupling
#         if self.decoupling:
#             for param in self.gene_to_cell_encoder.parameters():
#                 param.requires_grad = False
#             self.cell_to_output_encoder = CellToOutputMLP(input_dim=n_dim , output_dim=self.disease_number, hidden_dim=[n_hidden] * n_hidden_num, dropout=dropout,residual=residual, batchnorm=batchnorm) # can be 512, 512, init this module

#         self.loss_func = self.get_loss_func(label_smoothing = label_smoothing)
#         self.metrics = self.get_metrics()
#     def get_metrics(self) -> Dict[str, Callable[[torch.tensor, torch.tensor], torch.tensor]]:
#         metrics = dict()
#         metrics['accuracy'] = torchmetrics.Accuracy(task="multiclass", num_classes= self.disease_number)
#         return metrics

#     def compute_loss(self, preds: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
#         loss = self.loss_func(preds, gt).mean()
#         return loss

#     def weighted_average_nonlinear(self, x):
#         # avg_atten = torch.nn.functional.softmax(x, dim=1)
#         # x_ = x * avg_atten 
#         attn = self.attention(x)
#         attn = torch.nn.functional.softmax(attn, dim=1)
#         x_ = attn * x
#         return x_.sum(axis=1)

#     def visualize_attention(self, x):
#         attn = self.attention(x)
#         attn = torch.nn.functional.softmax(attn, dim=1)
#         return attn[:,:,0]
        

#     def weighted_average(self, x):
#         avg_atten = torch.nn.functional.softmax(x, dim=1)
#         x_ = x * avg_atten 
#         return x_.sum(axis=1)

#     def compute_step(self, batch, prefix: str, log=True) -> torch.Tensor:
#         x = batch['x']
#         y_label = batch['y'].T[0]
#         if (prefix == 'train') and self.noise_robust:
#             x = torch.cat((x, x + torch.randn(x.shape).to(self.device)), 0)
#             y_label = torch.cat((y_label,y_label), 0)
            
#         if self.mask_training:
#             if hasattr(batch, 'mask'):  # precomputed mask
#                 mask = batch.mask
#                 x_masked, mask = self.masking_strategy.apply_mask(x, mask)
#             else:
#                 x_masked, mask = self.masking_strategy(x)
        
#             o = self.gene_to_cell_encoder(x_masked)  # batch x sample x cell
#         else:
#             o = self.gene_to_cell_encoder(x)  # batch x sample x cell
            
#         if self.age_test:
#             o_arg = self.gene_to_cell_encoder(batch['x_arg'])  # batch x sample x cell
    

#         if self.attn == 'mean':
#             o_ = o.mean(axis=1) # should be sample x embeddings
#         elif self.attn == 'linear_attn':
#             o_ = self.weighted_average(o)
#         elif self.attn == 'nonlinear_attn':
#             o_ = self.weighted_average_nonlinear(o)
#         elif self.attn == 'transformer':
#             o = self.cell_to_cell_encoder(o)
#             o_ = o.mean(axis=1) # should be sample x embeddings
#         elif self.attn == 'gmlp':
#             o = self.cell_to_cell_encoder(o)
#             o_ = o.mean(axis=1) # should be sample x embeddings
#         elif self.attn == 'gated attention':
#             A_V = self.attention_V(o)  # NxD
#             A_U = self.attention_U(o)  # NxD
#             A = self.attention_weights(A_V * A_U)  # element wise multiplication # Nx1
#             A = torch.nn.functional.softmax(A.transpose(-1, -2), dim=-1)
#             o_ = torch.bmm(A, o).squeeze(dim=1)
            
#         preds = self.cell_to_output_encoder(o_)  # sample x logits
        
#         if self.age_test:
#             o = o_arg
#             if self.attn == 'mean':
#                 o_arg = o.mean(axis=1) # should be sample x embeddings
#             elif self.attn == 'linear_attn':
#                 o_arg = self.weighted_average(o)
#             elif self.attn == 'nonlinear_attn':
#                 o_arg = self.weighted_average_nonlinear(o)
#             elif self.attn == 'transformer':
#                 o = self.cell_to_cell_encoder(o)
#                 o_arg = o.mean(axis=1) # should be sample x embeddings
#             elif self.attn == 'gmlp':
#                 o = self.cell_to_cell_encoder(o)
#                 o_arg = o.mean(axis=1) # should be sample x embeddings
#             elif self.attn == 'gated attention':
#                 A_V = self.attention_V(o)  # NxD
#                 A_U = self.attention_U(o)  # NxD
#                 A = self.attention_weights(A_V * A_U)  # element wise multiplication # Nx1
#                 A = torch.nn.functional.softmax(A.transpose(-1, -2), dim=-1)
#                 o_arg = torch.bmm(A, o).squeeze(dim=1)

#         if self.logit_adjustment:
#             preds = preds + self.logit_adj.to(o.device)
#         gt = y_label # change it to y as labels
        
#         loss = self.compute_loss(preds, gt)
#         if self.age_test:
#             preds_age = self.cell_to_output_encoder_age(o_)
#             age_info = batch['age']
#             indices = (age_info != -1).nonzero(as_tuple=True)[0]
#             pred_age = preds_age[indices]
#             obs_age = age_info[indices]
#             age_loss = self.age_test*self.age_loss(pred_age,obs_age)
            
#             age_nolabel_arg = self.cell_to_output_encoder_age(o_arg)
#             loss_match = self.age_loss(age_nolabel_arg,  pred_age)
            
#             loss += age_loss
#             loss += loss_match
            
            
# #             indices_arg = (age_info == -1).nonzero(as_tuple=True)[0]
# #             if len(indices_arg)>0:
# #                 #consistency loss for no label sample
# #                 age_nolabel = preds_age[indices_arg]
# #                 age_nolabel_arg = self.cell_to_output_encoder_age(o_arg)[indices_arg]
# #                 loss_match = self.age_loss(age_nolabel_arg, age_nolabel)
# # #             print(loss)
# # #             print(loss_match)
# # #             print(age_loss)
# #                 loss += loss_match
# #             loss += age_loss

#         if self.contras_ct:
#             for i in range(len(o)):
#                 o_filter = o[i,:,:]
#                 loss += self.contras_ct * self.loss_ssf_con(o_filter, batch.celltype_label[i])

#         if self.contras:
#             loss += self.contras * self.loss_ssf_con(o_, gt)

#         if self.mask_training:
#             o = self.cell_to_rec(o)
#             # loss: keep only masked genes (mask=False), and not padded cells (pad=True)
#             loss_mask = (~mask) & batch.pad[..., None]
    
#             preds_masked = o[loss_mask]
#             gt_masked = x[loss_mask]
    
#             loss += self.mask_loss(preds_masked, gt_masked).mean()

#         # text embeddings similarity learning
#         if self.text_emb:
#             loss += self.loss_ssf(o_, batch.disease_emb)

#         if self.include_tissue != False:
#             o_t = self.cell_to_output_tissue_encoder(o_)
#             if self.uncertainty:
#                 loss = self.uw_class(torch.stack((loss, self.compute_loss(o_t, batch.tissue_label))))
#             else:
#                 loss += self.compute_loss(o_t, batch.tissue_label)

#         if log:
#             self.log(f"{prefix}_loss", loss.item(), prog_bar=True, sync_dist=True)
#             # self._log_metric(prefix, preds, gt)

#         if prefix == 'val':
#             self._log_metric(prefix, preds, gt)
# #         print(loss)
#         return loss

#     def _log_metric(self, prefix: str, logits: torch.Tensor, gt: torch.Tensor):
#         for metric_name, metric_func in self.metrics.items():
#             metric_str = f"{prefix}_{metric_name}"
#             metric_func.update(logits, gt)

#     def training_step(self, batch, batch_idx) -> torch.Tensor:
#         return self.compute_step(batch, prefix='train')

#     def validation_step(self, batch, batch_idx) -> torch.Tensor:
#         return self.compute_step(batch, prefix='val')
        
#     def on_validation_epoch_end(self):
#         for metric_name, metric_func in self.metrics.items():
#             metric_str = f"val_{metric_name}"
#             self.log(metric_str, metric_func.compute(), prog_bar=True, sync_dist=True, on_step=False, on_epoch=True)
#             metric_func.reset()

#     def test_step(self, batch, batch_idx) -> torch.Tensor:
#         return self.compute_step(batch, prefix='test')
    
#     def general_compute(self, batch, batch_idx) -> torch.Tensor:
#         if torch.cuda.is_available():
#             x = batch['x'].cuda()
#             pad = batch['x'].cuda()
#         else:
#             x = batch['x']
#             pad = batch['x']
#         o = self.gene_to_cell_encoder(x)
#         y_label = batch['y']
#         if self.attn == 'mean':
#             o_ = o.mean(axis=1) # should be sample x embeddings
#         elif self.attn == 'linear_attn':
#             o_ = self.weighted_average(o)
#         elif self.attn == 'nonlinear_attn':
#             o_ = self.weighted_average_nonlinear(o)
#         elif self.attn == 'transformer':
#             o = self.cell_to_cell_encoder(o)
#             o_ = o.mean(axis=1) # should be sample x embeddings
#         elif self.attn == 'gmlp':
#             o = self.cell_to_cell_encoder(o)
#             o_ = o.mean(axis=1) # should be sample x embeddings
#         elif self.attn == 'gated attention':
#             A_V = self.attention_V(o)  # Nxdim
#             A_U = self.attention_U(o)  # Nxdim
#             A = self.attention_weights(A_V * A_U)  
#             A = torch.transpose(A, -1, -2)  # 1xN
#             A = F.softmax(A, dim=-1)  # softmax over N
#             o_ = torch.bmm(A, o).squeeze(dim=1)
#         return o_
        

#     def obtain_annotation(self, batch, batch_index):
#         o = self.general_compute(batch, batch_index)
#         o = self.cell_to_output_encoder(o)  # batch x sample x cell

#         if self.logit_adjustment:
#             o = o + self.logit_adj.to(o.device)
#         preds = o
#         _, predicted = torch.max(preds, 1)
#         probs = torch.softmax(o, 1)
#         return predicted, probs
    

#     def obtain_age(self, batch, batch_index):
#         o = self.general_compute(batch, batch_index)
#         o = self.cell_to_output_encoder_age(o)  # batch x sample x cell

#         if self.logit_adjustment:
#             o = o + self.logit_adj.to(o.device)
#         preds = o
#         return preds
    
#     def configure_optimizers(self) -> Dict[str, Any]:
#         optimizer = torch.optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
#         return optimizer
    
#     def forward(self,data, pad=None):
#         if torch.cuda.is_available():
#             x = data.cuda()
#             if self.attn == 'transformer':
#                 pad = pad.cuda()
#         else:
#             x = data
#         o = self.gene_to_cell_encoder(x)  # batch x sample x cell
#         if self.attn == 'mean':
#             o_ = o.mean(axis=1) # should be sample x embeddings
#         elif self.attn == 'linear_attn':
#             o_ = self.weighted_average(o)
#         elif self.attn == 'nonlinear_attn':
#             o_ = self.weighted_average_nonlinear(o)
#         elif self.attn == 'transformer':
#             o = self.cell_to_cell_encoder(o, src_key_padding_mask=~pad)
#             o_ = o.mean(axis=1) # should be sample x embeddings
            
#         o = self.cell_to_output_encoder(o_)  # sample x logits
#         return o

#     def get_loss_func(self, label_smoothing) -> nn.Module:
#   #       return nn.CrossEntropyLoss(weight = torch.tensor([ 0.024203821656050957, 0.0021231422505307855,   0.10912951167728238,
#   #  0.02505307855626327,    0.1851380042462845,     0.608067940552017,
#   #  0.02038216560509554,  0.008492569002123142,  0.004670912951167728,
#   # 0.012738853503184714]))
# #         return nn.CrossEntropyLoss(weight = torch.tensor([(148+100)/148, (148+100)/100]))
#         return nn.CrossEntropyLoss()
# #         return nn.BCEWithLogitsLoss()  
#     def on_fit_start(self):
#         # fix metrics devices
#         for k, v in self.metrics.items():
#             self.metrics[k] = v.to(self.device)

#     def on_test_start(self):
#         # fix metrics devices
#         for k, v in self.metrics.items():
#             self.metrics[k] = v.to(self.device)

class CellClassifyModel(pl.LightningModule):
    def __init__(self, num_genes, lr: float = 1e-03, weight_decay: float = 0., dropout: float = 0., text_emb = False, attn = 'linear_attn', n_dim = 1024, classify_mode = 'binary', num_layers=2, label_smoothing=0.0, logit_adjustment=False, residual=False, batchnorm = False, include_tissue=False, uncertainty=False, noise_robust=False, label_weight = False, mask_training = False, decoupling = False, n_hidden = 512, n_hidden_num = 2, contras=False, contras_ct = False, gmlp_seqlen = 100, disease_number=2, age_test=True, gender_test=True):
        super().__init__()
        self.num_genes = num_genes
        self.disease_number = disease_number
        self.mask_training = mask_training
        self.lr = lr
        self.weight_decay = weight_decay
        self.attn = attn
        
        if age_test:
            self.age_test = age_test
            self.age_loss = nn.MSELoss()
        else:
            self.age_test = 0
        if residual:
                self.gene_to_cell_encoder = GeneToCellMLP(self.num_genes, latent_dim=n_dim, hidden_dim = [n_hidden] * n_hidden_num, residual=residual, batchnorm=batchnorm, dropout = dropout)
        else:
                self.gene_to_cell_encoder = GeneToCellLinear(self.num_genes, latent_dim=n_dim)

        if attn  == 'transformer':
            self.cell_to_cell_encoder = CellToCellPytorchTransformer(n_dim , n_heads=4, num_layers=num_layers, single_cell_only=False)

        self.cell_to_output_encoder = CellToOutputMLP(input_dim=n_dim , output_dim=self.disease_number, hidden_dim=[n_hidden] * n_hidden_num, dropout=dropout,residual=residual, batchnorm=batchnorm) # can be 512, 512
        if age_test:
            self.cell_to_output_encoder_age = CellToOutputMLP(input_dim=n_dim , output_dim=1, hidden_dim=[n_hidden] * n_hidden_num, dropout=dropout,residual=residual, batchnorm=batchnorm) # can be 512, 512
        
        if gender_test:
            self.gender_test = True
            self.cell_to_output_encoder_msex = CellToOutputMLP(input_dim=n_dim , output_dim=2, hidden_dim=[n_hidden] * n_hidden_num, dropout=dropout,residual=residual, batchnorm=batchnorm) # can be 512, 512
        
        
        self.classify_mode = classify_mode


        self.uncertainty = uncertainty 

        self.logit_adjustment = logit_adjustment
        self.include_tissue = include_tissue
        self.label_weight = label_weight
        self.text_emb = text_emb
        self.contras = False
        self.contras_ct = False

        if attn == 'nonlinear_attn':
            self.attention = nn.Sequential(
                nn.Linear(n_dim , n_dim ), # matrix V
                nn.Tanh(),
                # nn.PReLU(),
                nn.Linear(n_dim, 1) # matrix w (or vector w if self.ATTENTION_BRANCHES==1)
            )

        self.noise_robust = noise_robust
        self.mask_training = mask_training

        if self.mask_training:
            self.mask_loss = nn.MSELoss(reduction='none')
            self.cell_to_rec = CellToOutputMLP(input_dim=n_dim, output_dim=self.num_genes, hidden_dim=[n_hidden] * n_hidden_num)

        self.decoupling = decoupling
        if self.decoupling:
            for param in self.gene_to_cell_encoder.parameters():
                param.requires_grad = False
            self.cell_to_output_encoder = CellToOutputMLP(input_dim=n_dim , output_dim=self.disease_number, hidden_dim=[n_hidden] * n_hidden_num, dropout=dropout,residual=residual, batchnorm=batchnorm) # can be 512, 512, init this module

        self.loss_func = self.get_loss_func(label_smoothing = label_smoothing)
        self.metrics = self.get_metrics()
    def get_metrics(self) -> Dict[str, Callable[[torch.tensor, torch.tensor], torch.tensor]]:
        metrics = dict()
        metrics['accuracy'] = torchmetrics.Accuracy(task="multiclass", num_classes= self.disease_number)
        return metrics

    def compute_loss(self, preds: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        loss = self.loss_func(preds, gt).mean()
        return loss

    def weighted_average_nonlinear(self, x):
        # avg_atten = torch.nn.functional.softmax(x, dim=1)
        # x_ = x * avg_atten 
        attn = self.attention(x)
        attn = torch.nn.functional.softmax(attn, dim=1)
        x_ = attn * x
        return x_.sum(axis=1)

    def visualize_attention(self, x):
        attn = self.attention(x)
        attn = torch.nn.functional.softmax(attn, dim=1)
        return attn[:,:,0]
        

    def weighted_average(self, x):
        avg_atten = torch.nn.functional.softmax(x, dim=1)
        x_ = x * avg_atten 
        return x_.sum(axis=1)

    def compute_step(self, batch, prefix: str, log=True) -> torch.Tensor:
        x = batch['x']
        y_label = batch['y'].T[0]
        if (prefix == 'train') and self.noise_robust:
            x = torch.cat((x, x + torch.randn(x.shape).to(self.device)), 0)
            y_label = torch.cat((y_label,y_label), 0)
            
        if self.mask_training:
            if hasattr(batch, 'mask'):  # precomputed mask
                mask = batch.mask
                x_masked, mask = self.masking_strategy.apply_mask(x, mask)
            else:
                x_masked, mask = self.masking_strategy(x)
        
            o = self.gene_to_cell_encoder(x_masked)  # batch x sample x cell
        else:
            o = self.gene_to_cell_encoder(x)  # batch x sample x cell
            
        if self.age_test:
            o_arg = self.gene_to_cell_encoder(batch['x_arg'])  # batch x sample x cell
    

        if self.attn == 'mean':
            o_ = o.mean(axis=1) # should be sample x embeddings
        elif self.attn == 'linear_attn':
            o_ = self.weighted_average(o)
        elif self.attn == 'nonlinear_attn':
            o_ = self.weighted_average_nonlinear(o)
        elif self.attn == 'transformer':
            o = self.cell_to_cell_encoder(o)
            o_ = o.mean(axis=1) # should be sample x embeddings
        elif self.attn == 'gmlp':
            o = self.cell_to_cell_encoder(o)
            o_ = o.mean(axis=1) # should be sample x embeddings
        elif self.attn == 'gated attention':
            A_V = self.attention_V(o)  # NxD
            A_U = self.attention_U(o)  # NxD
            A = self.attention_weights(A_V * A_U)  # element wise multiplication # Nx1
            A = torch.nn.functional.softmax(A.transpose(-1, -2), dim=-1)
            o_ = torch.bmm(A, o).squeeze(dim=1)
            
        preds = self.cell_to_output_encoder(o_)  # sample x logits
        
        if self.age_test:
            o = o_arg
            if self.attn == 'mean':
                o_arg = o.mean(axis=1) # should be sample x embeddings
            elif self.attn == 'linear_attn':
                o_arg = self.weighted_average(o)
            elif self.attn == 'nonlinear_attn':
                o_arg = self.weighted_average_nonlinear(o)
            elif self.attn == 'transformer':
                o = self.cell_to_cell_encoder(o)
                o_arg = o.mean(axis=1) # should be sample x embeddings
            elif self.attn == 'gmlp':
                o = self.cell_to_cell_encoder(o)
                o_arg = o.mean(axis=1) # should be sample x embeddings
            elif self.attn == 'gated attention':
                A_V = self.attention_V(o)  # NxD
                A_U = self.attention_U(o)  # NxD
                A = self.attention_weights(A_V * A_U)  # element wise multiplication # Nx1
                A = torch.nn.functional.softmax(A.transpose(-1, -2), dim=-1)
                o_arg = torch.bmm(A, o).squeeze(dim=1)

        if self.logit_adjustment:
            preds = preds + self.logit_adj.to(o.device)
        gt = y_label # change it to y as labels
        
        loss = self.compute_loss(preds, gt)
        if self.age_test:
            preds_age = self.cell_to_output_encoder_age(o_)
            age_info = batch['age']
            indices = (age_info != -1).nonzero(as_tuple=True)[0]
            pred_age = preds_age[indices]
            obs_age = age_info[indices]
            age_loss = self.age_test*self.age_loss(pred_age,obs_age)
            
            age_nolabel_arg = self.cell_to_output_encoder_age(o_arg)
            loss_match = 1-torch.nn.functional.cosine_similarity(age_nolabel_arg,  pred_age).mean()
            
            loss += age_loss
            loss += loss_match

        if self.gender_test:
            preds_msex = self.cell_to_output_encoder_msex(o_)
            msex_loss = self.compute_loss(preds_msex, batch['msex'].T[0])
            loss += msex_loss

        if self.contras_ct:
            for i in range(len(o)):
                o_filter = o[i,:,:]
                loss += self.contras_ct * self.loss_ssf_con(o_filter, batch.celltype_label[i])

        if self.contras:
            loss += self.contras * self.loss_ssf_con(o_, gt)

        if self.mask_training:
            o = self.cell_to_rec(o)
            # loss: keep only masked genes (mask=False), and not padded cells (pad=True)
            loss_mask = (~mask) & batch.pad[..., None]
    
            preds_masked = o[loss_mask]
            gt_masked = x[loss_mask]
    
            loss += self.mask_loss(preds_masked, gt_masked).mean()

        # text embeddings similarity learning
        if self.text_emb:
            loss += self.loss_ssf(o_, batch.disease_emb)

        if self.include_tissue != False:
            o_t = self.cell_to_output_tissue_encoder(o_)
            if self.uncertainty:
                loss = self.uw_class(torch.stack((loss, self.compute_loss(o_t, batch.tissue_label))))
            else:
                loss += self.compute_loss(o_t, batch.tissue_label)

        if log:
            self.log(f"{prefix}_loss", loss.item(), prog_bar=True, sync_dist=True)
            # self._log_metric(prefix, preds, gt)

        if prefix == 'val':
            self._log_metric(prefix, preds, gt)
#         print(loss)
        return loss

    def _log_metric(self, prefix: str, logits: torch.Tensor, gt: torch.Tensor):
        for metric_name, metric_func in self.metrics.items():
            metric_str = f"{prefix}_{metric_name}"
            metric_func.update(logits, gt)

    def training_step(self, batch, batch_idx) -> torch.Tensor:
        return self.compute_step(batch, prefix='train')

    def validation_step(self, batch, batch_idx) -> torch.Tensor:
        return self.compute_step(batch, prefix='val')
        
    def on_validation_epoch_end(self):
        for metric_name, metric_func in self.metrics.items():
            metric_str = f"val_{metric_name}"
            self.log(metric_str, metric_func.compute(), prog_bar=True, sync_dist=True, on_step=False, on_epoch=True)
            metric_func.reset()

    def test_step(self, batch, batch_idx) -> torch.Tensor:
        return self.compute_step(batch, prefix='test')
    
    def general_compute(self, batch, batch_idx) -> torch.Tensor:
        if torch.cuda.is_available():
            x = batch['x'].cuda()
            pad = batch['x'].cuda()
        else:
            x = batch['x']
            pad = batch['x']
        o = self.gene_to_cell_encoder(x)
        y_label = batch['y']
        if self.attn == 'mean':
            o_ = o.mean(axis=1) # should be sample x embeddings
        elif self.attn == 'linear_attn':
            o_ = self.weighted_average(o)
        elif self.attn == 'nonlinear_attn':
            o_ = self.weighted_average_nonlinear(o)
        elif self.attn == 'transformer':
            o = self.cell_to_cell_encoder(o)
            o_ = o.mean(axis=1) # should be sample x embeddings
        elif self.attn == 'gmlp':
            o = self.cell_to_cell_encoder(o)
            o_ = o.mean(axis=1) # should be sample x embeddings
        elif self.attn == 'gated attention':
            A_V = self.attention_V(o)  # Nxdim
            A_U = self.attention_U(o)  # Nxdim
            A = self.attention_weights(A_V * A_U)  
            A = torch.transpose(A, -1, -2)  # 1xN
            A = F.softmax(A, dim=-1)  # softmax over N
            o_ = torch.bmm(A, o).squeeze(dim=1)
        return o_
        

    def obtain_annotation(self, batch, batch_index):
        o = self.general_compute(batch, batch_index)
        o = self.cell_to_output_encoder(o)  # batch x sample x cell

        if self.logit_adjustment:
            o = o + self.logit_adj.to(o.device)
        preds = o
        _, predicted = torch.max(preds, 1)
        probs = torch.softmax(o, 1)
        return predicted, probs
    
    def obtain_gender(self, batch, batch_index):
        o = self.general_compute(batch, batch_index)
        o = self.cell_to_output_encoder_msex(o)  # batch x sample x cell

        if self.logit_adjustment:
            o = o + self.logit_adj.to(o.device)
        preds = o
        _, predicted = torch.max(preds, 1)
        probs = torch.softmax(o, 1)
        return predicted, probs
    

    def obtain_age(self, batch, batch_index):
        o = self.general_compute(batch, batch_index)
        o = self.cell_to_output_encoder_age(o)  # batch x sample x cell

        if self.logit_adjustment:
            o = o + self.logit_adj.to(o.device)
        preds = o
        return preds
    
    def configure_optimizers(self) -> Dict[str, Any]:
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        return optimizer
    
    def forward(self,data, pad=None):
        if torch.cuda.is_available():
            x = data.cuda()
            if self.attn == 'transformer':
                pad = pad.cuda()
        else:
            x = data
        o = self.gene_to_cell_encoder(x)  # batch x sample x cell
        if self.attn == 'mean':
            o_ = o.mean(axis=1) # should be sample x embeddings
        elif self.attn == 'linear_attn':
            o_ = self.weighted_average(o)
        elif self.attn == 'nonlinear_attn':
            o_ = self.weighted_average_nonlinear(o)
        elif self.attn == 'transformer':
            o = self.cell_to_cell_encoder(o, src_key_padding_mask=~pad)
            o_ = o.mean(axis=1) # should be sample x embeddings
            
        o = self.cell_to_output_encoder(o_)  # sample x logits
        return o
    
    def forward_age(self,data, pad=None):
        if torch.cuda.is_available():
            x = data.cuda()
            if self.attn == 'transformer':
                pad = pad.cuda()
        else:
            x = data
        o = self.gene_to_cell_encoder(x)  # batch x sample x cell
        if self.attn == 'mean':
            o_ = o.mean(axis=1) # should be sample x embeddings
        elif self.attn == 'linear_attn':
            o_ = self.weighted_average(o)
        elif self.attn == 'nonlinear_attn':
            o_ = self.weighted_average_nonlinear(o)
        elif self.attn == 'transformer':
            o = self.cell_to_cell_encoder(o, src_key_padding_mask=~pad)
            o_ = o.mean(axis=1) # should be sample x embeddings
            
        o = self.cell_to_output_encoder_age(o_)  # sample x logits
        return o
    
    def forward_gender(self,data, pad=None):
        if torch.cuda.is_available():
            x = data.cuda()
            if self.attn == 'transformer':
                pad = pad.cuda()
        else:
            x = data
        o = self.gene_to_cell_encoder(x)  # batch x sample x cell
        if self.attn == 'mean':
            o_ = o.mean(axis=1) # should be sample x embeddings
        elif self.attn == 'linear_attn':
            o_ = self.weighted_average(o)
        elif self.attn == 'nonlinear_attn':
            o_ = self.weighted_average_nonlinear(o)
        elif self.attn == 'transformer':
            o = self.cell_to_cell_encoder(o, src_key_padding_mask=~pad)
            o_ = o.mean(axis=1) # should be sample x embeddings
            
        o = self.cell_to_output_encoder_msex(o_)  # sample x logits
        return o

    def get_loss_func(self, label_smoothing) -> nn.Module:
        return nn.CrossEntropyLoss()
    def on_fit_start(self):
        # fix metrics devices
        for k, v in self.metrics.items():
            self.metrics[k] = v.to(self.device)

    def on_test_start(self):
        # fix metrics devices
        for k, v in self.metrics.items():
            self.metrics[k] = v.to(self.device)