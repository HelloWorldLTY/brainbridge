# To run this method with less memory requirement, you must first store the mapped gene expression profiles from each path under a given path.
# In this example, the path is /home/tl688/pitl688/scbigbrain/per_batch_npy/

import scanpy as sc
import numpy as np
import pandas as pd

import numpy as np



import torch

df_train = pd.read_csv("./fulldata_rosmap_allendata_ageupdate_sexupdate.csv")


#dftrain modify age as augumentation
np.random.seed(2024)
df_train[df_train['age_death'] =="90+"]['batch'].unique()
arug_age_list = {}

for item in df_train[df_train['age_death'] =="90+"]['batch'].unique():
    arug_age_list[item] = 90 + np.random.randint(0,10)

for batchdata in df_train[df_train['age_death'] =="90+"]['batch'].unique():
    df_train.loc[df_train['batch'] == batchdata,'age_death'] = arug_age_list[ batchdata]


df_train.loc[df_train['study'] == 0,'disease'] = [(not i)*1 for i in df_train.loc[df_train['study'] == 0,'disease'].values] #fix ad labe;


ct1 = df_train[df_train['study'] == 0]['age_death'].unique()
ct2 = df_train[df_train['study'] == 1]['age_death'].unique()
ct3 = df_train[df_train['study'] == 2]['age_death'].unique()


df_train[df_train['study'] == 0]['age_death']

map_age_dict = {}

for item in ct1:
    if item == '90+':
        map_age_dict[item] = 90.0 
    else:
        map_age_dict[item] = round(float(item),1)
for item in ct2:
    if item == 'Less than 65 years old':
        map_age_dict[item] = 65.0
    else:
        map_age_dict[item] = float(item)
    
for item in ct3:
    if item == 'Less than 65 years old':
        map_age_dict[item] = 65.0
    else:
        map_age_dict[item] = float(item)


df_train['batch'] = [str(i) for i in df_train['batch'].values]
df_train['batch'] = df_train['batch'] .astype('category')

batch_list = sorted(set(df_train['batch'].values))

import sklearn.model_selection

train_batch,test_batch = sklearn.model_selection.train_test_split(batch_list, test_size=0.1, random_state=2024)
train_batch,valid_batch = sklearn.model_selection.train_test_split(train_batch, test_size=0.1, random_state=2024)

df = df_train.copy()

df_train = df[df['batch'].isin(train_batch)]
df_valid = df[df['batch'].isin(valid_batch)]
df_test = df[df['batch'].isin(test_batch)]

import pytorch_lightning as pl
pl.seed_everything(2024)

import sys
sys.path.append("./pascient/")
sys.path.append("./pascient/cellm/")
sys.path.append("./pascient/build/lib/cellm/")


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

from torch.utils.data import DataLoader, Dataset
import numpy as np
from torch.utils.data import DataLoader, Dataset
import numpy as np
class REGDataset_fixindex(Dataset):
    def __init__(self,
                 adata,
                 sample_times=32,
                 sample_cell_size = 500,
                 map_age_dict = map_age_dict
                ):

        self.adata = adata
#         self.label_match = count_list
        self.batch_list = list(self.adata['batch'].unique())
        self.sample_times = sample_times
        self.train_len = len(self.batch_list)
        self.sample_cell_size = sample_cell_size
        self.map_age_dict = map_age_dict

        self.batch_index_map = {}
        self.batch_index_map_index = {}
        self.fp_list = {}
        
        for item in self.batch_list:
            self.batch_index_map[item] = self.adata[self.adata['batch'] == item].index
            self.batch_index_map_index[item] = [i for i in range(len(self.batch_index_map[item]))]
            
            filename = f'/home/tl688/pitl688/scbigbrain/per_batch_npy/{item}_save.npy'
            array_cell = len(self.batch_index_map[item])
            array_gene = 21797
            shape = (array_cell ,array_gene)
            dtype = np.float32
            fp = np.memmap(filename, dtype=dtype, mode='r', shape=shape)
            self.fp_list[item] = fp
            
    def __len__(self):
        return self.sample_times

    def __getitem__(self, index):
        if index == self.sample_times:
            return x[i]
        batch_id = self.batch_list[index% self.train_len ]
        batch_data_index = self.batch_index_map[batch_id]
        adata_sub = self.adata.loc[batch_data_index]
        len_data = len(adata_sub)
        if self.sample_cell_size > len_data:
            x_base = np.array(self.fp_list[batch_id][:,:])
            x_base = torch.from_numpy(x_base)
            extracted_index = self.batch_index_map_index[batch_id]
            np.random.seed(index)
            arg_index = np.random.choice(extracted_index, size=self.sample_cell_size, replace=True)
#             arg_index = sorted(arg_index)
            x = x_base[arg_index]
            np.random.seed(index+1)
            arg_index = np.random.choice(extracted_index, size=self.sample_cell_size, replace=True)
#             arg_index = sorted(arg_index)
            input_data_same = x_base[arg_index]
            
        else:
            extracted_index = self.batch_index_map_index[batch_id]
            np.random.seed(index)
            arg_index = np.random.choice(extracted_index, size=self.sample_cell_size, replace=False)
            arg_index = sorted(arg_index)
            x = torch.from_numpy(np.array(self.fp_list[batch_id][arg_index,:]))
            np.random.seed(index+1)
            arg_index = np.random.choice(extracted_index, size=self.sample_cell_size, replace=False)
            arg_index = sorted(arg_index)
            input_data_same = torch.from_numpy(np.array(self.fp_list[batch_id][arg_index,:]))
        
        label = torch.FloatTensor([adata_sub.disease.iloc[0]]).long()
        age = torch.FloatTensor([self.map_age_dict[adata_sub.age_death.iloc[0]]])
        msex = torch.FloatTensor([adata_sub.msex.iloc[0]]).long()
        
        return {"x":x, "y":label, "age":age, "x_arg":input_data_same, 'msex':msex}

class REGDataset(Dataset):
    def __init__(self,
                 adata,
                 sample_times=32,
                 sample_cell_size = 500,
                 map_age_dict = map_age_dict
                ):

        self.adata = adata
#         self.label_match = count_list
        self.batch_list = list(self.adata['batch'].unique())
        self.sample_times = sample_times
        self.train_len = len(self.batch_list)
        self.sample_cell_size = sample_cell_size
        self.map_age_dict = map_age_dict

        self.batch_index_map = {}
        self.batch_index_map_index = {}
        self.fp_list = {}
        
        for item in self.batch_list:
            self.batch_index_map[item] = self.adata[self.adata['batch'] == item].index
            self.batch_index_map_index[item] = [i for i in range(len(self.batch_index_map[item]))]
            
            filename = f'/home/tl688/pitl688/scbigbrain/per_batch_npy/{item}_save.npy'
            array_cell = len(self.batch_index_map[item])
            array_gene = 21797
            shape = (array_cell ,array_gene)
            dtype = np.float32
            fp = np.memmap(filename, dtype=dtype, mode='r', shape=shape)
            self.fp_list[item] = fp
            
    def __len__(self):
        return self.sample_times

    def __getitem__(self, index):
        if index == self.sample_times:
            return x[i]
        batch_id = self.batch_list[index% self.train_len ]
        batch_data_index = self.batch_index_map[batch_id]
        adata_sub = self.adata.loc[batch_data_index]
        len_data = len(adata_sub)
        if self.sample_cell_size > len_data:
            x_base = np.array(self.fp_list[batch_id][:,:])
            x_base = torch.from_numpy(x_base)
            extracted_index = self.batch_index_map_index[batch_id]
            arg_index = np.random.choice(extracted_index, size=self.sample_cell_size, replace=True)
            arg_index = sorted(arg_index)
            x = x_base[arg_index]
            arg_index = np.random.choice(extracted_index, size=self.sample_cell_size, replace=True)
            arg_index = sorted(arg_index)
            input_data_same = x_base[arg_index]
            
        else:
            extracted_index = self.batch_index_map_index[batch_id]
            arg_index = np.random.choice(extracted_index, size=self.sample_cell_size, replace=False)
            arg_index = sorted(arg_index)
            x = torch.from_numpy(np.array(self.fp_list[batch_id][arg_index,:]))
            arg_index = np.random.choice(extracted_index, size=self.sample_cell_size, replace=False)
            arg_index = sorted(arg_index)
            input_data_same = torch.from_numpy(np.array(self.fp_list[batch_id][arg_index,:]))
        
        label = torch.FloatTensor([adata_sub.disease.iloc[0]]).long()
        age = torch.FloatTensor([self.map_age_dict[adata_sub.age_death.iloc[0]]])
        msex = torch.FloatTensor([adata_sub.msex.iloc[0]]).long()
        
        return {"x":x, "y":label, "age":age, "x_arg":input_data_same, 'msex':msex}
    
    
    

import imblearn
dl = imblearn.over_sampling.RandomOverSampler(random_state=2024)

batch_list = np.array(df_train['batch'].unique())
X = [i for i in range(len(batch_list))]
# y = 
y = []
for item in batch_list:
    label_y = df_train[df_train['batch']==item].disease.iloc[0]
    y.append(label_y)

X_res, y_res = dl.fit_resample(np.array(X).reshape(-1,1), y)

update_index = X_res.T[0]


batch_list_update = batch_list[update_index ]

np.random.seed(2024)
np.random.shuffle(batch_list_update)


train_dataset_new = REGDataset(df_train, len(batch_list_update)*20,sample_cell_size = 500)
train_dataset_new.batch_list = batch_list_update
train_dataset_new.train_len = len(batch_list_update)

valid_dataset = REGDataset(df_valid, len(valid_batch), sample_cell_size = 500,)

lr = 1e-4
attn_mode = 'linear_attn'
array_gene = 21797


# In[141]:


# 99/100


# In[142]:

import ModelArc
model = ModelArc.CellClassifyModel(num_genes=array_gene, lr=lr, attn = attn_mode, residual=False, n_dim=32, n_hidden=32, dropout=0.5, age_test=0.0001, gender_test=True)
import os
import pytorch_lightning as pl
import shutil
# dirpath = f"./largest_classify_ft_diseaseidentify_{lr}_{attn_mode}_alldata_dropout_early10_6464_80data_val20_dropout0.5_includeowndata_pat10/"
dirpath = f"./largest_classify_ft_diseaseidentify_{lr}_{attn_mode}_rosmapallenlargest_agetest_20data_oversample_consistency_3232_64_batch_500cell_dropout0.5_agetest1.0_early20_savetop_nomissingage_testhyper/"


print(dirpath)


experiment = dirpath
if not os.path.exists(experiment):
    os.makedirs(experiment)
else:
    shutil.rmtree(experiment)

train_dataloader = torch.utils.data.DataLoader(train_dataset_new, batch_size=64, shuffle=True, num_workers=5, pin_memory=True)
valid_dataloader = torch.utils.data.DataLoader(valid_dataset, batch_size=32, shuffle=False, num_workers=5, pin_memory=True)

early_stopping_callback = pl.callbacks.early_stopping.EarlyStopping(
    monitor = 'val_loss',
        patience = 10,
    min_delta = 0,
    mode = 'min',
)
    
model_checkpoint_callback = pl.callbacks.ModelCheckpoint(
    dirpath = dirpath,
    filename = 'best_model',
    monitor = 'val_loss',
    mode = 'min',
    save_top_k=4
)
trainer = pl.Trainer(
    max_epochs = 300,
    enable_model_summary = False,  # summary printed already
    callbacks = [
        early_stopping_callback,
        model_checkpoint_callback
    ],
    accelerator='gpu', devices=1#, deterministic=True
)

trainer.fit(model, train_dataloader, valid_dataloader)

best_checkpoint = trainer.checkpoint_callback.best_model_path

print(best_checkpoint)