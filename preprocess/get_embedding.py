import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from unimol.unimol import UniMolModel
from unicore.data import Dictionary
from unimol.unimol_utils import inner_smi2coords, coords2unimol, pad_1d_tokens, pad_2d, pad_coords

import torch
import re
import pandas as pd
import os
import random
import numpy as np
from tqdm import tqdm
from torch.utils.data import Dataset
import argparse
from transformers import AutoTokenizer, AutoModel, T5Tokenizer, T5EncoderModel, EsmForMaskedLM, EsmTokenizer

class MyDataset(Dataset):
    def __init__(self, list_IDs, df, type):
        self.list_IDs = list_IDs
        self.df = df
        self.type = type

    def __len__(self):
        return len(self.list_IDs)

    def __getitem__(self, idx):
        index = self.list_IDs[idx]
        data = self.df.iloc[index][f"{self.type}"]
        if self.type != "SMILES":
            data_id = self.df.iloc[index][f'Protein_id']
        else:
            data_id = self.df.iloc[index][f'{self.type}_id']
        return data_id, data

def process_data(dataset, tokenizer, model, save_path, type, device, max_length):
    os.makedirs(os.path.join(save_path, f"{type}_embeddings"), exist_ok=True)

    model.eval()
    for _, (data_id, data) in enumerate(tqdm(dataset)):
        output_path = f"{save_path}/{type}_embeddings/{data_id}.pt"
        if os.path.exists(output_path):
            continue
            
        token_encoding = tokenizer.encode_plus(
            data,
            add_special_tokens=True,
            max_length=max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        input_ids = token_encoding["input_ids"].to(device)
        attention_mask = token_encoding["attention_mask"].to(device)

        with torch.no_grad():
            if type == "structure":
                seq_emb = model(
                    input_ids=input_ids, 
                    attention_mask=attention_mask, 
                    output_hidden_states=True,
                    return_dict=True,
                ).hidden_states[-1]
            else:
                seq_emb = model(
                    input_ids=input_ids, 
                    attention_mask=attention_mask, 
                    return_dict=True
                ).last_hidden_state

        data = {
            'seq_emb': seq_emb,
            'mask': attention_mask,
        }
    
        torch.save(data, output_path)

def get_seq_embeddings(path, save_path, device):
    tokenizer = T5Tokenizer.from_pretrained(
        "Rostlab/prot_t5_xl_half_uniref50-enc",
        do_lower_case=False,
    )
    model = T5EncoderModel.from_pretrained(
        "Rostlab/prot_t5_xl_half_uniref50-enc",
    )

    model.to(device)

    dataset = pd.read_csv(path)

    data = dataset[["Protein", "Protein_id"]].drop_duplicates(subset='Protein').reset_index(drop=True)
    data["Protein"] = data["Protein"].apply(lambda x: " ".join(re.sub(r"[UZOB]", "X", x)))

    dataset = MyDataset(data.index.values, data, "Protein")

    process_data(dataset, tokenizer, model, save_path, "protein", device, max_length=768)

def get_struc_embeddings(path, save_path, device):
    tokenizer = EsmTokenizer.from_pretrained(
        "Westlake-R/SaProt_650M_AF2",
    )
    model = EsmForMaskedLM.from_pretrained(
        "Westlake-R/SaProt_650M_AF2",
    )

    model.to(device)

    dataset = pd.read_csv(path)

    data = dataset[["Structure", "Protein_id"]].drop_duplicates(subset='Structure').reset_index(drop=True)
    dataset = MyDataset(data.index.values, data, "Structure")

    process_data(dataset, tokenizer, model, save_path, "structure", device, max_length=768)

def get_smiles_embeddings(path, save_path, device):
    
    tokenizer = AutoTokenizer.from_pretrained(
        "ibm/MoLFormer-XL-both-10p1024",
        deterministic_eval=True, trust_remote_code=True
    )
    model = AutoModel.from_pretrained(
        "ibm/MoLFormer-XL-both-10p1024",
        trust_remote_code=True
    )

    model.to(device)

    dataset = pd.read_csv(path) 
    data = dataset[["SMILES", "SMILES_id"]].drop_duplicates(subset='SMILES').reset_index(drop=True)
    dataset = MyDataset(data.index.values, data, "SMILES")

    process_data(dataset, tokenizer, model, save_path, "smiles", device, max_length=278)

def get_unimol_embeddings(data_path, save_path, device):
    dict_name = "mol.dict.txt"
    dictionary = Dictionary.load(os.path.join('dptech/Uni-Mol-Models', dict_name))
    dictionary.add_symbol("[MASK]", is_special=True)

    type = 'unimol'

    dataset = pd.read_csv(data_path)
    data = dataset[["SMILES", "SMILES_id"]].drop_duplicates(subset='SMILES').reset_index(drop=True)
    dataset = MyDataset(data.index.values, data, "SMILES")

    model = UniMolModel(path="dptech/Uni-Mol-Models")
    model.to(device)

    model.eval()
    os.makedirs(os.path.join(save_path, f"{type}_embeddings"), exist_ok=True)
    for _, (data_id, data) in enumerate(tqdm(dataset)):
        output_path = f"{save_path}/{type}_embeddings/{data_id}.pt"
        if os.path.exists(output_path):
            continue
        
        atoms, coordinates = inner_smi2coords(data)

        src = coords2unimol(atoms, coordinates, dictionary)
        src_tokens, src_distance, src_coord, src_edge_type = src['src_tokens'], src['src_distance'], src['src_coord'], src['src_edge_type']
        
        src_coord = pad_coords([torch.tensor(src_coord).float()], pad_idx=0.0).to(device)
        src_edge_type = pad_2d([torch.tensor(src_edge_type).long()], pad_idx=0.0).to(device)
        src_distance = pad_2d([torch.tensor(src_distance).float()], pad_idx=0.0).to(device)
        src_tokens = pad_1d_tokens([torch.tensor(src_tokens).long()], pad_idx=0.0).to(device)

        with torch.no_grad():
            embedding, attention_mask = model(
                src_tokens=src_tokens,
                src_distance=src_distance,
                src_coord=src_coord,
                src_edge_type=src_edge_type
            )

        max_length = 278
        if embedding.size()[1] > max_length:
            embedding = embedding[:, :max_length, :]
            attention_mask = attention_mask[:, :max_length, :]
        elif embedding.size()[1] < max_length:
            pad_len = max_length - embedding.size()[1]
            embedding = torch.cat([embedding, torch.zeros(1, pad_len, 512).to(device)], dim=1)
            attention_mask = torch.cat([attention_mask, torch.ones(1, pad_len).to(device)], dim=1)
        
        data = {
            "seq_emb": embedding,
            "mask": attention_mask,
        }

        torch.save(data, output_path)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Get embeddings for proteins and molecules')
    parser.add_argument('--dataset', type=str, default="bindingdb", choices=["bindingdb", "biosnap", "human"],
                        help='Select dataset for training')
    parser.add_argument('--data_path', type=str, required=True,
                        help='Path to processed_full.csv')
    parser.add_argument('--save_path', type=str, required=True,
                        help='Directory to save embeddings')
    parser.add_argument('--device', type=str, default="cuda:0", help='CUDA or CPU')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    args = parser.parse_args()

    set_seed(args.seed)

    data_path = args.data_path
    save_path = args.save_path

    get_struc_embeddings(data_path, save_path, args.device)
    get_seq_embeddings(data_path, save_path, args.device)
    get_unimol_embeddings(data_path, save_path, args.device)
    get_smiles_embeddings(data_path, save_path, args.device)
    
    print("Embeddings have been generated and saved successfully.")
