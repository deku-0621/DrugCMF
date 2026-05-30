# -*- coding: utf-8 -*-
import torch
import torch.nn as nn


class ProTT5Encoder(nn.Module):
    def __init__(self, args):
        from transformers import T5Tokenizer, T5EncoderModel
        self.args = args
        self.tokenizer = T5Tokenizer.from_pretrained(args.model_name, do_lower_case=False)
        self.model = T5EncoderModel.from_pretrained(args.model_name)
        self.max_length = args.prot_max_length
        self.device = args.device

    def encode(self, sequences: list[str]) -> list[list[float]]:
        token_encoding = self.tokenizer.bacth_encode_plus(
            list(sequences),
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            add_special_tokens=True,
            return_tensors='pt'
        )
        
        input_ids = token_encoding['input_ids']
        attention_mask = token_encoding['attention_mask']

        # set device
        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)
        self.model.to(self.device)

        self.model.eval()  # Set the model to evaluation mode
        with torch.no_grad():
            embedding = self.model(
                        input_ids=input_ids, 
                        attention_mask=attention_mask, 
                        return_dict=True
                    ).last_hidden_state

        return embedding, attention_mask
    
class SaprotEncoder(nn.Module):
    def __init__(self, args):
        from transformers import EsmForMaskedLM, EsmTokenizer
        self.args = args
        self.tokenizer = EsmTokenizer.from_pretrained(args.model_name)
        self.model = EsmForMaskedLM.from_pretrained(args.model_name)
        self.max_length = args.prot_max_length
        self.device = args.device

    def encode(self, sequences: list[str]) -> list[list[float]]:
        token_encoding = self.tokenizer.batch_encode_plus(
            list(sequences),
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            add_special_tokens=True,
            return_tensors='pt'
        )
        
        input_ids = token_encoding['input_ids']
        attention_mask = token_encoding['attention_mask']

        # set device
        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)
        self.model.to(self.device)

        self.model.eval()  # Set the model to evaluation mode
        with torch.no_grad():
            embedding = self.model(
                        input_ids=input_ids, 
                        attention_mask=attention_mask, 
                        output_hidden_states=True,  # Request hidden states
                        return_dict=True
                    ).hidden_states[-1]

        return embedding, attention_mask
    

class MolFormerXLEncoder(nn.Module):
    def __init__(self, args):
        from transformers import AutoTokenizer, AutoModel
        self.args = args
        self.tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(args.model_name, deterministic_eval=True, trust_remote_code=True)
        self.max_length = args.mol_max_length
        self.device = args.device

    def encode(self, sequences: list[str]) -> list[list[float]]:
        token_encoding = self.tokenizer.batch_encode_plus(
            list(sequences),
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            add_special_tokens=True,
            return_tensors='pt'
        )
        
        input_ids = token_encoding['input_ids']
        attention_mask = token_encoding['attention_mask']

        # set device
        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)
        self.model.to(self.device)

        self.model.eval()  # Set the model to evaluation mode
        with torch.no_grad():
            embedding = self.model(
                        input_ids=input_ids, 
                        attention_mask=attention_mask, 
                        return_dict=True
                    ).last_hidden_state

        return embedding, attention_mask
    

class UniMolEncoder(nn.Module):
    def __init__(self, args):
        from unicore.data import Dictionary
        from unimol.unimol import UniMolModel
        import os
        self.args = args
        self.dict_name = "mol.dict.txt"
        self.dictionary = Dictionary.load(os.path.join(args.model_name, self.dict_name))
        self.dictionary.add_symbol("[MASK]", is_special=True)

        self.model = UniMolModel(path=args.model_name)

        self.max_length = args.mol_max_length
        self.device = args.device

    def encode(self, sequences: list[str]) -> list[list[float]]:
        from unimol.unimol_utils import smi2coords, coords2unimol, pad_1d_tokens, pad_2d, pad_coords
        data = smi2coords(sequences)
        atoms, coordinates = data[0], data[1]

        src = coords2unimol(atoms, coordinates, self.dictionary)
        src_tokens, src_distance, src_coord, src_edge_type = src['src_tokens'], src['src_distance'], src['src_coord'], src['src_edge_type']
        
        src_coord = pad_coords([torch.tensor(src_coord).float()], pad_idx=0.0).to(self.device)
        src_edge_type = pad_2d([torch.tensor(src_edge_type).long()], pad_idx=0.0).to(self.device) #padding_idx
        src_distance = pad_2d([torch.tensor(src_distance).float()], pad_idx=0.0).to(self.device)
        src_tokens = pad_1d_tokens([torch.tensor(src_tokens).long()], pad_idx=0.0).to(self.device)  #padding_idx

        self.model.to(self.device)
        self.model.eval()
        with torch.no_grad():
            embedding, attention_mask = self.model(
                src_tokens=src_tokens,
                src_distance=src_distance,
                src_coord=src_coord,
                src_edge_type=src_edge_type
            )
        
        if embedding.size()[1] > self.max_length:
            embedding = embedding[:, :self.max_length, :]
            attention_mask = attention_mask[:, :self.max_length, :]
        elif embedding.size()[1] < self.max_length:
            # padding
            pad_len = self.max_length - embedding.size()[1]
            embedding = torch.cat([embedding, torch.zeros(1, pad_len, 512).to(self.device)], dim=1)
            attention_mask = torch.cat([attention_mask, torch.ones(1, pad_len).to(self.device)], dim=1)

        return embedding, attention_mask
