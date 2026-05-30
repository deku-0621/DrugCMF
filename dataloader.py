from time import time
from utils import collate_func
from torch.utils.data import DataLoader
import torch
import os
import pandas as pd

class DTIDataset(torch.utils.data.Dataset):
    def __init__(self, list_IDs, df, dataset):
        self.list_IDs = list_IDs
        self.df = df
        
        self.saprot_path = f'embeddings/{dataset}/structure_embeddings' 
        self.prott5_path = f'embeddings/{dataset}/protein_embeddings'
        self.smiles_path = f'embeddings/{dataset}/smiles_embeddings' 
        self.unimol_path = f'embeddings/{dataset}/unimol_embeddings'  

    def __len__(self):
        return len(self.list_IDs)

    def __getitem__(self, index):
        index = self.list_IDs[index]
        protein_id = self.df.iloc[index]['Protein_id']
        smiles_id = self.df.iloc[index]['SMILES_id']

        saprot_embed, saprot_mask = self.load_embedding(os.path.join(self.saprot_path, f"{protein_id}.pt"))
        prott5_embed, prott5_mask = self.load_embedding(os.path.join(self.prott5_path, f"{protein_id}.pt")) 
        unimol_embed, unimol_mask = self.load_embedding(os.path.join(self.unimol_path, f"{smiles_id}.pt"))
        smiles_embed, smiles_mask = self.load_embedding(os.path.join(self.smiles_path, f"{smiles_id}.pt"))  
        
        y = self.df.iloc[index]["Y"]

        return smiles_embed, unimol_embed, prott5_embed, saprot_embed, smiles_mask, unimol_mask, prott5_mask, saprot_mask, y 

    def load_embedding(self, file_path):  
        data = torch.load(file_path, map_location=torch.device('cpu'), weights_only=True)
        return data['seq_emb'], data['mask'] 

def get_dataloader(data, split, batch_size, num_workers):
    """
    Train the DrugSR model for DTI (Drug-Target Interaction) prediction.

    Parameters:
    ----------
    data : str
        The dataset to use for training. Default is 'biosnap'.
        Choices: ['bindingdb', 'biosnap', 'human']

    split : str
        The splitting strategy for the dataset. Default is 'random'.
        Choices: ['random', 'cold', 'cluster']

    seed : int
        The random seed for reproducibility. Used to select the dataset split.
        Choices: [12, 14, 16, 18, 20]

    batch_size : int
        The input batch size for training. Default is 128.

    num_workers : int
        The number of worker threads for data loading. Default is 1.

    Returns:
    -------
    train_generator, val_generator, test_generator : DataLoader
        Data loaders for training, validation, and testing datasets.
    """
    # Adjust the data folder path to include the seed
    
    dataFolder = f'datasets/{data}/{split}'

    # Define file paths for train, validation, and test datasets
    if split in ['random', 'cold']:
        train_path = os.path.join(dataFolder, 'processed_train.csv')
        val_path = os.path.join(dataFolder, "processed_val.csv")
        test_path = os.path.join(dataFolder, "processed_test.csv")
    elif split == 'cluster':
        train_path = os.path.join(dataFolder, 'processed_source_train.csv')
        val_path = os.path.join(dataFolder, "processed_target_test.csv")
        test_path = os.path.join(dataFolder, "processed_target_test.csv")
        
    # Load datasets
    df_train = pd.read_csv(train_path)
    df_val = pd.read_csv(val_path)
    df_test = pd.read_csv(test_path)

    # Create dataset objects
    train_dataset = DTIDataset(df_train.index.values, df_train, data)
    val_dataset = DTIDataset(df_val.index.values, df_val, data)
    test_dataset = DTIDataset(df_test.index.values, df_test, data)

    # Define DataLoader parameters
    params = {'batch_size': batch_size, 'shuffle': True, 'num_workers': num_workers,
              'drop_last': True, 'collate_fn':collate_func}
    
    # Create DataLoaders
    train_generator = DataLoader(train_dataset, **params)
    params['shuffle'] = False
    params['drop_last'] = False
    
    val_generator = DataLoader(val_dataset, **params)
    test_generator = DataLoader(test_dataset, **params)
    
    return train_generator, val_generator, test_generator


if __name__ == '__main__':
    s = time()
    train_generator, val_generator, test_generator = get_dataloader('biosnap', 'random', seed=12, batch_size=2, num_workers=5)
    device = 'cuda:0'
    for inputs, masks, labels in train_generator:
        inputs, masks, labels = [item.to(device) for item in inputs], [item.to(device) for item in masks], labels.to(device)
        print(inputs, masks, labels)
        break
    e = time()
    print(f"Total running time: {round(e - s, 2)}s")
