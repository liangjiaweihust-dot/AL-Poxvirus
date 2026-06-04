"""
数据集模块
"""
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer


class SMILESDataset(Dataset):
    """SMILES数据集"""
    
    def __init__(self, smiles_list, labels_list, tokenizer, max_length=256, use_augmentation=False):
        self.smiles_list = smiles_list
        self.labels_list = labels_list
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.use_augmentation = use_augmentation
    
    def __len__(self):
        return len(self.smiles_list)
    
    def __getitem__(self, idx):
        smiles = self.smiles_list[idx]
        label = self.labels_list[idx]
        
        # Tokenize SMILES
        encoded = self.tokenizer(
            smiles,
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoded['input_ids'].squeeze(0),
            'attention_mask': encoded['attention_mask'].squeeze(0),
            'labels': torch.tensor(label, dtype=torch.long),
            'smiles': smiles
        }


def custom_collate_fn(batch):
    """自定义collate函数"""
    input_ids = torch.stack([item['input_ids'] for item in batch])
    attention_mask = torch.stack([item['attention_mask'] for item in batch])
    labels = torch.stack([item['labels'] for item in batch])
    smiles = [item['smiles'] for item in batch]
    
    return {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'labels': labels,
        'smiles': smiles
    }



