import torch.nn as nn
import torch
import torch.nn.functional as F
from modules import ModalityInteractionLearner, Classifier, MultiModalAttentionalPooler

        
class DrugCMF(nn.Module):
    def __init__(self, args):
        super(DrugCMF, self).__init__()
        self.args = args

        self.textual_modality_leanrner = ModalityInteractionLearner(
            mol_dim=args.smi_pretrained_dim,
            prot_dim=args.prot_pretrained_dim,
            d_model=args.d_model,
            n_heads=args.n_heads,
            dim_head=args.d_model // args.n_heads,
            dropout=args.dropout,
            talking_heads=args.talking_heads,
        )

        self.structural_modality_learner = ModalityInteractionLearner(
            mol_dim=args.uni_pretrained_dim,
            prot_dim=args.saprot_pretrained_dim,
            d_model=args.d_model,
            n_heads=args.n_heads,
            dim_head=args.d_model // args.n_heads,
            dropout=args.dropout,
            talking_heads=args.talking_heads,
        )

        self.co_transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=args.d_model * 2,
                nhead=args.n_heads * 2,
                dim_feedforward=args.d_model * 8,
                dropout=args.dropout,
                activation='gelu',
                batch_first=True,  
            ),
            num_layers=args.n_layers,
        )

        self.attentional_pooler = MultiModalAttentionalPooler(
            d_model=args.d_model * 2,  # 2 modalities
            context_dim=args.d_model * 2,
            n_head=args.n_heads * 2,
            n_queries=1,

        )

        self.modalities = args.modalities
        self.dropout = args.dropout

        self.TCPConfidenceLayer = nn.ModuleList([nn.Sequential(
                                                    nn.Linear(args.d_model*2, args.d_model//2),
                                                    nn.ReLU(),
                                                    nn.Linear(args.d_model//2, 1),
                                                ) for _ in range(self.modalities)])
        self.TCPClassifierLayer = nn.ModuleList([Classifier(
                                                    input_dim=args.d_model*2,  # 2 modalities
                                                    hidden_dim=args.d_model*4,
                                                    out_dim=args.d_model,
                                                    binary=args.n_class                              
                                                ) for _ in range(self.modalities)])

        self.classifier = Classifier(
            input_dim=args.d_model*2,  # 2 modalities
            hidden_dim=args.d_model*4,
            out_dim=args.d_model,
            binary=args.n_class
        )

    def encode_textual(self, batch_mol, batch_prot):
        mol_embed, mol_mask = batch_mol
        prot_embed, prot_mask = batch_prot
        txt_embed = self.textual_modality_leanrner(mol_embed, prot_embed, mol_mask, prot_mask)
        return txt_embed

    def encode_strcuctural(self, batch_mol, batch_prot):
        mol_embed, mol_mask = batch_mol
        prot_embed, prot_mask = batch_prot
        str_embed = self.structural_modality_learner(mol_embed, prot_embed, mol_mask, prot_mask)
        return str_embed

    def forward(self, mol1d_batch, mol3d_batch, protein1d_batch, protein3d_batch):
        f_textual = self.encode_textual(mol1d_batch, protein1d_batch)   # (B, 2D)
        f_structural = self.encode_strcuctural(mol3d_batch, protein3d_batch)    # (B, 2D)

        f_textual = f_textual.unsqueeze(1)  # (B, 1, 2D)
        f_structural = f_structural.unsqueeze(1)
        mm_feature = torch.cat((f_textual, f_structural), dim=1)  # (B, 2, 2D)

        feature, TCPLogit, TCPConfidence = dict(), dict(), dict()
        for modality in range(self.modalities):
            feature[modality] = F.relu(mm_feature[:, modality, :])
            feature[modality] = F.dropout(feature[modality], p=self.dropout, training=self.training)
            TCPLogit[modality] = self.TCPClassifierLayer[modality](feature[modality])  # (B, num_class)
            TCPConfidence[modality] = self.TCPConfidenceLayer[modality](feature[modality])  # (B, 1)
            feature[modality] = feature[modality] * TCPConfidence[modality]

        mm_feature = torch.stack([feature[0], feature[1]], dim=1)  # (B, 2, 2D)
        mm_feature = self.co_transformer(mm_feature)  # (B, 2, 2D)
        mm_feature = self.attentional_pooler(mm_feature).squeeze(1)  # (B, 2D)
        
        fused_score = self.classifier(mm_feature)
    
        return fused_score, TCPLogit, TCPConfidence
