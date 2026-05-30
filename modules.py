import torch.nn as nn
import torch
import torch.nn.functional as F
from attention import BidirectionalCrossAttention


class Projector(nn.Module):
    """
    A neural network module used for simple classification tasks. It consists of a two-layered linear network
    with a nonlinear activation function in between.

    Attributes:
        - linear1: The first linear layer.
        - linear2: The second linear layer that outputs to the desired dimensions.
        - activation_fn: The nonlinear activation function.
    """

    def __init__(self, input_dim, out_dim):
        """
        Initializes the Projector1 module.

        :param input_dim: Dimension of the input features.
        :param out_dim: Dimension of the output.
        :param activation_fn: The activation function to use.
        """
        super().__init__()
        self.linear1 = nn.Linear(input_dim, out_dim)
        self.linear2 = nn.Linear(out_dim, out_dim)
        self.activation_fn = get_activation_fn('relu')
    
    def forward(self, x):
        """
        Forward pass of the Projector1.

        :param x: Input tensor to the module.

        :return: Tensor after passing through the network.
        """
        x = self.linear1(x)
        x = self.activation_fn(x)
        x = self.linear2(x)
        return x


def get_activation_fn(activation):
    """Returns the activation function corresponding to `activation`"""

    if activation == "relu":
        return F.relu
    elif activation == "gelu":
        return F.gelu
    elif activation == "tanh":
        return torch.tanh
    elif activation == "linear":
        return lambda x: x
    else:
        raise RuntimeError("--activation-fn {} not supported".format(activation))
    
    

class Classifier(nn.Module):
    """
    A neural network module used for classification tasks. It consists of multiple fully connected layers
    with batch normalization and ReLU activation functions.

    Attributes:
        - fc1: The first fully connected layer.
        - bn1: Batch normalization for the first layer.
        - fc2: The second fully connected layer.
        - bn2: Batch normalization for the second layer.
        - fc3: The third fully connected layer.
        - bn3: Batch normalization for the third layer.
        - fc4: The final fully connected layer that outputs the classification result.
    """

    def __init__(self, input_dim, hidden_dim, out_dim, binary=1):
        """
        Initializes the Classifier module.

        :param input_dim: Dimension of the input features.
        :param hidden_dim: Dimension of the hidden layers.
        :param out_dim: Dimension of the output features.
        :param binary: Number of output classes (default is 1 for binary classification).
        """
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)

        self.fc3 = nn.Linear(hidden_dim, out_dim)
        self.bn3 = nn.BatchNorm1d(out_dim)

        self.fc4 = nn.Linear(out_dim, binary)


    def forward(self, x):
        """
        Forward pass of the Classifier.

        :param x: Input tensor to the module.

        :return: Tensor after passing through the network.
        """
        x = self.fc1(x)
        x = self.bn1(F.relu(x))
        x = F.dropout(x, p=0.1, training=self.training)
        x = self.fc2(x)
        x = self.bn2(F.relu(x)) 
        x = F.dropout(x, p=0.1, training=self.training)
        x = self.fc3(x)
        x = self.bn3(F.relu(x))
        x = F.dropout(x, p=0.1, training=self.training)
        x = self.fc4(x)
        return x
    

class ModalityInteractionLearner(nn.Module):
    """
    A module for learning interaction information.
    """
    def __init__(self, mol_dim, prot_dim, d_model, n_heads, dim_head, dropout, talking_heads):
    
        super().__init__()

        self.mol_projector = Projector(input_dim=mol_dim, out_dim=d_model)

        self.prot_projector = Projector(input_dim=prot_dim, out_dim=d_model)
        
        self.attention = BidirectionalCrossAttention(
            d_model=d_model,
            n_heads=n_heads,
            dim_head=dim_head,
            dropout=dropout,
            talking_heads=talking_heads,
        )

        self.mol_avgpooling = nn.AdaptiveAvgPool1d(1)
        self.prot_avgpooling = nn.AdaptiveAvgPool1d(1)

        self.mol_maxpooling = nn.AdaptiveMaxPool1d(1)
        self.prot_maxpooling = nn.AdaptiveMaxPool1d(1)

    def forward(self, mol_embed, prot_embed, drug_mask, prot_mask):
        # Projection
        mol_embed = self.mol_projector(mol_embed)
        prot_embed = self.prot_projector(prot_embed)

        mol_residual = mol_embed
        prot_residual = prot_embed

        # Interactive attention
        mol_embed, prot_embed = self.attention(
            mol_embed, prot_embed, drug_mask.bool(), prot_mask.bool())
        
        # Residual connection
        mol_embed = mol_embed + mol_residual
        prot_embed = prot_embed + prot_residual

        # Pooling
        mol_embed = self.mol_avgpooling(mol_embed.permute(0, 2, 1)).squeeze(-1) + \
            self.mol_maxpooling(mol_embed.permute(0, 2, 1)).squeeze(-1)
        prot_embed = self.prot_avgpooling(prot_embed.permute(0, 2, 1)).squeeze(-1) + \
            self.prot_maxpooling(prot_embed.permute(0, 2, 1)).squeeze(-1)

        # Fusion
        fuse_embed = torch.cat([mol_embed, prot_embed], dim=-1)

        return fuse_embed


class MultiModalAttentionalPooler(nn.Module):
    def __init__(
            self,
            d_model: int,
            context_dim: int,
            n_head: int = 8,
            n_queries: int = 256,
    ):
        super().__init__()
        self.query = nn.Parameter(torch.empty(n_queries, d_model))
        nn.init.normal_(self.query, mean=0, std=1/d_model**0.5)
        self.attn = nn.MultiheadAttention(d_model, n_head, kdim=context_dim, vdim=context_dim, batch_first=True)
        self.pool_attn_ln = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor):
        N = x.shape[0]
        q = self.query
        out = self.attn(q.unsqueeze(0).expand(N, -1, -1), x, x, need_weights=False)[0]
        out = self.pool_attn_ln(out)
        return out