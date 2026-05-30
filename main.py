import argparse
import torch
from model import DrugCMF
from train_util import train, evaluate
from dataloader import get_dataloader
from utils import set_seed, construct_logger
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.optim import AdamW
from pathlib import Path

def parse():
    parser = argparse.ArgumentParser(description="DrugCMF")
    # device parameters
    parser.add_argument("--device", type=str, default="cuda:0", help='id(s) for CUDA_VISIBLE_DEVICES [default: 0]')

    # dataset parameters
    parser.add_argument("--logger_dir", type=Path, default="loggers_128dim/")
    parser.add_argument('--test', action='store_true', help='only test')
    parser.add_argument('--resume', action='store_true', help='resume training states')
    
    parser.add_argument("--model_save_dir", type=Path, default=f"checkpoints_128dim/")
    parser.add_argument('--seed', type=int, default=3407, help='random seed')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size [default: 64]')
    parser.add_argument('--dataset', type=str, default='human', choices=['bindingdb', 'biosnap', 'human'],
                         help='Dataset name [default: biosnap]')
    parser.add_argument('--split', type=str, default='cold', choices=['random', 'cold', 'cluster'], help='dataset split')
    parser.add_argument('--num_workers', type=int, default=5, help='Num workers [default: 5]')

    # model parameters
    # basical embedding dimensions
    parser.add_argument('--smi_pretrained_dim', type=int, default=768)
    parser.add_argument('--uni_pretrained_dim', type=int, default=512)
    parser.add_argument('--prot_pretrained_dim', type=int, default=1024)
    parser.add_argument('--saprot_pretrained_dim', type=int, default=1280)
    parser.add_argument('--d_model', type=int, default=128, help='Embedding dimension [default: 256]')
    parser.add_argument('--n_class', type=int, default=2, help='Num of classes [default: 2]')
    # bidirectional cross-attention  parameters
    parser.add_argument('--n_heads', type=int, default=4, help='Num attention heads of attention layer')
    parser.add_argument('--n_layers', type=int, default=1, help='Num attention layers [default: 3]')
    parser.add_argument('--talking_heads', type=bool, default=True, help='Whether to use talking heads in attention')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate [default: 0.1]')
    # Modal Fusion parameters
    parser.add_argument('--modalities', type=int, default=2, help='Num of modalities [default: 2]')
    # learning parameters
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epoch')
    parser.add_argument("--patience", type=int, default=10, help="Patience for early stopping")
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate [default: 1e-4]')
    parser.add_argument('--weight_decay', type=float, default=1e-5, help='Weight decay [default: 5e-4]')
    parser.add_argument('--clip_grad_norm', type=float, default=1.0, help='Clip gradients [default: 5.0]')
 
    args = parser.parse_args()
    return args

# parse arguments
args = parse()
set_seed(args.seed)
args.logger_dir = args.logger_dir / args.dataset / f"seed{args.seed}" / args.split
logger = construct_logger(args.logger_dir)

args.model_save_dir = args.model_save_dir / args.dataset / args.split / f"seed{args.seed}"

# load dataset
train_loader, val_loader, test_loader = get_dataloader(data=args.dataset, split=args.split, 
                                                       batch_size=args.batch_size, num_workers=args.num_workers)

# load model
model=DrugCMF(args)
model.to(args.device)


# Set up optimizer
optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
# set up learning rate scheduler
scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5, min_lr=1e-8)
torch.backends.cudnn.benchmark = True

######################
# Training
######################
train(model, optimizer, scheduler, train_loader, val_loader, logger, args)
logger.info("Training finished!")

######################
# Testing
######################
model = DrugCMF(args)
model.load_state_dict(torch.load(f'{args.model_save_dir}/model_best.pth', weights_only=False)['model_state_dict'])
model.to(args.device)
auroc, auprc, f1, sensitivity, specificity, accuracy, mcc, test_loss, thred_optim, precision = evaluate(model, test_loader, args.device, mode="test")
logger.info("Test results: Auroc:{:.4f}, Auprc:{:.4f}, F1:{:.4f}, Sensitivity:{:.4f}, Specificity:{:.4f}, Accuracy:{:.4f}, MCC:{:.4f}, Thred_optim:{:.4f}, Precision:{:.4f}"\
            .format(auroc, auprc, f1, sensitivity, specificity, accuracy, mcc, thred_optim, precision))

