import torch
import torch.nn.functional as F
import torch.nn as nn

import os
import numpy as np
from tqdm import tqdm

from sklearn.metrics import  roc_auc_score, average_precision_score, roc_curve, confusion_matrix, \
    precision_recall_curve, precision_score, matthews_corrcoef
from utils import save_checkpoint, load_latest_checkpoint
from torch.nn.utils import clip_grad_norm_


def train_one_epoch(model, optimizer, dataset, device, epoch, args):
    train_losses = []
   
    criterion = nn.CrossEntropyLoss(reduction='none')
    for (_, batch) in enumerate(tqdm(dataset, desc=f'Training epoch {epoch}')):
        optimizer.zero_grad()
        mol1d_emb, mol3d_emb, protein1d_emb, protein3d_emb, labels = batch
        mol1d_emb, mol1d_mask = mol1d_emb[0].to(device), mol1d_emb[1].to(device)
        mol3d_emb, mol3d_mask = mol3d_emb[0].to(device), mol3d_emb[1].to(device)
        protein1d_emb, protein1d_mask = protein1d_emb[0].to(device), protein1d_emb[1].to(device)
        protein3d_emb, protein3d_mask = protein3d_emb[0].to(device), protein3d_emb[1].to(device)
        labels = labels.long().to(device)

        MMlogit, TCPLogit, TCPConfidence = model(
            (mol1d_emb, mol1d_mask), 
            (mol3d_emb, mol3d_mask), 
            (protein1d_emb, protein1d_mask), 
            (protein3d_emb, protein3d_mask), 
        )
        
        MMLoss = torch.mean(criterion(MMlogit, labels))
        for modality in range(args.modalities):
            pred = F.softmax(TCPLogit[modality], dim=1)
            p_target = torch.gather(input=pred, dim=1, index=labels.unsqueeze(dim=1)).view(-1)
            confidence_loss = torch.mean(
                F.mse_loss(TCPConfidence[modality].view(-1), p_target) + criterion(TCPLogit[modality], labels)
            )
            MMLoss = MMLoss + confidence_loss
        
        
        train_loss = torch.mean(MMLoss)
        train_loss.backward()
        optimizer.step()
        clip_grad_norm_(model.parameters(), args.clip_grad_norm)
        train_losses.append(train_loss.item())
    
        print(f'avg train_loss: {np.array(train_losses).mean()}')

    train_loss_epoch = np.array(train_losses).mean()
    return train_loss_epoch


def evaluate(model, dataloader, device, mode=None):
    test_losses = []
    y_label = []
    y_pred = []
    model.eval()
    with torch.no_grad():
        for (_, batch) in enumerate(dataloader):
            mol1d_emb, mol3d_emb, protein1d_emb, protein3d_emb, labels = batch
            mol1d_emb, mol1d_mask = mol1d_emb[0].to(device), mol1d_emb[1].to(device)
            mol3d_emb, mol3d_mask = mol3d_emb[0].to(device), mol3d_emb[1].to(device)
            protein1d_emb, protein1d_mask = protein1d_emb[0].to(device), protein1d_emb[1].to(device)
            protein3d_emb, protein3d_mask = protein3d_emb[0].to(device), protein3d_emb[1].to(device)
            labels = labels.long().to(device)
            MMlogit, TCPLogit, TCPConfidence, = model(
                (mol1d_emb, mol1d_mask), 
                (mol3d_emb, mol3d_mask), 
                (protein1d_emb, protein1d_mask), 
                (protein3d_emb, protein3d_mask), 
            )
            pred = F.softmax(MMlogit, dim=1)[:, 1]
            loss = F.cross_entropy(MMlogit, labels)
            test_losses.append(loss.item())

            y_pred = y_pred + pred.to("cpu").tolist()
            y_label = y_label + labels.to("cpu").tolist()

        test_loss_epoch = np.array(test_losses).mean()
            
        auroc = roc_auc_score(y_label, y_pred)
        auprc = average_precision_score(y_label, y_pred)

        fpr, tpr, thresholds = roc_curve(y_label, y_pred)
        prec, recall, _ = precision_recall_curve(y_label, y_pred)
        precision = tpr / (tpr + fpr + 0.00001)  # Avoid division by zero
        f1 = 2 * precision * tpr / (tpr + precision + 0.00001)
        thred_optim = thresholds[5:][np.argmax(f1[5:])]
        y_pred_s = [1 if i else 0 for i in (y_pred >= thred_optim)]
        cm1 = confusion_matrix(y_label, y_pred_s)
        accuracy = (cm1[0, 0] + cm1[1, 1]) / sum(sum(cm1))
        sensitivity = cm1[0, 0] / (cm1[0, 0] + cm1[0, 1])
        specificity = cm1[1, 1] / (cm1[1, 0] + cm1[1, 1])
        precision1 = precision_score(y_label, y_pred_s)
        mcc = matthews_corrcoef(y_label, y_pred_s)

        if mode == "test":
            return auroc, auprc, np.max(f1[5:]), sensitivity, specificity, accuracy, mcc, test_loss_epoch, thred_optim, precision1
        else:
            return auroc, auprc, accuracy, test_loss_epoch
        

def train(model, optimizer, scheduler, train_loader, val_loader, logger, args):
    # Resume training
    start_epoch = 0
    if args.resume:
        if os.path.exists(args.model_save_dir):
            print(f"Reumse training from {args.model_save_dir}")
            start_epoch, model, optimizer_gen, optimizer_pred = load_latest_checkpoint(args.model_save_dir, start_epoch, model, optimizer_gen, optimizer_pred)
        else:    
            raise ValueError(f"{args.model_save_dir} does not exist!")
    
    # Set up early stopping
    best_auroc = 0
    epoch_without_improvement = 0
    for epoch in range(start_epoch, args.epochs):
        # Train
        model.train()
        class_loss_epoch = train_one_epoch(model, optimizer, train_loader, args.device, epoch, args)
        logger.info(f"Epoch {epoch + 1}/{args.epochs} - Class Loss: {class_loss_epoch:.4f}")

        # Evaluate
        auroc, auprc, acc, test_loss_epoch = evaluate(model, val_loader, args.device)
        scheduler.step(auroc)  # Update learning rate based on validation AUROC
        logger.info(f"Epoch {epoch + 1}/{args.epochs} - Val AUROC: {auroc:.4f}, Val AUPRC: {auprc:.4f}, Val ACC: {acc:.4f}, Val Loss: {test_loss_epoch:.4f}")

        # Create the checkpoint
        checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'auroc': auroc,
            'train_loss': class_loss_epoch,
            'val_loss': test_loss_epoch,
            'args': args
        }

        # Check if the current validation loss is the best
        is_best = auroc > best_auroc
        if is_best:
            best_auroc = auroc
            checkpoint['auroc'] = best_auroc
            epoch_without_improvement = 0
        else:
            epoch_without_improvement += 1
        
        # Save the checkpoint
        save_checkpoint(
            state=checkpoint,
            is_best=is_best,
            checkpoint_dir=args.model_save_dir,
        )

        # Early stopping
        if epoch_without_improvement >= args.patience:
            logger.info(f"Early stopping at epoch {epoch + 1}")
            break
