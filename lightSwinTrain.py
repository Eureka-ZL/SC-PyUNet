import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from datetime import datetime
from tqdm import tqdm
import logging
import cv2
from scipy.ndimage import distance_transform_edt
from torch.optim import lr_scheduler
from src.models.improved_light_swin_convnext_unet import ImprovedLightSwinConvNextUNet
from src.data.dataset import create_mixed_dataloaders
from src.models.loss import CombinedLoss


class LightTrainer:
    def __init__(self, config):
        self.config = config
        self.device = torch.device(config.device)
        self.current_epoch = 0

        # 创建保存目录
        self.exp_name = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.save_dir = os.path.join(config.save_dir, self.exp_name)
        self.pred_dir = os.path.join(self.save_dir, "predictions")
        os.makedirs(self.save_dir, exist_ok=True)
        os.makedirs(self.pred_dir, exist_ok=True)

        # 初始化数据加载器 - 不使用增强数据，只使用真实数据
        self.train_loader, self.val_loader = create_mixed_dataloaders(
            real_img_dir=config.train_img_dir,
            real_mask_dir=config.train_mask_dir,
            aug_img_dir=None,  # 不使用增强数据
            aug_mask_dir=None,  # 不使用增强数据
            batch_size=config.batch_size,
            img_size=config.img_size,
            num_workers=config.num_workers,
            real_ratio=1.0,  # 100% 真实数据
        )

        # 初始化轻量化模型
        self.model = ImprovedLightSwinConvNextUNet(
            img_size=config.img_size,
            in_chans=3,
            num_classes=1,
            embed_dim=96,
            depths=[2, 2, 6, 2],
            num_heads=[3, 6, 12, 24],
            window_size=7,
            mlp_ratio=4.0,
            drop_path_rate=0.1,
            ablation_config=getattr(config, 'ablation_config', None),
        ).to(self.device)
        self._init_weights()

        # 使用组合损失
        self.criterion = CombinedLoss()

        # 优化器
        self.optimizer = optim.AdamW(
            self.model.parameters(), lr=5e-5, weight_decay=1e-4, betas=(0.9, 0.999)
        )

        # 学习率调度器
        total_steps = len(self.train_loader) * config.epochs
        self.scheduler = lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=1e-3,  # 稍微降低最大学习率
            steps_per_epoch=len(self.train_loader),
            epochs=config.epochs,
            pct_start=0.3,
        )
        
        # Best Metrics
        self.best_val_dice = 0.0
        self.best_val_hd95 = float('inf')

        # 配置日志
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s",
            handlers=[
                logging.FileHandler(os.path.join(self.save_dir, "train.log")),
                logging.StreamHandler(),
            ],
        )

    def _init_weights(self):
        for m in self.model.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.001)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def _get_edges(self, img):
        """Helper for HD95: Extract edges"""
        if img.sum() == 0: return np.zeros_like(img)
        edges = cv2.Canny(img.astype(np.uint8) * 255, 100, 200)
        return edges > 0

    def calculate_batch_hd95(self, pred, target):
        """Calculate HD95 for a batch (average over batch)"""
        # pred: (B, 1, H, W) logits
        # target: (B, 1, H, W) 0/1
        pred = torch.sigmoid(pred).cpu().numpy()
        target = target.cpu().numpy()
        
        batch_hd95 = []
        for i in range(pred.shape[0]):
            p = (pred[i, 0] > 0.5).astype(np.uint8)
            t = (target[i, 0] > 0.5).astype(np.uint8)
            
            if p.sum() == 0 and t.sum() == 0:
                batch_hd95.append(0.0)
                continue
            if p.sum() == 0 or t.sum() == 0:
                batch_hd95.append(100.0) # Penalty
                continue
                
            p_edges = self._get_edges(p)
            t_edges = self._get_edges(t)
            
            if not np.any(p_edges) or not np.any(t_edges):
                batch_hd95.append(0.0)
                continue
                
            d_p = distance_transform_edt(~p_edges)
            d_t = distance_transform_edt(~t_edges)
            
            hd95 = max(np.percentile(d_p[t_edges], 95), np.percentile(d_t[p_edges], 95))
            batch_hd95.append(hd95)
            
        return np.mean(batch_hd95)

    def save_predictions(self, images, masks, outputs, epoch, phase="train"):
        images = images.cpu().numpy().transpose(0, 2, 3, 1)
        masks = masks.cpu().numpy()
        preds = (torch.sigmoid(outputs) > 0.5).cpu().numpy()

        save_folder = os.path.join(self.pred_dir, f"epoch_{epoch}")
        os.makedirs(save_folder, exist_ok=True)

        for i in range(min(2, len(images))):
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))

            axes[0].imshow(images[i])
            axes[0].set_title("Image")
            axes[0].axis("off")

            axes[1].imshow(masks[i, 0], cmap="gray")
            axes[1].set_title("Ground Truth")
            axes[1].axis("off")

            axes[2].imshow(preds[i, 0], cmap="gray")
            axes[2].set_title("Prediction")
            axes[2].axis("off")

            plt.tight_layout()
            plt.savefig(os.path.join(save_folder, f"{phase}_{i}.png"))
            plt.close()

    def train_epoch(self, epoch):
        self.model.train()
        epoch_loss = 0
        epoch_dice = 0

        with tqdm(
            self.train_loader, desc=f"Epoch {epoch+1}/{self.config.epochs}"
        ) as pbar:
            for batch_idx, batch in enumerate(pbar):
                images = batch["image"].to(self.device)
                masks = batch["mask"].to(self.device)
                masks = (masks > 0.5).float()

                self.optimizer.zero_grad()
                outputs = self.model(images)

                loss = self.criterion(outputs, masks)
                loss.backward()

                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                self.scheduler.step()

                # 计算Dice分数
                with torch.no_grad():
                    dice_loss = self.criterion.dice(torch.sigmoid(outputs), masks)
                    dice_score = 1 - dice_loss.item()

                epoch_loss += loss.item()
                epoch_dice += dice_score

                pbar.set_postfix(
                    {
                        "loss": f"{loss.item():.4f}",
                        "dice": f"{dice_score:.4f}",
                        "lr": f"{self.scheduler.get_last_lr()[0]:.6f}",
                    }
                )

                if batch_idx == len(self.train_loader) - 1:
                    self.save_predictions(images, masks, outputs, epoch, "train")

        return epoch_loss / len(self.train_loader), epoch_dice / len(self.train_loader)

    def validate(self):
        self.model.eval()
        val_loss = 0
        val_dice = 0
        val_hd95 = 0

        with torch.no_grad():
            for batch_idx, batch in enumerate(self.val_loader):
                images = batch["image"].to(self.device)
                masks = batch["mask"].to(self.device)
                masks = (masks > 0.5).float()

                outputs = self.model(images)
                loss = self.criterion(outputs, masks)

                dice_loss = self.criterion.dice(torch.sigmoid(outputs), masks)
                dice_score = 1 - dice_loss.item()
                
                # Calculate HD95
                hd95_score = self.calculate_batch_hd95(outputs, masks)

                val_loss += loss.item()
                val_dice += dice_score
                val_hd95 += hd95_score

                if batch_idx == len(self.val_loader) - 1:
                    self.save_predictions(
                        images, masks, outputs, self.current_epoch, "val"
                    )

        return val_loss / len(self.val_loader), val_dice / len(self.val_loader), val_hd95 / len(self.val_loader)

    def save_checkpoint(self, epoch, val_loss, val_dice, filename):
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict(),
                "val_loss": val_loss,
                "val_dice": val_dice,
            },
            os.path.join(self.save_dir, filename),
        )

    def train(self):
        for epoch in range(self.config.epochs):
            self.current_epoch = epoch
            train_loss, train_dice = self.train_epoch(epoch)            # 验证
            val_loss, val_dice, val_hd95 = self.validate()
            logging.info(
                f"Epoch {epoch+1}/{self.config.epochs} - "
                f"Train Loss: {train_loss:.4f}, Train Dice: {train_dice:.4f}, "
                f"Val Loss: {val_loss:.4f}, Val Dice: {val_dice:.4f}, Val HD95: {val_hd95:.2f}"
            )
            print(
                f"Epoch {epoch+1}/{self.config.epochs} - "
                f"Train Loss: {train_loss:.4f}, Train Dice: {train_dice:.4f}, "
                f"Val Loss: {val_loss:.4f}, Val Dice: {val_dice:.4f}, Val HD95: {val_hd95:.2f}"
            )

            # 保存最佳Dice模型
            if val_dice > self.best_val_dice:
                self.best_val_dice = val_dice
                self.save_checkpoint(epoch, val_loss, val_dice, "best_model.pth")
                logging.info(f"New best Dice model saved with Dice: {val_dice:.4f}")
            
            # 保存最佳HD95模型
            if val_hd95 < self.best_val_hd95:
                self.best_val_hd95 = val_hd95
                self.save_checkpoint(epoch, val_loss, val_dice, "best_hd95_model.pth")
                logging.info(f"New best HD95 model saved with HD95: {val_hd95:.2f}")

            # 定期保存
            if (epoch + 1) % 50 == 0:
                self.save_checkpoint(
                    epoch, val_loss, val_dice, f"checkpoint_epoch_{epoch+1}.pth"
                )


if __name__ == "__main__":

    class Config:
        img_size = 512
        batch_size = 4
        epochs = 150  # 增加训练轮数
        train_img_dir = "./data/RealData/trainO/images"
        train_mask_dir = "./data/RealData/trainO/labels"
        save_dir = "./checkpoints/ImprovedLightSwinConvNextUNet/"
        device = "cuda" if torch.cuda.is_available() else "cpu"
        num_workers = 4
        pin_memory = True

    os.makedirs(Config.save_dir, exist_ok=True)
    trainer = LightTrainer(Config())
    trainer.train()
