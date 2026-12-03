"""
Object-detection demo with a REAL image taken from the web
Covers: autograd · dynamic computation graph · backward mechanics · custom Function
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import requests
from io import BytesIO
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

# ────────────────────────────────────────────────
# 1. Download a real image from the web
# ────────────────────────────────────────────────
def load_image_from_url(url, size=320):
    print(f"Downloading image from:\n  {url}")
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()
    img = Image.open(BytesIO(resp.content)).convert("RGB")
    print(f"Original size: {img.size}")

    img_resized = img.resize((size, size), Image.BILINEAR)
    arr = np.asarray(img_resized).astype(np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)
    return img, tensor


# ────────────────────────────────────────────────
# 2. Custom Autograd Function (Soft-IoU)
# ────────────────────────────────────────────────
class SoftIoUFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pred_boxes, target_boxes, eps=1e-7):
        inter_x1 = torch.max(pred_boxes[:, 0], target_boxes[:, 0])
        inter_y1 = torch.max(pred_boxes[:, 1], target_boxes[:, 1])
        inter_x2 = torch.min(pred_boxes[:, 2], target_boxes[:, 2])
        inter_y2 = torch.min(pred_boxes[:, 3], target_boxes[:, 3])

        inter_w = (inter_x2 - inter_x1).clamp(min=0)
        inter_h = (inter_y2 - inter_y1).clamp(min=0)
        inter = inter_w * inter_h

        area_p = (pred_boxes[:, 2] - pred_boxes[:, 0]).clamp(min=0) * \
                 (pred_boxes[:, 3] - pred_boxes[:, 1]).clamp(min=0)
        area_t = (target_boxes[:, 2] - target_boxes[:, 0]).clamp(min=0) * \
                 (target_boxes[:, 3] - target_boxes[:, 1]).clamp(min=0)

        union = area_p + area_t - inter + eps
        iou = inter / union
        loss = (1.0 - iou).mean()

        ctx.save_for_backward(pred_boxes, target_boxes, inter, union)
        ctx.eps = eps
        return loss

    @staticmethod
    def backward(ctx, grad_output):
        pred_boxes, target_boxes, inter, union = ctx.saved_tensors
        eps = ctx.eps
        N = pred_boxes.size(0)

        dL_diou = -grad_output / N
        d_inter = dL_diou / (union + eps)
        d_union = -dL_diou * inter / (union ** 2 + eps)

        px1, py1, px2, py2 = pred_boxes.unbind(1)
        tx1, ty1, tx2, ty2 = target_boxes.unbind(1)

        inter_w = (torch.min(px2, tx2) - torch.max(px1, tx1)).clamp(min=0)
        inter_h = (torch.min(py2, ty2) - torch.max(py1, ty1)).clamp(min=0)
        zero = torch.zeros_like(inter_h)

        grad_pred = torch.zeros_like(pred_boxes)
        grad_pred[:, 0] = torch.where(px1 > tx1, -inter_h, zero) * d_inter \
                        + (py2 - py1).clamp(min=0) * d_union
        grad_pred[:, 1] = torch.where(py1 > ty1, -inter_w, zero) * d_inter \
                        + (px2 - px1).clamp(min=0) * d_union
        grad_pred[:, 2] = torch.where(px2 < tx2,  inter_h, zero) * d_inter \
                        - (py2 - py1).clamp(min=0) * d_union
        grad_pred[:, 3] = torch.where(py2 < ty2,  inter_w, zero) * d_inter \
                        - (px2 - px1).clamp(min=0) * d_union

        return grad_pred, None, None


def soft_iou_loss(pred, target):
    return SoftIoUFunction.apply(pred, target)


# ────────────────────────────────────────────────
# 3. Tiny detection head (builds dynamic graph)
# ────────────────────────────────────────────────
class TinyDetHead(nn.Module):
    def __init__(self, in_ch=3, num_classes=2):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
        )
        self.cls = nn.Conv2d(64, num_classes, 1)
        self.reg = nn.Conv2d(64, 4, 1)

    def forward(self, x):
        feat = self.backbone(x)                 # dynamic graph starts
        logits = self.cls(feat)
        boxes  = torch.sigmoid(self.reg(feat))  # normalised xyxy
        return logits, boxes, feat


# ────────────────────────────────────────────────
# 4. Main demo
# ────────────────────────────────────────────────
def main():
    # --- real image from the web ---
    URL = "https://images.unsplash.com/photo-1574158622682-e40e69881006?w=800&q=80"
    # (cat photo – you can replace with any public image URL)

    orig_img, img_tensor = load_image_from_url(URL, size=320)

    device = "cpu"
    model = TinyDetHead().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    img_tensor = img_tensor.to(device)

    # Rough target box for the cat (normalised)
    target_boxes = torch.tensor([[0.18, 0.12, 0.82, 0.92]], device=device)
    target_label = torch.tensor([1], device=device)

    # ── Forward ──
    logits, box_map, feat = model(img_tensor)

    # Use the centre cell as the “positive” prediction
    _, _, H, W = logits.shape
    cy, cx = H // 2, W // 2
    pred_logits = logits[0, :, cy, cx]
    pred_box    = box_map[0, :, cy, cx]

    cls_loss  = F.cross_entropy(pred_logits.unsqueeze(0), target_label)
    box_loss  = soft_iou_loss(pred_box.unsqueeze(0), target_boxes)
    total_loss = cls_loss + 2.0 * box_loss

    print("\n=== Forward pass (web image) ===")
    print(f"Input tensor shape : {tuple(img_tensor.shape)}")
    print(f"Feature map shape  : {tuple(feat.shape)}")
    print(f"cls_loss           : {cls_loss.item():.4f}")
    print(f"box_loss (custom)  : {box_loss.item():.4f}")
    print(f"total_loss         : {total_loss.item():.4f}")
    print(f"grad_fn            : {total_loss.grad_fn}")

    # ── Backward ──
    optimizer.zero_grad(set_to_none=True)
    total_loss.backward()          # walks dynamic graph + custom Function

    print("\n=== After .backward() ===")
    for name, p in model.named_parameters():
        if p.grad is not None:
            print(f"{name:28s}  grad.norm = {p.grad.norm().item():.6f}")

    optimizer.step()
    print("\nOptimizer step completed.")

    # ── Visualisation ──
    fig, ax = plt.subplots(1, figsize=(8, 8))
    ax.imshow(orig_img)
    ax.set_title("Image from web  +  toy detection\n(custom SoftIoU Function + autograd)")

    def draw(box, color, label):
        x1, y1, x2, y2 = box.cpu().tolist()
        w, h = orig_img.size
        rect = patches.Rectangle(
            (x1 * w, y1 * h), (x2 - x1) * w, (y2 - y1) * h,
            linewidth=2.5, edgecolor=color, facecolor="none", label=label
        )
        ax.add_patch(rect)

    draw(target_boxes[0], "lime", "target")
    draw(pred_box.detach(), "red", "prediction")
    ax.legend(loc="upper right")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig("detection_web_demo.png", dpi=140, bbox_inches="tight")
    print("\nSaved: detection_web_demo.png")
    plt.show()


if __name__ == "__main__":
    main()