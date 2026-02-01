import os
# Must be set before torch import to allow MPS ops that lack Metal kernels to fall back to CPU
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import platform

import torch
import torchvision
from torchvision import models
import matplotlib.pyplot as plt
from PIL import Image


def get_device() -> torch.device:
    """Pick the best available accelerator."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


def load_model():
    """Return a frozen ResNet-18 with its recommended preprocessing transform."""
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.eval()
    return model, weights


def classify(image: Image.Image, model, weights, top_k: int = 5):
    """Run inference and return (top-k class names, top-k probabilities)."""
    transform = weights.transforms()
    x = transform(image).unsqueeze(0)  # add batch dim

    with torch.no_grad():
        logits = model(x)

    probs = logits.squeeze(0).softmax(0)
    top = probs.topk(top_k)
    names = [weights.meta["categories"][i] for i in top.indices.tolist()]
    scores = top.values.numpy()
    return names, scores


def show_results(image: Image.Image, names: list[str], scores) -> None:
    """Display the image alongside a horizontal bar chart of predictions."""
    fig, (ax_img, ax_bar) = plt.subplots(1, 2, figsize=(10, 3.5))

    ax_img.imshow(image)
    ax_img.axis("off")
    ax_img.set_title("Input image")

    # Reverse so the highest-probability bar appears at the top
    ax_bar.barh(range(len(names)), scores[::-1], color="steelblue")
    ax_bar.set_yticks(range(len(names)))
    ax_bar.set_yticklabels(names[::-1])
    ax_bar.set_xlabel("Probability")
    ax_bar.set_title("Top-5 ImageNet predictions")
    ax_bar.set_xlim(0, 1)

    plt.tight_layout()
    plt.show()


def main() -> None:
    print(f"Python {platform.python_version()} | torch {torch.__version__} | torchvision {torchvision.__version__}")

    device = get_device()
    print(f"Device: {device}", end="")
    if device.type == "cuda":
        print(f" ({torch.cuda.get_device_name(0)})", end="")
    print()

    parser = argparse.ArgumentParser(description="Classify an image with ResNet-18")
    parser.add_argument("image", help="Path to the image file")
    args = parser.parse_args()

    image = Image.open(args.image).convert("RGB")
    print(f"Image: {image.size[0]}x{image.size[1]}")

    model, weights = load_model()
    names, scores = classify(image, model, weights)

    print("Top-5 predictions:")
    for name, prob in zip(names, scores):
        print(f"  {name:<30} {prob:.1%}")

    show_results(image, names, scores)


if __name__ == "__main__":
    main()
