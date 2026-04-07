import os
import importlib
from typing import Union
import numpy as np
import torch
from PIL import Image


def _load_sam3_modules():
    sam3_module = importlib.import_module("sam3")
    box_ops_module = importlib.import_module("sam3.model.box_ops")
    image_processor_module = importlib.import_module("sam3.model.sam3_image_processor")
    vis_module = importlib.import_module("sam3.visualization_utils")
    sam3_root = os.path.dirname(sam3_module.__file__)
    return {
        "build_sam3_image_model": getattr(sam3_module, "build_sam3_image_model"),
        "box_xywh_to_cxcywh": getattr(box_ops_module, "box_xywh_to_cxcywh"),
        "Sam3Processor": getattr(image_processor_module, "Sam3Processor"),
        "normalize_bbox": getattr(vis_module, "normalize_bbox"),
        "sam3_root": sam3_root,
    }


def build_sam3_image_processor():
    sam3_items = _load_sam3_modules()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if torch.cuda.get_device_capability()[0] >= 8:
            torch.autocast("cuda", dtype=torch.bfloat16).__enter__()

    bpe_path = f"{sam3_items['sam3_root']}/assets/bpe_simple_vocab_16e6.txt.gz"
    model = sam3_items["build_sam3_image_model"](bpe_path=bpe_path)
    return model


def _to_pil_image(image: Union[str, Image.Image]) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, str):
        return Image.open(image).convert("RGB")
    raise TypeError("image must be a path string or PIL.Image.Image")


def inference_single_image_with_bbox(
    image: Union[str, Image.Image],
    bbox,
    model=None,
    threshold: float = 0.0,
    save_path: str = None,
) -> Image.Image:
    """
    Segment one human instance from one image using a bbox prompt.

    Args:
        image: image path or PIL image.
        model: pre-built SAM3 model. If None, it will be created.
        threshold: threshold applied on predicted mask/logits.
        save_path: optional path to save binary mask image.

    Returns:
        PIL.Image.Image with mode 'L' (0 background, 255 foreground).
    """
    image_pil = _to_pil_image(image)
    width, height = image_pil.size
    sam3_items = _load_sam3_modules()

    if model is None:
        model = build_sam3_image_processor()

    processor = sam3_items["Sam3Processor"](model, confidence_threshold=0.5)
    inference_state = processor.set_image(image_pil)
    processor.reset_all_prompts(inference_state)

    x1, y1, x2, y2 = bbox

    box_input_xywh = torch.tensor([x1 * width, y1 * height, (x2 - x1) * width, (y2 - y1) * height]).view(-1, 4)
    box_input_cxcywh = sam3_items["box_xywh_to_cxcywh"](box_input_xywh)
    norm_box_cxcywh = sam3_items["normalize_bbox"](box_input_cxcywh, width, height).flatten().tolist()

    processor.reset_all_prompts(inference_state)
    inference_state = processor.add_geometric_prompt(
        state=inference_state,
        box=norm_box_cxcywh,
        label=True,
    )

    raw_mask = inference_state["masks"]
    if isinstance(raw_mask, torch.Tensor):
        masks = raw_mask.detach().cpu().numpy()
    else:
        masks = np.asarray(raw_mask)

    if masks.ndim == 2:
        masks = masks[None, ...]
    elif masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    elif masks.ndim > 3:
        masks = masks.reshape(masks.shape[0], masks.shape[-2], masks.shape[-1])

    masks_bool = masks > threshold

    x1_pix = int(np.clip(np.floor(x1 * width), 0, width - 1))
    y1_pix = int(np.clip(np.floor(y1 * height), 0, height - 1))
    x2_pix = int(np.clip(np.ceil(x2 * width), x1_pix + 1, width))
    y2_pix = int(np.clip(np.ceil(y2 * height), y1_pix + 1, height))

    if masks_bool.shape[0] == 0:
        selected_mask = np.zeros((height, width), dtype=np.uint8)
    else:
        in_box_counts = []
        for candidate in masks_bool:
            in_box_counts.append(int(candidate[y1_pix:y2_pix, x1_pix:x2_pix].sum()))

        best_idx = int(np.argmax(in_box_counts))
        selected_mask = (masks_bool[best_idx].astype(np.uint8) * 255)

    mask_img = Image.fromarray(selected_mask, mode="L")

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        mask_img.save(save_path)

    return mask_img


def inference_images_bbx(image, bbx_norm, model=None, save_path: str = None):
    """
    Backward-compatible wrapper.

    Treats `bbx_norm` as normalized xyxy bbox and returns a binary PIL mask image.
    """
    return inference_single_image_with_bbox(
        image=image,
        bbox=bbx_norm,
        model=model,
        save_path=save_path,
    )