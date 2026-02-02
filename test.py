import OpenEXR
import Imath
import numpy as np
import cv2

def read_exr_depth(exr_path):
    """
    Reads BEDLAM2 EXR depth file and returns HxW float32 depth array.
    Depth is stored in FinalImageMovieRenderQueue_WorldDepth.R (float16).
    """

    exr = OpenEXR.InputFile(exr_path)
    header = exr.header()

    dw = header['dataWindow']
    W = dw.max.x - dw.min.x + 1
    H = dw.max.y - dw.min.y + 1

    # half float (16-bit)
    pt_half = Imath.PixelType(Imath.PixelType.HALF)

    # depth layer name for bedlam2
    layer_name = "FinalImageMovieRenderQueue_WorldDepth"

    # default channel name convention is layer.channel (e.g depth.R)
    depth_channel = f"{layer_name}.R"

    if depth_channel not in header['channels']:
        raise KeyError(f"Depth channel not found in EXR: {depth_channel}")

    # read as float16 then convert
    raw = exr.channel(depth_channel, pt_half)
    depth = np.frombuffer(raw, dtype=np.float16).reshape(H, W).astype(np.float32)

    return depth / 100.0


path = "/vast/projects/lingjie6/egocentric-video-model/boaoshi/train_datasets/bedlam2/20250214_1_250_chemicalplant_upperbody/exr_depth/seq_000229/seq_000229_0020.exr"
depth = read_exr_depth(path)
cv2.imwrite("depth.png", depth / np.max(depth) * 255)