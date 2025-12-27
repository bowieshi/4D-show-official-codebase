import sys
sys.path.append("/home/boaoshi/vggt")
from hmr4d.utils.preproc import Extractor
import glob
import numpy as np
import os.path as osp
import cv2
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor
import os.path as osp
import os
import pickle


def read_rgb_image(image_path):
    color_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if color_bgr is None:
        raise ValueError(f"Failed to read image from {image_path}")
    color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB) # if RGB images are used
    return color_rgb

def load_single_image(args):
    i, images_dir, category_name, sequence_name = args
    color_image_path = osp.join(images_dir, category_name, "png", sequence_name, sequence_name + f"_{i:04d}.png")
    return read_rgb_image(color_image_path)

def load_images_parallel(length, images_dir, category_name, sequence_name, max_workers=32):
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Create arguments for each image
        args_list = [(i, images_dir, category_name, sequence_name) for i in range(length)]
        
        # Load images in parallel
        images = list(executor.map(load_single_image, args_list))
    
    return images

def draw_bounding_box(image, bbx_xy, bbx_s, color=(0, 255, 0), thickness=2):
    """
    Draw bounding box on image
    
    Args:
        image: RGB image as numpy array
        bbx_xy: (x, y) center coordinates of bounding box
        bbx_s: size (width/height) of bounding box
        color: BGR color tuple (default green)
        thickness: line thickness
    """
    # Convert RGB to BGR for OpenCV
    img_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
    # Calculate bounding box coordinates
    x_center, y_center = bbx_xy
    half_size = bbx_s / 2
    
    x1 = int(x_center - half_size)
    y1 = int(y_center - half_size)
    x2 = int(x_center + half_size)
    y2 = int(y_center + half_size)
    
    # Draw rectangle
    cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, thickness)
    
    # Draw center point
    cv2.circle(img_bgr, (int(x_center), int(y_center)), 5, (0, 0, 255), -1)
    
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

def save_annotated_images(images, bbx_xys, output_dir, sequence_name):
    """
    Save all images with bounding boxes drawn on them
    """
    os.makedirs(output_dir, exist_ok=True)
    
    for i, (image, bbx_xy) in enumerate(zip(images, bbx_xys)):
        # Extract center and scale from bbx_xys
        center = bbx_xy[:2]  # Assuming first two elements are center (x, y)
        scale = bbx_xy[2]    # Assuming third element is scale
        
        # Draw bounding box
        annotated_img = draw_bounding_box(image, center, scale)
        
        # Save image
        output_path = osp.join(output_dir, f"{sequence_name}_annotated_{i:04d}.png")
        cv2.imwrite(output_path, cv2.cvtColor(annotated_img, cv2.COLOR_RGB2BGR))
        
        print(f"Saved: {output_path}")



images_dir = "/mnt/kostas_home/boaoshi/bedlam_decompress/train_data"
def fetch_data(file, data, extractor):
    # /mnt/kostas_home/boaoshi/bedlam_decompress/processed_labels/20221015_3_250_batch01hand_orbit_archVizUI3_time10/seq_000226_02.npz
    category_name = file.split("/")[-2]
    sequence_name = file.split("/")[-1][:-7]
    human_id = file[-6:-4]

    scale = data['scale'].reshape(-1, 1)
    center = data['center']
    length = scale.shape[0]
    if length == 0:
        return None
    images = []
    bbx_xys = []
    # for i in range(length):
    #     color_image_path = osp.join(images_dir, category_name, "png", sequence_name, sequence_name + f"_{i:04d}.png")
    #     image = read_rgb_image(color_image_path)
    #     images.append(image)
    images = load_images_parallel(length, images_dir, category_name, sequence_name)
    images = np.stack(images, axis=0)
    bbx_xys = np.concatenate([center, scale * 200], axis=1)
    # output_dir = "annotated_images"
    # save_annotated_images(images, bbx_xys, output_dir, sequence_name)
    # exit()

    vit_features = extractor.extract_video_features(images, bbx_xys)
    return vit_features

def main():
    path = "/mnt/kostas_home/boaoshi/bedlam_decompress/processed_labels"
    all_npz = glob.glob(osp.join(path, "**/*.npz"), recursive=True)
    vit_feature = {}
    extractor = Extractor()
    # add progressing bar
    for i, file in tqdm(enumerate(all_npz), total=len(all_npz)):
        data = np.load(file)
        key_name = "/".join(file.split("/")[-2:])
        vit_feature[key_name] = fetch_data(file, data, extractor)
        if i % 5000 == 0:
            with open(f'vit_feature_{i}.pkl', 'wb') as f:
                pickle.dump(vit_feature, f)
    # Save vit_feature dictionary
    with open('vit_feature.pkl', 'wb') as f:
        pickle.dump(vit_feature, f)
main()