# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import gzip
import json
import os.path as osp
import os
import logging
from glob import glob
import sys

import cv2
import random
import numpy as np
import open3d as o3d
import OpenEXR
import Imath
import pickle

from data.dataset_util import *
from data.base_dataset import BaseDataset
sys.path.append("/home/boaoshi/vggt")
# from hmr4d.utils.preproc import Extractor

from collections import defaultdict

def group_by_sequence(imgname):
    groups = defaultdict(list)

    for x in imgname:
        seq = x.split('/')[0]   # "seq_000000"
        groups[seq].append(x)

    # convert dict to list of lists (if needed)
    return list(groups.values())

def axis_angle_to_rotation_matrix(axis_angle):
    """
    Convert axis-angle to rotation matrix using Rodrigues formula
    
    Args:
        axis_angle: [..., 3] array of axis-angle representations
        
    Returns:
        rotation_matrix: [..., 3, 3] rotation matrices
    """
    axis_angle = np.asarray(axis_angle)
    original_shape = axis_angle.shape
    axis_angle = axis_angle.reshape(-1, 3)
    
    angle = np.linalg.norm(axis_angle, axis=-1, keepdims=True)
    axis = axis_angle / (angle + 1e-8)
    
    cos_angle = np.cos(angle)
    sin_angle = np.sin(angle)
    
    # Skew-symmetric matrix for cross product
    batch_size = axis.shape[0]
    zero = np.zeros(batch_size)
    skew_symmetric = np.stack([
        zero, -axis[:, 2], axis[:, 1],
        axis[:, 2], zero, -axis[:, 0],
        -axis[:, 1], axis[:, 0], zero
    ], axis=-1).reshape(batch_size, 3, 3)
    
    # Rodrigues formula: R = I + sin(θ)*K + (1-cos(θ))*K^2
    identity = np.eye(3).reshape(1, 3, 3).repeat(batch_size, axis=0)
    K_squared = np.matmul(skew_symmetric, skew_symmetric)
    
    rotation_matrix = (identity + sin_angle[:, :, None] * skew_symmetric + (1 - cos_angle)[:, :, None] * K_squared)
    
    return rotation_matrix.reshape(*original_shape[:-1], 3, 3)

def rotation_matrix_to_rotation_6d(rotation_matrix):
    """
    Convert rotation matrix to 6D rotation representation
    
    Args:
        rotation_matrix: [..., 3, 3] rotation matrices
        
    Returns:
        rotation_6d: [..., 6] 6D rotation representations
    """
    rotation_matrix = np.asarray(rotation_matrix)
    return rotation_matrix[..., :2].reshape(*rotation_matrix.shape[:-2], 6)

def axis_angle_to_rotation_6d(axis_angle):
    """
    Convert axis-angle directly to 6D rotation representation
    
    Args:
        axis_angle: [..., 3] axis-angle representations
        
    Returns:
        rotation_6d: [..., 6] 6D rotation representations
    """
    rotation_matrix = axis_angle_to_rotation_matrix(axis_angle)
    return rotation_matrix_to_rotation_6d(rotation_matrix)

IMAGE_SIZE = 256
IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]
NUM_POSE_PARAMS = 23
NUM_BETAS = 10
NUM_JOINTS = 44
NUM_PARAMS_SMPL = 24
NUM_PARAMS_SMPLX = 22 # Only body

openpose2coco_mapping = [0, 16, 15, 18, 17, 5, 2, 6, 3, 7, 4, 12, 9, 13, 10, 14, 11]
train_seq = [
    # "20240416_1_171_yogastudio_orbit_timeofday", 
    # "20240423_1_171_yogastudio_staticloc_timeofday", 
    # "20240424_1_171_citysample_orbit", 
    # "20240425_1_171_citysample_dolly", 
    # "20240425_1_171_hdri", 
    # "20240426_5_100_citysample_orbit", 
    # "20240429_1_171_stadium", 
    # "20240502_5_200_citysample_dolly", 
    # "20240506_10_200_hdri", 
    # "20240506_5_200_citysample_orbit", 
    # "20240507_5_200_citysample_dollyz", 
    # "20240514_1_1001_citysample_tracking", 
    # "20240604_5_500_citysample_tracking", 
    # "20240605_3_500_busstation_tracking", 
    # "20240606_1_500_stadium_closeup", 
    # "20240606_4_250_busstation_orbit", 
    # "20240611_5_200_citysamplenight_dolly", 
    # "20240611_5_250_archmodelsvol8_dolly", 
    # "20240613_1_200_hdri", 
    # "20240614_1_300_hdri", 
    # "20240614_5_200_citysamplenight_tracking", 
    # "20240617_10_500_hdri", 
    # "20240618_1_500_ai0805_orbit", 
    # "20240619_1_250_ai1004_tracking", 
    # "20240619_2_250_ai1004_orbit", 
    # "20240620_5_250_archmodelsvol8_dollyz", 
    # "20240625_1_2337_hdri", 
    # "20240628_1_250_ai1004_tracking", 
    # "20240628_4_250_busstation_orbit", 
    # "20240701_1_250_ai0901_lookat", 
    # "20240703_1_250_ai0901_orbit_portrait", 
    # "20240708_1_250_ai0901_static_portrait", 
    # "20240709_5_250_archmodelsvol8_zoom", 
    # "20240710_1_250_ai0805_orbit_portrait", 
    # "20240711_5-10_250_busstation_orbit_zoom", 
    # "20240725_1_250_ai0805_vcam", 
    # "20240726_1_250_ai0805_vcam", 
    # "20240729_1_250_ai1004_vcam", 
    # "20240730_1_250_ai1101_vcam", 
    # "20240731_1_1827_hdri", 
    # "20240806_1_250_ai1101_vcam", 
    # "20240808_1_250_ai1105_vcam", 
    # "20240809_1_250_ai1102_vcam", 
    # "20240813_1_250_ai1004_tracking", 
    # "20241001_5-10_250_busstation_orbit_zoom", 
    # "20241107_1_250_archmodelsvol8_tracking", 
    # "20241114_1_4619_hdri", 
    # "20241204_1_2120_hdri", 
    # "20241210_5-10_250_rome_dollyz_zoom", 
    # "20241211_5-10_250_rome_orbit_zoom", 
    # "20241212_5-10_250_rome_dolly_zoom", 
    # "20241213_1_250_rome_tracking", 
    # "20241217_1_250_rome_vcam", 
    # "20241219_5_250_chemicalplant_dollyz_zoom", 
    # "20250103_1_250_rome_vcam", 
    # "20250110_1_250_chemicalplant_vcam", 
    # "20250113_1_250_rome_vcam", 
    # "20250114_4-5_250_chemicalplant_dolly_zoom", 
    # "20250123_1_250_chemicalplant_vcamego", 
    # "20250131_1_250_ai1102_vcamego", 
    "20250206_4-7_250_yakohama_vcamego_approach", 
    "20250211_1_250_ai1105_upperbody", 
]
test_seq = [
    # "20250212_1_250_yakohama_upperbody", 
    # "20250214_1_250_chemicalplant_upperbody", 
    "20250218_2-3_250_middleeast_upperbody", 
    "20250219_3-4_250_middleeast_vcam_approach"
]


def read_rgb_image(image_path):
    color_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if color_bgr is None:
        raise ValueError(f"Failed to read image from {image_path}")
    color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB) # if RGB images are used
    return color_rgb

def read_exr_file(exr_path):
    """ 
    Load an EXR file and return a dictionary:
        {
            'ActorHitProxyMask00': HxW uint32 (object ID mask),
            'FinalImageMovieRenderQueue_WorldDepth': HxW float32,
            'SomeColorLayer': HxWx3 float32,
            ...
        }
    ActorHitProxyMask layers are decoded into integer masks automatically.
    Other layers are loaded as float32 arrays, stacking RGBA channels if present.
    """
    exr = OpenEXR.InputFile(exr_path)
    header = exr.header()

    dw = header['dataWindow']
    W = dw.max.x - dw.min.x + 1
    H = dw.max.y - dw.min.y + 1

    pt = Imath.PixelType(Imath.PixelType.FLOAT)
    channels = list(header['channels'].keys())

    # Group channels by layer
    layers = {}
    for ch in channels:
        if '.' in ch:
            layer, chan = ch.rsplit('.', 1)
        else:
            layer, chan = ch, ch
        raw = exr.channel(ch, pt)
        arr = np.frombuffer(raw, dtype=np.float32).reshape(H, W)
        layers.setdefault(layer, {})[chan] = arr

    output = {}

    for layer, chans in layers.items():
        if layer.startswith("ActorHitProxyMask"):
            # decode 4-channel RGBA to uint32
            R = chans.get('R', np.zeros((H, W), dtype=np.uint32)).astype(np.uint32)
            G = chans.get('G', np.zeros((H, W), dtype=np.uint32)).astype(np.uint32)
            B = chans.get('B', np.zeros((H, W), dtype=np.uint32)).astype(np.uint32)
            A = chans.get('A', np.zeros((H, W), dtype=np.uint32)).astype(np.uint32)
            mask = R + (G << 8) + (B << 16) + (A << 24)
            output[layer] = mask
        else:
            # reassemble channels into HxWxC
            order = []
            for c in ['R','G','B','A']:
                if c in chans:
                    order.append(chans[c])
            if len(order) == 0:
                # fallback for unusual channel names
                stacked = np.stack(list(chans.values()), axis=-1)
                output[layer] = stacked
            elif len(order) == 1:
                output[layer] = order[0]
            else:
                output[layer] = np.stack(order, axis=-1)

    return depth_image, mask_image

def check_human_visibility(centers, width=1280, height=720):
    # center should be in the midlle square of image
    centers = np.array(centers)
    centers_x = centers[:, 1]
    centers_y = centers[:, 0]
    visible_mask = (0 < centers_x) & (centers_x < height) & (0 < centers_y) & (centers_y < width)
    if width > height:
        visible_mask = visible_mask & ((width - height) / 2 < centers_y) & (centers_y < width - (width - height) / 2)
    else:
        visible_mask = visible_mask & ((height - width) / 2 < centers_x) & (centers_x < height - (height - width) / 2)
    # print("visible_mask sum: ", visible_mask.sum(), " / ", len(centers))
    visible_mask = np.ones_like(visible_mask, dtype=bool)
    return visible_mask

class BEDLAM2Dataset(BaseDataset):
    def __init__(
        self,
        common_conf,
        split: str = "train",
        BEDLAM2_DIR: str = "/mnt/kostas-graid/datasets/boaoshi/train_dataset/bedlam2",
        min_num_images: int = 20,
        len_train: int = 100000,
        len_test: int = 10000,
    ):
        """
        Initialize the BehaveDataset.

        Args:
            common_conf: Configuration object with common settings.
            split (str): Dataset split, either 'train' or 'test'.
            Behave_DIR (str): Directory path to CO3D data.
            Behave_ANNOTATION_DIR (str): Directory path to CO3D annotations.
            min_num_images (int): Minimum number of images per sequence.
            len_train (int): Length of the training dataset.
            len_test (int): Length of the test dataset.
        Raises:
            ValueError: If CO3D_DIR or CO3D_ANNOTATION_DIR is not specified.
        """
        super().__init__(common_conf=common_conf)

        self.debug = common_conf.debug
        self.training = common_conf.training
        self.get_nearby = common_conf.get_nearby
        self.load_depth = common_conf.load_depth
        self.inside_random = common_conf.inside_random
        self.allow_duplicate_img = common_conf.allow_duplicate_img

        self.split = split
        if split == "train":
            self.category_list = train_seq
        elif split == "test":
            self.category_list = test_seq

        if BEDLAM2_DIR is None:
            raise ValueError("BEDLAM2_DIR must be specified.")

        if split == "train":
            self.split_name_list = train_seq
            self.len_train = len_train
        elif split == "test":
            self.split_name_list = test_seq
            self.len_train = len_test
        else:
            raise ValueError(f"Invalid split: {split}")

        self.min_num_images = min_num_images

        logging.info(f"BEDLAM2 is {BEDLAM2_DIR}")

        self.BEDLAM2_DIR = BEDLAM2_DIR

        self.images_dir = os.path.join(BEDLAM2_DIR, "train_data")
        self.label_path = os.path.join(BEDLAM2_DIR, "proccessed_labels")
        self.category_list = os.listdir(self.images_dir)
        self.imgnames = {}
        self.scales = {}
        self.centers = {}
        self.body_poses = {}
        self.betas = {}
        self.cam_ints = {}
        self.keypoints = {}
        self.lengths = {}
        self.cam_exts = {}
        self.trans_cams = {}
        self.visible_mask = {}
        self.sequence_list = []
        print("category_list: ", self.category_list)

        # ['imgname', 'center', 'scale', 'pose_cam', 'pose_world', 'shape', 'trans_cam', 'trans_world', 'gtkps', 'cam_int', 'cam_ext', 'gender', 'lh_c', 'rh_c', 'lh_s', 'rh_s', 'proj_verts', 'hand_det_conf']
        
        for category in self.category_list:
            if category not in self.split_name_list:
                continue
            data = np.load(os.path.join(self.label_path, category + ".npz"), allow_pickle=True)
            imgname = data['imgname']
            seq_list = group_by_sequence(imgname)
            
            for i, img_names in enumerate(seq_list):
                seq_name = category + "_" + img_names[0].split("/")[0]
                # if (data['center'].shape[0] < 5):
                #     continue
                # if "closeup" in seq_name:
                #     height, width = (1280, 720)
                # else:
                #     height, width = (720, 1280)
                # visible_mask = check_human_visibility(data['center'], width, height)
                # if (visible_mask.sum() < 5):
                #     continue
                self.sequence_list.append(seq_name)
                # self.visible_mask[seq_name] = visible_mask
                # self.imgnames[seq_name] = data['imgname']
                self.scales[seq_name] = data['scale']
                self.centers[seq_name] = data['center']
                if 'pose_cam' in data:
                    self.body_poses[seq_name] = data['pose_cam'][:, :NUM_PARAMS_SMPL * 3].astype(np.float) #Change 24
                elif 'pose' in data:
                    self.body_poses[seq_name] = data['pose'][:, :NUM_PARAMS_SMPL * 3].astype(np.float) #Change 24
                else:
                    self.body_poses[seq_name] = np.zeros((len(self.imgnames[seq_name]), NUM_PARAMS_SMPL*3), dtype=np.float32)
                # axis-angle to rotation 6d
                self.body_poses[seq_name] = axis_angle_to_rotation_6d(self.body_poses[seq_name].reshape(-1, NUM_PARAMS_SMPL, 3)).reshape(-1, NUM_PARAMS_SMPL * 6)

                self.betas[seq_name] = data['shape'].astype(np.float)[:,:NUM_BETAS]
                self.cam_ints[seq_name] = data['cam_int']
                self.keypoints[seq_name] = data['gtkps'][:,:NUM_JOINTS]
                self.lengths[seq_name] = self.scales[seq_name].shape[0]
                if 'cam_ext' in data:
                    self.cam_exts[seq_name] = data['cam_ext']
                else:
                    print("warning: cam_ext not in data!")
                    self.cam_exts[seq_name] = np.zeros((self.imgnames[seq_name].shape[0], 4, 4))

                #Only for BEDLAM and AGORA
                if 'trans_cam' in data:
                    self.trans_cams[seq_name] = data['trans_cam'] + data['cam_ext'][:, :, 3][:, :3]
                    # self.trans_cams[seq_name] = np.zeros_like(self.trans_cams[seq_name])
                else:
                    self.trans_cams[seq_name] = np.zeros((self.imgnames[seq_name].shape[0],3))
                
        logging.info(f'Loaded BEDLAM dataset, num samples {len(self.sequence_list)}')
        print(f'Loaded BEDLAM dataset, num samples {len(self.sequence_list)}')
        self.len_train = len(self.sequence_list)

    def __len__(self):
        return self.len_train
    
    def get_data(
        self,
        seq_index: int = None,
        img_per_seq: int = None,
        seq_name: str = None,
        ids: list = None,
        aspect_ratio: float = 1.0,
    ) -> dict:
        """
        Retrieve data for a specific sequence.

        Args:
            seq_index (int): Index of the sequence to retrieve.
            img_per_seq (int): Number of images per sequence.
            seq_name (str): Name of the sequence.
            ids (list): Specific IDs to retrieve.
            aspect_ratio (float): Aspect ratio for image processing.

        Returns:
            dict: A batch of data including images, depths, and other metadata.
        """
        if self.inside_random:
            seq_index = random.randint(0, self.len_train - 1)
            
        if seq_name is None:
            seq_name = self.sequence_list[seq_index]

        if ids is None:
            # seq_len = np.random.randint(10, 40)  # choose length between 20 and 40
            seq_len = img_per_seq
            # seq_len = 10
            # seq_len = min(seq_len, self.lengths[seq_name])
            valid_idx = np.nonzero(self.visible_mask[seq_name])[0]
            start_idx = np.random.randint(0, valid_idx.shape[0] - seq_len + 1)
            ids = np.arange(start_idx, start_idx + seq_len)
            ids = valid_idx[ids]
            assert self.visible_mask[seq_name][ids].all()
            # ids = np.random.choice(
            #     len(metadata), img_per_seq, replace=self.allow_duplicate_img
            # )

        target_image_shape = self.get_target_shape(aspect_ratio)

        images = []
        depths = []
        cam_points = []
        world_points = []
        point_masks = []
        extrinsics = []
        intrinsics = []
        original_sizes = []
        smpl_params_list = []
        bbx_xys_list = []
        kp2d_list = []
        vit_feature_list = []

        category_name, sequence_name, human_id = seq_name[:-14], seq_name[-13:-3], seq_name[-2:]
        vit_feature_file = os.path.join(self.vit_feature_path, category_name, sequence_name + "_" + human_id + ".pkl")
        vit_feature = pickle.load(open(vit_feature_file, "rb"))

        for i in ids:
            color_image_path = osp.join(self.images_dir, category_name, "png", sequence_name, sequence_name + f"_{i:04d}.png")

            image = read_rgb_image(color_image_path)

            if self.load_depth:
                exr_path = osp.join(self.images_dir, category_name, "exr", sequence_name, sequence_name + f"_{i:04d}_depth.exr")
                depth_map, mask_image = read_exr_file(exr_path, 1.0)

                depth_map = threshold_depth_map(
                    depth_map, min_percentile=-1, max_percentile=98
                )
                if depth_map.shape != image.shape[:2]:
                    # reshape depth map to match image size
                    depth_map = cv2.resize(depth_map, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
            else:
                depth_map = None

            original_size = np.array(image.shape[:2])
            extri_opencv = np.array(self.cam_exts[seq_name][i][:3, :])
            intri_opencv = np.array(self.cam_ints[seq_name][i])
            smpl_params = np.concatenate([self.body_poses[seq_name][i], self.trans_cams[seq_name][i], self.betas[seq_name][i]], axis=0)
            # print("smpl_params: ", self.body_poses[seq_name][i].shape, self.trans_cams[seq_name][i].shape, self.betas[seq_name][i].shape)
            bbx_xys = np.concatenate([self.centers[seq_name][i], np.array([self.scales[seq_name][i]])], axis=0)
            kp2d = self.keypoints[seq_name][i][openpose2coco_mapping]
            # 20221020_3-8_250_highbmihand_zoom_highSchoolGym_a/seq_000233_02.npz
            (
                image,
                depth_map,
                extri_opencv,
                intri_opencv,
                world_coords_points,
                cam_coords_points,
                point_mask,
                bbx_xys, 
                kp2d, 
                _,
            ) = self.process_one_image(
                image,
                depth_map,
                extri_opencv,
                intri_opencv,
                original_size,
                target_image_shape,
                bbx_xys, 
                kp2d, 
                filepath=osp.join(self.images_dir, category_name, "png", sequence_name),
            )
            # print("bbx_xys: ", bbx_xys[0], bbx_xys[1], bbx_xys[2] * 200)

            images.append(image)
            depths.append(depth_map)
            extrinsics.append(extri_opencv)
            intrinsics.append(intri_opencv)
            cam_points.append(cam_coords_points)
            world_points.append(world_coords_points)
            point_masks.append(point_mask)
            original_sizes.append(original_size)
            smpl_params_list.append(smpl_params)
            bbx_xys_list.append(bbx_xys)
            kp2d_list.append(kp2d)
            vit_feature_list.append(vit_feature)

        set_name = "bedlam"
        # vit_features = self.extractor.extract_video_features(images, bbx_xys)
        # (N, 1024)
        # vit_feature_list = np.stack(vit_feature_list, axis=0)

        batch = {
            "seq_name": set_name + "_" + seq_name,
            "ids": ids,
            "frame_num": len(extrinsics),
            "images": images,
            "depths": depths,
            "extrinsics": extrinsics,
            "intrinsics": intrinsics,
            "cam_points": cam_points,
            "world_points": world_points,
            "point_masks": point_masks,
            "original_sizes": original_sizes,
            # "smpl_params": smpl_params_list,
            # "bbx_xys": bbx_xys_list, 
            # "vit_feature": vit_feature_list, 
            # "kp2d": kp2d_list
        }
        # extrinsics:  (10, 4, 4)
        # intrinsics:  (10, 3, 3)
        # body_poses:  (10, 72)
        # trans_cam:  (10, 3)
        # bbx_xys:  (10, 3)
        # vit_features:  (10, 1024)
        # kp2d:  (10, 17, 3)
        return batch


import argparse
from hydra import initialize, compose
from omegaconf import DictConfig, OmegaConf
if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Train model with configurable YAML file")
    parser.add_argument(
        "--config", 
        type=str, 
        default="default",
        help="Name of the config file (without .yaml extension, default: default)"
    )
    args = parser.parse_args()

    with initialize(version_base=None, config_path="config"):
        cfg = compose(config_name=args.config)
    bedlam_dataset = BEDLAM2Dataset(
        common_conf=cfg.data.train.common_config,
        split="train",
        BEDLAM2_DIR="/mnt/kostas-graid/datasets/boaoshi/train_dataset/bedlam2",
        min_num_images=24,
        len_train=100000,
        len_test=10000,
    )
    
    num_workers = 30  # adjust based on your CPU cores
    batch_size = 1    # load one item per worker
    # from torch.utils.data import DataLoader
    # loader = DataLoader(
    #     behave_dataset,
    #     batch_size=batch_size,
    #     num_workers=num_workers,
    #     shuffle=False,
    #     collate_fn=lambda x: x[0],  # because your dataset returns dicts
    # )

    # # --- iterate over dataset in parallel ---
    # for i, batch in enumerate(loader):
    #     try:
    #         print(
    #             f"batch: {i} | seq_name: {batch['seq_name']} | frame_num: {batch['frame_num']}"
    #         )
    #     except Exception as e:
    #         print(f"❌ Error in batch {i}: {e}")
    for i in range(len(bedlam_dataset)):
        batch = bedlam_dataset[(i, None, 1.0)]
        print("batch: ", i, " seq_name: ", batch["seq_name"], " frame_num: ", batch["frame_num"])
        # print("smpl_params: ", batch["smpl_params"])
    # batch = behave_dataset.get_data(seq_index=0, img_per_seq=4)
    # pcl = batch["cam_points"][0].reshape(-1, 3)
    # print(pcl.shape)
    # pcd = o3d.geometry.PointCloud()
    # pcd.points = o3d.utility.Vector3dVector(pcl)
    # o3d.io.write_point_cloud("output.ply", pcd)
    # print("✅ Saved point cloud to output.ply")

# python -m data.datasets.bedlam2 --config default.yaml