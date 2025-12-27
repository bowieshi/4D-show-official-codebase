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
    "20221010_3_1000_batch01hand", 
    "20221010_3-10_500_batch01hand_zoom_suburb_d",
    # "20221011_1_250_batch01hand_closeup_suburb_a", 
    # "20221011_1_250_batch01hand_closeup_suburb_b", 
    # "20221011_1_250_batch01hand_closeup_suburb_c", 
    # "20221011_1_250_batch01hand_closeup_suburb_d", 
    # "20221012_1_500_batch01hand_closeup_highSchoolGym", 
    "20221012_3-10_500_batch01hand_zoom_highSchoolGym", 
    "20221013_3-10_500_batch01hand_static_highSchoolGym", 
    "20221013_3_250_batch01hand_static_bigOffice", 
    "20221013_3_250_batch01hand_orbit_bigOffice", 
    "20221014_3_250_batch01hand_orbit_archVizUI3_time15", 
    "20221015_3_250_batch01hand_orbit_archVizUI3_time19", 
    "20221015_3_250_batch01hand_orbit_archVizUI3_time12", 
    "20221015_3_250_batch01hand_orbit_archVizUI3_time10", 
    "20221017_3_1000_batch01hand", 
    "20221018_1_250_batch01hand_zoom_suburb_b", 
    "20221018_3-8_250_batch01hand", 
    "20221018_3_250_batch01hand_orbit_archVizUI3_time15", 
    "20221018_3-8_250_batch01hand_pitchUp52_stadium", 
    "20221018_3-8_250_batch01hand_pitchDown52_stadium", 
    "20221019_3_250_highbmihand", 
    # "20221019_1_250_highbmihand_closeup_suburb_b", 
    "20221019_3-8_250_highbmihand_orbit_stadium", 
    "20221019_3-8_1000_highbmihand_static_suburb_d", 
    "20221020_3-8_250_highbmihand_zoom_highSchoolGym_a", 
    "20221022_3_250_batch01handhair_static_bigOffice", 
    "20221024_10_100_batch01handhair_zoom_suburb_d", 
]
test_seq = [
    # "20221019_1_250_highbmihand_closeup_suburb_c", 
    "20221024_3-10_100_batch01handhair_static_highSchoolGym"
]


def read_rgb_image(image_path):
    color_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if color_bgr is None:
        raise ValueError(f"Failed to read image from {image_path}")
    color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB) # if RGB images are used
    return color_rgb

def read_depth_image(depth_path, depth_scale):
    """
    Read depth from EXR file with 'Depth' channel
    Returns: H x W depth image as numpy array
    """
    exr_file = OpenEXR.InputFile(depth_path)
    header = exr_file.header()
    dw = header['dataWindow']
    
    # Calculate dimensions
    width = dw.max.x - dw.min.x + 1
    height = dw.max.y - dw.min.y + 1
    
    # Read the Depth channel
    channel_str = exr_file.channel('Depth', Imath.PixelType(Imath.PixelType.FLOAT))
    exr_file.close()
    
    # Convert to numpy array
    depth_map = np.frombuffer(channel_str, dtype=np.float32)
    depth_map = depth_map.reshape(height, width)  # H x W format
    
    return depth_map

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

class BEDLAMDataset(BaseDataset):
    def __init__(
        self,
        common_conf,
        split: str = "train",
        BEDLAM_DIR: str = "/mnt/kostas_home/boaoshi/bedlam_decompress",
        VIT_FEATURE_PATH: str = "/home/boaoshi/vggt/scripts/vit_feature", 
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

        # self.extractor = Extractor()

        if BEDLAM_DIR is None:
            raise ValueError("BEDLAM_DIR must be specified.")

        if split == "train":
            self.split_name_list = train_seq
            self.len_train = len_train
        elif split == "test":
            self.split_name_list = test_seq
            self.len_train = len_test
        else:
            raise ValueError(f"Invalid split: {split}")

        self.min_num_images = min_num_images

        logging.info(f"BEDLAM is {BEDLAM_DIR}")

        self.BEDLAM_DIR = BEDLAM_DIR
        self.vit_feature_path = VIT_FEATURE_PATH

        self.images_dir = os.path.join(BEDLAM_DIR, "train_data")
        self.label_path = os.path.join(BEDLAM_DIR, "processed_labels")
        self.category_list = os.listdir(self.label_path)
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

        for category in self.category_list:
            if category not in self.split_name_list:
                continue
            sequence_list = os.listdir(os.path.join(self.label_path, category))
            for seq in sequence_list:
                seq_name = category + "_" + seq.split(".")[0]
                data = np.load(os.path.join(self.label_path, category, seq), allow_pickle=True)
                if (data['center'].shape[0] < 5):
                    continue
                if "closeup" in seq_name:
                    height, width = (1280, 720)
                else:
                    height, width = (720, 1280)
                visible_mask = check_human_visibility(data['center'], width, height)
                if (visible_mask.sum() < 5):
                    continue
                self.sequence_list.append(seq_name)
                self.visible_mask[seq_name] = visible_mask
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
                depth_path = osp.join(self.images_dir, category_name, "depth", sequence_name, sequence_name + f"_{i:04d}_depth.exr")
                depth_map = read_depth_image(depth_path, 1.0)
                # mask_path = osp.join(metadata["mask"], f"{i:06d}.png")
                # human_mask = read_mask_image(mask_path)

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
            vit_feature = vit_feature[i]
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
        vit_feature_list = np.stack(vit_feature_list, axis=0)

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
            "smpl_params": smpl_params_list,
            "bbx_xys": bbx_xys_list, 
            "vit_feature": vit_feature_list, 
            "kp2d": kp2d_list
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
    bedlam_dataset = BEDLAMDataset(
        common_conf=cfg.data.train.common_config,
        split="train",
        BEDLAM_DIR="/mnt/kostas_home/boaoshi/bedlam_decompress",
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

# python -m data.datasets.bedlam --config default.yaml