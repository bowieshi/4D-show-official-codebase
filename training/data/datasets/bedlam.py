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
from data.datasets.bedlam2 import BEDLAM2Dataset
sys.path.append("/home/boaoshi/vggt")
# from hmr4d.utils.preproc import Extractor

def padding_human(data, target_len):
    """
    Pad human data to target length with zeros.
    """
    data = np.array(data)
    return data
    cur_len = data.shape[0]
    if cur_len >= target_len:
        return data[:target_len]
    else:
        if data.ndim == 1:
            pad_width = (0, target_len - cur_len)
        elif data.ndim == 2:
            pad_width = ((0, target_len - cur_len), (0, 0))
        elif data.ndim == 3:
            pad_width = ((0, target_len - cur_len), (0, 0), (0, 0))
        else:
            raise ValueError("Unsupported data dimension for padding.")
        padded_data = np.pad(data, pad_width, mode='constant', constant_values=0)
        return padded_data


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
# train_seq = [
#     "20221010_3_1000_batch01hand", 
#     "20221010_3-10_500_batch01hand_zoom_suburb_d",
#     # "20221011_1_250_batch01hand_closeup_suburb_a", 
#     # "20221011_1_250_batch01hand_closeup_suburb_b", 
#     # "20221011_1_250_batch01hand_closeup_suburb_c", 
#     # "20221011_1_250_batch01hand_closeup_suburb_d", 
#     # "20221012_1_500_batch01hand_closeup_highSchoolGym", 
#     "20221012_3-10_500_batch01hand_zoom_highSchoolGym", 
#     "20221013_3-10_500_batch01hand_static_highSchoolGym", 
#     "20221013_3_250_batch01hand_static_bigOffice", 
#     "20221013_3_250_batch01hand_orbit_bigOffice", 
#     "20221014_3_250_batch01hand_orbit_archVizUI3_time15", 
#     "20221015_3_250_batch01hand_orbit_archVizUI3_time19", 
#     "20221015_3_250_batch01hand_orbit_archVizUI3_time12", 
#     "20221015_3_250_batch01hand_orbit_archVizUI3_time10", 
#     "20221017_3_1000_batch01hand", 
#     "20221018_1_250_batch01hand_zoom_suburb_b", 
#     "20221018_3-8_250_batch01hand", 
#     "20221018_3_250_batch01hand_orbit_archVizUI3_time15", 
#     "20221018_3-8_250_batch01hand_pitchUp52_stadium", 
#     "20221018_3-8_250_batch01hand_pitchDown52_stadium", 
#     "20221019_3_250_highbmihand", 
#     # "20221019_1_250_highbmihand_closeup_suburb_b", 
#     "20221019_3-8_250_highbmihand_orbit_stadium", 
#     "20221019_3-8_1000_highbmihand_static_suburb_d", 
#     "20221020_3-8_250_highbmihand_zoom_highSchoolGym_a", 
#     "20221022_3_250_batch01handhair_static_bigOffice", 
#     "20221024_10_100_batch01handhair_zoom_suburb_d", 
# ]
train_seq = [
    # hdri
    # "20221010_3_1000_batch01hand", 
    # real depth
    "20221010_3-10_500_batch01hand_zoom_suburb_d",
    "20221011_1_250_batch01hand_closeup_suburb_a", 
    "20221011_1_250_batch01hand_closeup_suburb_b",
    "20221011_1_250_batch01hand_closeup_suburb_c",
    "20221011_1_250_batch01hand_closeup_suburb_d", 
    "20221012_1_500_batch01hand_closeup_highSchoolGym", 
    "20221012_3-10_500_batch01hand_zoom_highSchoolGym", 
    "20221013_3_250_batch01hand_orbit_bigOffice", 
    "20221013_3_250_batch01hand_static_bigOffice", 
    "20221013_3-10_500_batch01hand_static_highSchoolGym", 
    "20221014_3_250_batch01hand_orbit_archVizUI3_time15", 
    "20221015_3_250_batch01hand_orbit_archVizUI3_time10", 
    "20221015_3_250_batch01hand_orbit_archVizUI3_time12", 
    "20221015_3_250_batch01hand_orbit_archVizUI3_time19", 
    "20221018_1_250_batch01hand_zoom_suburb_b", 
    "20221018_3_250_batch01hand_orbit_archVizUI3_time15", 
    "20221018_3-8_250_batch01hand_pitchDown52_stadium", 
    "20221018_3-8_250_batch01hand_pitchUp52_stadium", 
    "20221019_1_250_highbmihand_closeup_suburb_b", 
    "20221019_1_250_highbmihand_closeup_suburb_c", 
    "20221019_3-8_250_highbmihand_orbit_stadium", 
    "20221019_3-8_1000_highbmihand_static_suburb_d", 
    "20221020_3-8_250_highbmihand_zoom_highSchoolGym_a", 
    "20221022_3_250_batch01handhair_static_bigOffice", 
    "20221024_3-10_100_batch01handhair_static_highSchoolGym", 
    "20221024_10_100_batch01handhair_zoom_suburb_d"
]
test_seq = [
    # "20221019_1_250_highbmihand_closeup_suburb_c", 
    "20221024_3-10_100_batch01handhair_static_highSchoolGym"
]

def read_mask_image(mask_path):
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Failed to read mask from {mask_path}")
    mask = (mask > 127).astype(np.uint8)
    return mask

def read_rgb_image(image_path):
    color_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if color_bgr is None:
        raise ValueError(f"Failed to read image from {image_path}")
    color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB) # if RGB images are used
    return color_rgb

def read_depth_image(depth_path):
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

class BEDLAMDataset(BaseDataset):
    def __init__(
        self,
        common_conf,
        split: str = "train",
        BEDLAM_DIR: str = None,
        BEDLAM_LABEL: str = None,
        min_num_images: int = 20,
        len_train: int = 100000,
        len_test: int = 10000,
    ):
        """
        Initialize the BEDLAMDataset.

        Args:
            common_conf: Configuration object with common settings.
            split (str): Dataset split, either 'train' or 'test'.
            BEDLAM_DIR (str): Directory path to BEDLAM data.
            BEDLAM_LABEL (str): Directory path to BEDLAM labels.
            min_num_images (int): Minimum number of images per sequence.
            len_train (int): Length of the training dataset.
            len_test (int): Length of the test dataset.
        Raises:
            ValueError: If BEDLAM_DIR or BEDLAM_LABEL is not specified.
        """
        super().__init__(common_conf=common_conf)

        self.debug = common_conf.debug
        self.training = common_conf.training
        self.get_nearby = common_conf.get_nearby
        self.load_depth = common_conf.load_depth
        self.load_mask = True
        #  common_conf.load_mask
        self.inside_random = common_conf.inside_random
        self.allow_duplicate_img = common_conf.allow_duplicate_img

        self.split = split
        if split == "train":
            self.category_list = train_seq
        elif split == "test":
            self.category_list = test_seq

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

        logging.info(f"BEDLAM_DIR is {BEDLAM_DIR}")

        self.BEDLAM_DIR = BEDLAM_DIR

        self.images_dir = BEDLAM_DIR
        self.label_path = BEDLAM_LABEL
        self.category_list = os.listdir(self.label_path)
        self.imgnames = {}
        self.scales = {}
        self.centers = {}
        self.poses_world = {}
        self.poses_cam = {}
        self.betas = {}
        self.cam_ints = {}
        self.gtkps2d = {}
        self.gtkps3d = {}
        self.lengths = {}
        self.cam_exts = {}
        self.trans_world = {}
        self.trans_cam = {}
        self.genders = {}
        self.sequence_list = []
        self.human_id = {}
        self.human_number = {}

        # ['imgname', 'center', 'scale', 'pose_cam', 'pose_world', 'shape', 'trans_cam', 'trans_world', 'gtkps', 'cam_int', 'cam_ext', 'gender', 'lh_c', 'rh_c', 'lh_s', 'rh_s', 'proj_verts', 'hand_det_conf']
        
        for category in self.category_list:
            if category not in self.split_name_list:
                continue
            exr_path = os.path.join(self.images_dir, category, "depth")
            if not os.path.exists(exr_path):
                continue
            print(category)
            seq_list = os.listdir(os.path.join(self.label_path, category))
            for seq in seq_list:
                seq_name = category + "_" + seq[:10]
                data = np.load(os.path.join(self.label_path, category, seq), allow_pickle=True)
                
                human_info = data['human_info']
                if len(human_info) == 0:
                    continue
                    
                if self.sequence_list.count(seq_name) == 0:
                    self.sequence_list.append(seq_name)
                    self.imgnames[seq_name] = data['imgname']
                    self.cam_ints[seq_name] = data['cam_int']
                    self.cam_exts[seq_name] = data['cam_ext']
                    self.lengths[seq_name] = self.cam_ints[seq_name].shape[0]
                
                if self.human_id.get(seq_name) is None:
                    self.human_id[seq_name] = []
                
                self.genders[seq_name] = []
                self.betas[seq_name] = []
                self.poses_cam[seq_name] = []
                self.poses_world[seq_name] = []
                self.trans_cam[seq_name] = []
                self.trans_world[seq_name] = []
                self.gtkps3d[seq_name] = []
                self.gtkps2d[seq_name] = []
                self.centers[seq_name] = []
                self.scales[seq_name] = []

                self.human_number[seq_name] = data['human_number']
                
                for human_dict in human_info:
                    human_id = human_dict['human_id']
                    self.human_id[seq_name].append(human_id)
                    self.genders[seq_name].append(human_dict["genders"])

                    self.betas[seq_name].append(padding_human(np.array(human_dict["betas"]).astype(np.float32), self.lengths[seq_name]))
                    self.poses_cam[seq_name].append(padding_human(np.array(human_dict['poses_cam']).astype(np.float32), self.lengths[seq_name]))
                    self.poses_world[seq_name].append(padding_human(np.array(human_dict["poses_world"]).astype(np.float32), self.lengths[seq_name]))
                    self.trans_cam[seq_name].append(padding_human(human_dict["trans_cam"], self.lengths[seq_name]))
                    self.trans_world[seq_name].append(padding_human(human_dict["trans_world"], self.lengths[seq_name]))
                    # self.gtkps3d[seq_name].append(padding_human(np.array(human_dict["gtkps3d"])[:,:NUM_JOINTS], self.lengths[seq_name]))
                    # self.gtkps2d[seq_name].append(padding_human(np.array(human_dict["gtkps2d"])[:,:NUM_JOINTS], self.lengths[seq_name]))
                    self.centers[seq_name].append(padding_human(human_dict["centers"], self.lengths[seq_name]))
                    self.scales[seq_name].append(padding_human(human_dict["scales"], self.lengths[seq_name]))

            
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
            seq_len = img_per_seq
            seq_len = min(seq_len, self.lengths[seq_name])
            start_idx = np.random.randint(0, self.lengths[seq_name] - seq_len + 1)
            ids = np.arange(start_idx, start_idx + seq_len)

        target_image_shape = self.get_target_shape(aspect_ratio)

        images = []
        depths = []
        cam_points = []
        world_points = []
        point_masks = []
        extrinsics = []
        intrinsics = []
        original_sizes = []
        full_mask_list = []
        smplx_params_camera_dict = {}
        smplx_params_world_dict = {}
        human_mask_dict = {}
        # bbx_xys_list = []
        # kp2d_list = []
        category_name, sequence_name = seq_name[:-11], seq_name[-10:]
        for i in ids:
            view_index = i * 5
            color_image_path = osp.join(self.images_dir, category_name, "png", sequence_name, sequence_name + f"_{view_index:04d}.png")
            image = read_rgb_image(color_image_path)
            
            exr_path = osp.join(self.images_dir, category_name, "exr_depth", sequence_name, sequence_name + f"_{view_index:04d}.exr")
            if self.load_depth and os.path.exists(exr_path):
                depth_map = read_depth_image(exr_path)
                if depth_map.shape != image.shape[:2]:
                    depth_map = np.rot90(depth_map, k=-1)

                depth_map = threshold_depth_map(
                    depth_map, min_percentile=-1, max_percentile=98
                )
                if depth_map.shape != image.shape[:2]:
                    # reshape depth map to match image size
                    depth_map = cv2.resize(depth_map, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
                point_mask = (depth_map > 0) & (depth_map < 20.0)
            else:
                depth_map = np.zeros_like(image[:, :, 0], dtype=np.float32)
                point_mask = np.zeros_like(image[:, :, 0], dtype=bool)
            
            mask_list = []
            mask_test_list = []
            idx = 0
            for human_id in range(self.human_number[seq_name]):

                if self.load_mask:
                    mask_hair_path = os.path.join(self.images_dir, category_name, "masks", seq_name[-10:], seq_name[-10:] + f"_{view_index:04d}_{human_id:02}_hair.png")
                    mask_body_path = os.path.join(self.images_dir,category_name, "masks", seq_name[-10:], seq_name[-10:] + f"_{view_index:04d}_{human_id:02}_body.png")
                    mask_clothing_path = os.path.join(self.images_dir, category_name, "masks", seq_name[-10:], seq_name[-10:] + f"_{view_index:04d}_{human_id:02}_clothing.png")
                    mask_hair, mask_body, mask_clothing = None, None, None
                    if os.path.exists(mask_hair_path):
                        mask_hair = read_mask_image(mask_hair_path)
                        if mask_hair.shape != image.shape[:2]:
                            mask_hair = np.rot90(mask_hair, k=-1)
                    else:
                        mask_hair = np.zeros(image.shape[:2], dtype=np.uint8)
                    if os.path.exists(mask_body_path):
                        mask_body = read_mask_image(mask_body_path)
                        if mask_body.shape != image.shape[:2]:
                            mask_body = np.rot90(mask_body, k=-1)
                    else:
                        mask_body = np.zeros(image.shape[:2], dtype=np.uint8)
                    if os.path.exists(mask_clothing_path):
                        mask_clothing = read_mask_image(mask_clothing_path)
                        if mask_clothing.shape != image.shape[:2]:
                            mask_clothing = np.rot90(mask_clothing, k=-1)
                    else:
                        mask_clothing = np.zeros(image.shape[:2], dtype=np.uint8)
                    mask_human = np.clip(mask_hair + mask_body + mask_clothing, 0, 1)
                
                if human_id in self.human_id[seq_name]:
                    smplx_params_each_world = np.concatenate([self.poses_world[seq_name][idx][i], self.trans_world[seq_name][idx][i], self.betas[seq_name][idx][i]], axis=0)
                    smplx_params_each_camera = np.concatenate([self.poses_cam[seq_name][idx][i], self.trans_cam[seq_name][idx][i], self.betas[seq_name][idx][i]], axis=0)

                    if smplx_params_world_dict.get(idx) is None:
                        smplx_params_world_dict[idx] = []
                        smplx_params_camera_dict[idx] = []
                        human_mask_dict[idx] = []
                    
                    smplx_params_world_dict[idx].append(smplx_params_each_world)
                    smplx_params_camera_dict[idx].append(smplx_params_each_camera)
                    mask_list.append(mask_human)
                    idx += 1
                else:
                    mask_test_list.append(mask_human)
            mask_list = mask_list + mask_test_list
            original_size = np.array(image.shape[:2])
            
            extri_opencv = np.array(self.cam_exts[seq_name][i][:3, :])
            intri_opencv = np.array(self.cam_ints[seq_name][i])
            # bbx_xys = np.concatenate([self.centers[seq_name][i], np.array([self.scales[seq_name][i]])], axis=0)
            # kp2d = self.keypoints[seq_name][i][openpose2coco_mapping]
            (
                image,
                depth_map,
                mask_list, 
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
                mask_list,
                extri_opencv,
                intri_opencv,
                original_size,
                target_image_shape,
                None,
                None, 
                filepath=osp.join(self.images_dir, category_name, "png", sequence_name),
            )
            for idx, human_id in enumerate(self.human_id[seq_name]):
                human_mask_dict[idx].append(mask_list[idx])

            images.append(image)
            depths.append(depth_map)
            extrinsics.append(extri_opencv)
            intrinsics.append(intri_opencv)
            cam_points.append(cam_coords_points)
            world_points.append(world_coords_points)
            point_masks.append(point_mask)
            original_sizes.append(original_size)
            full_mask = np.zeros_like(mask_list[0], dtype=np.uint8)
            for idx in range(len(mask_list)):
                full_mask = np.clip(full_mask + mask_list[idx], 0, 1)
            full_mask_list.append(full_mask)

        set_name = "bedlam"

        # for i in range(len(images)):
        #     os.makedirs("output/images", exist_ok=True)
        #     cv2.imwrite("output/images/debug_images_{}.png".format(i), images[i][:, :, ::-1] * 255)

        # for i in range(len(depths)):
        #     os.makedirs("output/depth", exist_ok=True)
        #     cv2.imwrite("output/depth/debug_depth_{}.png".format(i), depths[i] / np.max(depths[i]) * 255)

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
            "smplx_params_world_list": np.array(list(smplx_params_world_dict.values())), # (views, num_humans, param_dim)
            "smplx_params_camera_list": np.array(list(smplx_params_camera_dict.values())), 
            "human_mask_list": np.array(list(human_mask_dict.values())), 
            "full_mask": full_mask_list, 
            "view_index": np.arange(len(extrinsics)),
            # "bbx_xys": bbx_xys_list, 
            # "kp2d": kp2d_list
        }
        # print("smplx_params_world_list: ", batch["smplx_params_world_list"].shape)
        # print("smplx_params_camera_list: ", batch["smplx_params_camera_list"].shape)
        # print("human_mask_list: ", batch["human_mask_list"].shape)
        # print("full_mask_list: ", np.array(batch["full_mask"]).shape)
        # smplx_params_world_list:  (2, 4, 184)
        # smplx_params_camera_list:  (2, 4, 184)
        # human_mask_list:  (2, 4, 518, 518)
        # full_mask_list:  (4, 518, 518)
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
        BEDLAM_DIR="/vast/projects/lingjie6/egocentric-video-model/boaoshi/train_datasets/bedlam2",
        BEDLAM_LABEL="/vast/projects/lingjie6/egocentric-video-model/boaoshi/train_datasets/bedlam2_labels",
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