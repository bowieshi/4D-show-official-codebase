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
sys.path.append('/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR')

import cv2
import random
import numpy as np
import open3d as o3d
import OpenEXR
import Imath
import pickle

from data.dataset_util import *
from data.base_dataset import BaseDataset
# sys.path.append("/home/boaoshi/vggt")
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
    
    "20241219_5_250_chemicalplant_dollyz_zoom", 
    "20250110_1_250_chemicalplant_vcam", 
    "20250114_4-5_250_chemicalplant_dolly_zoom", 
    "20250123_1_250_chemicalplant_vcamego", 
    "20250218_2-3_250_middleeast_upperbody", 
    "20250206_4-7_250_yakohama_vcamego_approach", 
    "20250211_1_250_ai1105_upperbody", 
    "20250212_1_250_yakohama_upperbody", 

    "20241210_5-10_250_rome_dollyz_zoom", 
    "20241211_5-10_250_rome_orbit_zoom", 
    "20241212_5-10_250_rome_dolly_zoom", 
    "20241213_1_250_rome_tracking", 
    "20241217_1_250_rome_vcam", 
    "20250103_1_250_rome_vcam", 
    "20250113_1_250_rome_vcam", 
    "20250131_1_250_ai1102_vcamego", 
    "20250219_3-4_250_middleeast_vcam_approach"
]

# depth_seq = [
#     "20240806_1_250_ai1101_vcam", 
# 20240808_1_250_ai1105_vcam
# 20240809_1_250_ai1102_vcam                                                                                                                                           
# 20240813_1_250_ai1004_tracking                                                                                                                                       
# 20241001_5-10_250_busstation_orbit_zoom                                                                                                                              
# 20241114_1_4619_hdri                                                                                                                                                 
# 20241204_1_2120_hdri                                                                                                                                                 
# 20241210_5-10_250_rome_dollyz_zoom                                                                                                                                   
# 20241211_5-10_250_rome_orbit_zoom                                                                                                                                    
# 20241212_5-10_250_rome_dolly_zoom                                                                                                                                    
# 20241213_1_250_rome_tracking                                                                                                                                         
# 20241217_1_250_rome_vcam                                                                                                                                             
# 20241219_5_250_chemicalplant_dollyz_zoom                                                                                                                             
# 20250103_1_250_rome_vcam                                                                                                                                             
# 20250110_1_250_chemicalplant_vcam                                                                                                                                    
# 20250113_1_250_rome_vcam                                                                                                                                             
# 20250114_4-5_250_chemicalplant_dolly_zoom                                                                                                                            
# 20250123_1_250_chemicalplant_vcamego                                                                                                                                 
# 20250131_1_250_ai1102_vcamego                                                                                                                                        
# 20250206_4-7_250_yakohama_vcamego_approach                                                                                                                           
# 20250211_1_250_ai1105_upperbody                                                                                                                                      
# 20250212_1_250_yakohama_upperbody                                                                                                                                    
# 20250214_1_250_chemicalplant_upperbody                                                                                                                               
# 20250218_2-3_250_middleeast_upperbody
# ]
test_seq = [
    "20250214_1_250_chemicalplant_upperbody"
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

class BEDLAM2Dataset(BaseDataset):
    def __init__(
        self,
        common_conf,
        split: str = "train",
        BEDLAM2_DIR: str = None,
        BEDLAM2_LABEL: str = None,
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
        self.load_mask = True
        #  common_conf.load_mask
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

        self.images_dir = BEDLAM2_DIR
        self.label_path = BEDLAM2_LABEL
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
            exr_path = os.path.join(self.images_dir, category, "exr_depth")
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
                depth_map = read_exr_depth(exr_path)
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
                    mask_hair_path = os.path.join(self.images_dir, category_name, "exr_layers", "masks", seq_name[-10:], seq_name[-10:] + f"_{view_index:04d}_{human_id:02}_hair.png")
                    mask_body_path = os.path.join(self.images_dir,category_name, "exr_layers", "masks", seq_name[-10:], seq_name[-10:] + f"_{view_index:04d}_{human_id:02}_body.png")
                    mask_clothing_path = os.path.join(self.images_dir, category_name, "exr_layers", "masks", seq_name[-10:], seq_name[-10:] + f"_{view_index:04d}_{human_id:02}_clothing.png")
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
    random.seed(1)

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
    bedlam2_dataset = BEDLAM2Dataset(
        common_conf=cfg.data.train.common_config,
        split="train",
        BEDLAM2_DIR="/vast/projects/lingjie6/egocentric-video-model/boaoshi/train_datasets/bedlam2",
        BEDLAM2_LABEL="/vast/projects/lingjie6/egocentric-video-model/boaoshi/train_datasets/bedlam2_labels", 
        min_num_images=24,
        len_train=100000,
        len_test=10000,
    )
    
    num_workers = 1  # adjust based on your CPU cores
    batch_size = 1    # load one item per worker

    class IndexWrapper:
        def __init__(self, dataset, img_per_seq, aspect_ratio):
            self.dataset = dataset
            self.img = img_per_seq
            self.ar = aspect_ratio

        def __len__(self):
            return len(self.dataset)

        def __getitem__(self, idx):
            return self.dataset[(idx, self.img, self.ar)]
    from torch.utils.data import DataLoader
    loader = DataLoader(IndexWrapper(bedlam2_dataset, 4, 1.0), batch_size=1, shuffle=False)

    import torch
    from densepose.smplx_utils import create_smplx_model, get_smplx_mesh, render_mesh_open3d, save_vis_rgb, save_vis_mask, save_overlay_vis, visualize_full
    smplx_model_folder = '/vast/projects/lingjie6/egocentric-video-model/boaoshi/BEDLAM/data_processing/bedlam_data/body_models/smplx_neutral_head/models_lockedhead/smplx'
    smplx_models = create_smplx_model(smplx_model_folder)
    for batch in loader:
        print("seq_name: ", batch['seq_name'])        
        extrinsic = torch.stack([torch.stack([e.squeeze(0) for e in row], dim=0) for row in batch["extrinsics"]], dim=0)
        extrinsic = torch.cat([extrinsic, torch.tensor([0, 0, 0, 1]).view(1, 1, 1, 4).repeat(extrinsic.shape[0], extrinsic.shape[1], 1, 1)], dim=2)
        # append homogeneous row
        intrinsic = torch.stack([torch.stack([e.squeeze(0) for e in row], dim=0) for row in batch["intrinsics"]], dim=0)

        # smplx_params = batch["smplx_params_world_list"][0][0]
        # gender = batch["gender_list"]
        # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # human_mask_list = batch['human_mask_list'][0][0]
        # batch["images"] = np.stack(batch["images"], axis=0)  # (views, H, W, 3)
        # batch["images"] = batch["images"].transpose(1, 0, 2, 3, 4)  # (views, H, W, 3)
        # rgb_gt = batch["images"][0]
        # for i in range(smplx_params.shape[0]):
        #     verts, faces = get_smplx_mesh(smplx_params[i].unsqueeze(0), gender[i], smplx_models)
        #     rgb, depth = render_mesh_open3d(
        #         verts=verts[0],
        #         faces=faces,
        #         color=None, 
        #         intrinsic=intrinsic[i][0],
        #         extrinsic=extrinsic[i][0],
        #         res=(518, 518),
        #     )
        #     save_vis_rgb(rgb_gt[i].astype(np.uint8), f"output/rgb", f"debug_human{i}.png")
        #     save_vis_rgb(rgb.astype(np.uint8), f"output/smplx_vis", f"rgb{i}.png")
        #     save_vis_mask(human_mask_list[i].detach().cpu().numpy(), f"output/smplx_mask", f"debug_human{i}_mask.png")
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        extrinsic = torch.eye(4).unsqueeze(0).unsqueeze(0).repeat(extrinsic.shape[0], extrinsic.shape[1], 1, 1).detach().cpu().numpy()
        smplx_params = batch["smplx_params_camera_list"][0][0]

        print("len smplx_params: ", len(batch["smplx_params_camera_list"]))
        print("smplx_params shape: ", len(batch["smplx_params_camera_list"][0]))
        human_mask_list = batch['human_mask_list'][0][0]
        batch["images"] = np.stack(batch["images"], axis=0)  # (views, H, W, 3)
        batch["images"] = batch["images"].transpose(1, 0, 2, 3, 4)  # (views, H, W, 3)
        rgb_gt = batch["images"][0]
        # batch["smplx_params_camera_list"] (B, H, S, 184)
        # intrinsic:  torch.Size([S, B, 3, 3])                                                                                                                                                                
        # smplx_params:  torch.Size([4, 184])

        # batch t
        t = 0
        for i in range(smplx_params.shape[0]):
            verts, faces = get_smplx_mesh(smplx_params[i].unsqueeze(0), "neutral", smplx_models)
            rgb, depth = render_mesh_open3d(
                verts=verts[0],
                faces=faces,
                color=None, 
                intrinsic=intrinsic[i][0],
                extrinsic=extrinsic[i][0],
                res=(720, 1280),
            )
            rendered_human_overlay = visualize_full(rgb_gt[i].astype(np.uint8), verts[0], faces, intrinsic[i][0][0][0])
            save_vis_rgb(rendered_human_overlay, f"output/pyrender", f"debug_human{i}.png")
            save_vis_rgb(rgb_gt[i].astype(np.uint8), f"output/rgb", f"debug_human{i}.png")
            save_vis_rgb(rgb.astype(np.uint8), f"output/smplx_vis", f"rgb{i}.png")
            save_vis_mask(human_mask_list[i].detach().cpu().numpy(), f"output/smplx_mask", f"debug_human{i}_mask.png")
            save_overlay_vis(rgb_gt[i], rgb.astype(np.uint8), f"output/overlay", f"overlay_human{i}.png")



        # smplx_params_transformed = transform_smplx(
        #     smplx_params, gender, ext_0, smplx_models
        # )
        cam_points = batch["cam_points"]
        world_points = batch["world_points"]
        os.makedirs("output", exist_ok=True)
        for i in range(len(cam_points)):
            pts = cam_points[i].reshape(-1, 3)
            # save points to ply file
            ply_path = f"output/bedlam2_cam_points_seq{batch['seq_name']}_view{i}.ply"
            trimesh.points.PointCloud(pts).export(ply_path)
            print("Saved cam points to ", ply_path)
        
        for i in range(len(world_points)):
            pts = world_points[i].reshape(-1, 3)
            # transform to homogeneous
            # pts = np.concatenate([pts, np.ones((pts.shape[0], 1))], axis=1)
            # pts_cam = (ext_0 @ pts.T).T[:, :3].squeeze(2)
            ply_path = f"output/bedlam2_world_points_seq{batch['seq_name']}_view{i}.ply"
            trimesh.points.PointCloud(pts).export(ply_path)
            print("Saved world points to ", ply_path)

        # ext_0_reversed (4, 4) -> (4, 1, 4, 4) broadcast to ext shape
        ext_0 = ext_0[None, ...]   # (1,1,4,4)
        ext_0 = np.broadcast_to(ext_0, ext.shape)

        visualize_smplx(ext_0, intrinsic, smplx_params, smplx_models, gender, batch["images"], img_save_path="output/smplx_vis/")
        os.makedirs("output/masks", exist_ok=True)
        for view, mask_list in enumerate(batch['human_mask_list']):
            for i, mask in enumerate(mask_list):
                print("mask: ", mask.shape)
                print("mask shape:", mask.shape, "dtype:", mask.dtype, "min/max:", mask.min().item(), mask.max().item())
                cv2.imwrite(
                    f"output/masks/debug_mask_human_{batch['seq_name']}_{view}_{i}.png", (mask.squeeze(0) * 255).numpy().astype(np.uint8)
                )
        os.makedirs("output/images", exist_ok=True)
        for view, image in enumerate(batch['images']):
            print("image shape:", image.shape, "dtype:", image.dtype, "min/max:", image.min().item(), image.max().item())
            cv2.imwrite(
                f"output/images/debug_image_{batch['seq_name']}_{view}.png", cv2.cvtColor((image.reshape(518, 518, 3).numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            )



# python -m data.datasets.bedlam2 --config default.yaml