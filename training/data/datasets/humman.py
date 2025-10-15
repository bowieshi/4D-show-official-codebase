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

import cv2
import random
import numpy as np
import open3d as o3d


from data.dataset_util import *
from data.base_dataset import BaseDataset

def read_rgb_video(video_path):
    cap = cv2.VideoCapture(video_path)
    color_rgb_list = []
    while cap.isOpened():
        success, color_bgr = cap.read()
        if not success:
            break
        color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB) # if RGB images are used
        color_rgb_list.append(color_rgb)
    cap.release()
    return color_rgb_list

def read_rgb_image(image_path):
    color_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if color_bgr is None:
        raise ValueError(f"Failed to read image from {image_path}")
    color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB) # if RGB images are used
    return color_rgb

def read_depth_video(depth_path):
    png_fn_list = sorted(glob.glob(osp.join(depth_path, "*.png")))
    depth_list = []
    for png_fn in png_fn_list:
        depth_image = cv2.imread(png_fn, cv2.IMREAD_UNCHANGED)
        depth_list.append(depth_image)
    return depth_list

def read_depth_image(depth_path, depth_scale):
    depth_image = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    if depth_image is None:
        raise ValueError(f"Failed to read depth image from {depth_path}")
    if len(depth_image.shape) == 3:
        depth_image = cv2.cvtColor(depth_image, cv2.COLOR_BGR2GRAY)
    depth_image = depth_image.astype(np.float32) / depth_scale
    return depth_image

def read_mask_video(mask_path):
    png_fn_list = sorted(glob.glob(osp.join(mask_path, "*.png")))
    mask_list = []
    for png_fn in png_fn_list:
        mask_image = cv2.imread(png_fn, cv2.IMREAD_GRAYSCALE)
        mask_list.append(mask_image)
    return mask_list

def read_mask_image(mask_path):
    mask_image = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask_image is None:
        raise ValueError(f"Failed to read mask image from {mask_path}")
    return mask_image

def read_smpl_data(smpl_path):
    # {
    #     'betas': np.array of shape (n, 10),
    #     'body_pose': np.array of shape (n, 69),
    #     'global_orient': np.array of shape (n, 3),
    #     'transl': np.array of shape (n, 3)
    # }
    smpl_params = np.load(smpl_path)
    global_orient = smpl_params['global_orient']
    body_pose = smpl_params['body_pose']
    betas = smpl_params['betas']
    transl = smpl_params['transl']
    smpl_data = {
        'global_orient': global_orient,
        'body_pose': body_pose,
        'betas': betas,
        'transl': transl
    }
    return smpl_data


class HummanDataset(BaseDataset):
    def __init__(
        self,
        common_conf,
        split: str = "train",
        Humman_DIR: str = "/mnt/kostas_home/boaoshi/humman_release_v1.0_point",
        Humman_ANNOTATION_DIR: str = None,
        min_num_images: int = 24,
        len_train: int = 100000,
        len_test: int = 10000,
    ):
        """
        Initialize the HummanDataset.

        Args:
            common_conf: Configuration object with common settings.
            split (str): Dataset split, either 'train' or 'test'.
            CO3D_DIR (str): Directory path to CO3D data.
            CO3D_ANNOTATION_DIR (str): Directory path to CO3D annotations.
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

        if Humman_DIR is None:
            raise ValueError("Humman_DIR must be specified.")

        if split == "train":
            split_name_list = ["train"]
            self.len_train = len_train
        elif split == "test":
            split_name_list = ["test"]
            self.len_train = len_test
        else:
            raise ValueError(f"Invalid split: {split}")

        self.invalid_sequence = [] # set any invalid sequence names here


        self.category_map = {}
        self.data_store = {}
        self.seqlen = None
        self.min_num_images = min_num_images

        logging.info(f"Humman is {Humman_DIR}")

        self.Humman_DIR = Humman_DIR
        self.Humman_ANNOTATION_DIR = Humman_ANNOTATION_DIR
# openxlab dataset download --dataset-repo OpenXDLab/HuMMan --source-path /humman_release_v1.0_point/point_cameras.7z --target-path ./humman_release_v1.0_point/
        total_frame_num = 0
        # color_path = osp.join(self.Humman_DIR, "color")
        # depth_path = osp.join(self.Humman_DIR, "depth")
        # mask_path = osp.join(self.Humman_DIR, "mask")
        # smpl_path = osp.join(self.Humman_DIR, "smpl")
        # camera_path = osp.join(self.Humman_DIR, "camera")

        seq_names = os.listdir(osp.join(self.Humman_DIR, "sequences"))
        seq_names.sort()

        # humman_release_v1.0_point/sequences/p000438_a000040/kinect_color/kinect_000
        for seq_name in seq_names:
            camera_path = osp.join(self.Humman_DIR, "sequences", seq_name, "cameras.json")
            with open(camera_path, 'r') as f:
                camera_data = json.load(f)
            for kinect_id in range(10):
                kinect_dir = f"kinect_{kinect_id:03d}"
                seq_data = {}
                seq_data["color"] = osp.join(self.Humman_DIR, "sequences", seq_name, "kinect_color", kinect_dir)
                seq_data["depth"] = osp.join(self.Humman_DIR, "sequences", seq_name, "kinect_depth", kinect_dir)
                seq_data["mask"] = osp.join(self.Humman_DIR, "sequences", seq_name, "kinect_mask", kinect_dir)
                seq_data["smpl"] = osp.join(self.Humman_DIR, "sequences", seq_name, "smpl_params.npz")
                seq_data["camera_color"] = camera_data["kinect_color_" + f"{kinect_id:03d}"]
                seq_data["camera_depth"] = camera_data["kinect_depth_" + f"{kinect_id:03d}"]
                seq_data["intri"] = np.array(seq_data["camera_color"]["K"])
                R, t = np.array(seq_data["camera_color"]["R"]), np.array(seq_data["camera_color"]["T"])
                seq_data["extri"] = np.eye(4)
                seq_data["extri"][:3, :3] = R
                seq_data["extri"][:3, 3] = t

                frame_count = len(glob(osp.join(seq_data["color"], "*.jpg")))
                if frame_count < min_num_images:
                    continue
                if seq_name in self.invalid_sequence:
                    continue
                total_frame_num += frame_count
                self.data_store[seq_name] = seq_data
                print("video_fn: ", seq_name + "_" + f"{kinect_id:03d}", " frame_count: ", frame_count)

        self.sequence_list = list(self.data_store.keys())
        self.sequence_list_len = len(self.sequence_list)
        self.total_frame_num = total_frame_num

        status = "Training" if self.training else "Testing"
        print(f"{status}: Humman Data size: {self.sequence_list_len}")
        logging.info(f"{status}: Humman Data size: {self.sequence_list_len}")
        logging.info(f"{status}: Humman Data dataset length: {len(self)}")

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
            seq_index = random.randint(0, self.sequence_list_len - 1)
            
        if seq_name is None:
            seq_name = self.sequence_list[seq_index]

        metadata = self.data_store[seq_name]

        if ids is None:
            ids = np.random.choice(
                len(metadata), img_per_seq, replace=self.allow_duplicate_img
            )

        target_image_shape = self.get_target_shape(aspect_ratio)

        images = []
        depths = []
        cam_points = []
        world_points = []
        point_masks = []
        extrinsics = []
        intrinsics = []
        image_paths = []
        original_sizes = []


        for i in ids:
            image_path = osp.join(metadata["color"], f"{i+1:06d}.jpg")
            image = read_rgb_image(image_path)

            if self.load_depth:
                depth_path = osp.join(metadata["depth"], f"{i:06d}.png")
                print(metadata["depth"])
                depth_map = read_depth_image(depth_path, 1.0)
                mask_path = osp.join(metadata["mask"], f"{i:06d}.png")
                human_mask = read_mask_image(mask_path)
                smpl_path = metadata["smpl"]
                smpl_data = read_smpl_data(smpl_path)
                # mvs_mask_path = image_path.replace(
                #     "/images", "/depth_masks"
                # ).replace(".jpg", ".png")
                # mvs_mask = cv2.imread(mvs_mask_path, cv2.IMREAD_GRAYSCALE) > 128
                # depth_map[~mvs_mask] = 0

                depth_map = threshold_depth_map(
                    depth_map, min_percentile=-1, max_percentile=98
                )
                if depth_map.shape != image.shape[:2]:
                    # reshape depth map to match image size
                    depth_map = cv2.resize(depth_map, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
            else:
                depth_map = None

            original_size = np.array(image.shape[:2])
            extri_opencv = np.array(metadata["extri"])
            intri_opencv = np.array(metadata["intri"])
            print("original_size: ", original_size)
            print("target_image_shape: ", target_image_shape)
            print("extri_opencv: ", extri_opencv)
            print("intri_opencv: ", intri_opencv)
            (
                image,
                depth_map,
                extri_opencv,
                intri_opencv,
                world_coords_points,
                cam_coords_points,
                point_mask,
                _,
            ) = self.process_one_image(
                image,
                depth_map,
                extri_opencv,
                intri_opencv,
                original_size,
                target_image_shape,
                filepath=metadata["color"],
            )

            images.append(image)
            depths.append(depth_map)
            extrinsics.append(extri_opencv)
            intrinsics.append(intri_opencv)
            cam_points.append(cam_coords_points)
            world_points.append(world_coords_points)
            point_masks.append(point_mask)
            image_paths.append(image_path)
            original_sizes.append(original_size)

        set_name = "humman"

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
        }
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
    humman_dataset = HummanDataset(
        common_conf=cfg.data.train.common_config,
        split="train",
        Humman_DIR="/mnt/kostas_home/boaoshi/humman_release_v1.0_point",
        min_num_images=24,
        len_train=100000,
        len_test=10000,
    )
    batch = humman_dataset.get_data(seq_index=0, img_per_seq=4)
    pcl = batch["cam_points"][0].reshape(-1, 3)
    print(pcl.shape)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pcl)
    o3d.io.write_point_cloud("output.ply", pcd)
    print("✅ Saved point cloud to output.ply")

# python -m data.datasets.humman --config default.yaml