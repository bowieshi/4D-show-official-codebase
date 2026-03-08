import sys
sys.path.append('/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR')

import os
import numpy as np
import os.path as osp
import h5py
# from utils.basic import seed_anything
from PIL import Image
from tqdm import tqdm

from data.dataset_util import *
from data.base_dataset import BaseDataset

def xyzqxqyqxqw_to_c2w(xyzqxqyqxqw):
    xyzqxqyqxqw = np.array(xyzqxqyqxqw, dtype=np.float32)
    #NOTE: we need to convert x_y_z coordinate system to z_x_y coordinate system
    z, x, y = xyzqxqyqxqw[:3]
    qz, qx, qy, qw = xyzqxqyqxqw[3:]
    c2w = np.eye(4)
    c2w[:3, :3] = np.array([
        [1 - 2*qy*qy - 2*qz*qz, 2*qx*qy - 2*qz*qw, 2*qx*qz + 2*qy*qw],
        [2*qx*qy + 2*qz*qw, 1 - 2*qx*qx - 2*qz*qz, 2*qy*qz - 2*qx*qw],
        [2*qx*qz - 2*qy*qw, 2*qy*qz + 2*qx*qw, 1 - 2*qx*qx - 2*qy*qy]
    ])
    c2w[:3, 3] = np.array([x, y, z])
    return c2w

class TarTanAirDataset(BaseDataset):
    def __init__(
        self,
        common_conf,
        split: str = "train",
        TartanAir_DIR: str = None,
        min_num_images: int = 20,
        len_train: int = 100000,
        len_test: int = 10000,
        max_distance=240,                    # 80
        **kwargs
    ):
        super().__init__(common_conf=common_conf)
        self.rng = np.random.default_rng()
        self.verbose = common_conf.debug
        self.training = common_conf.training
        self.get_nearby = common_conf.get_nearby
        self.load_depth = common_conf.load_depth
        self.load_mask = True

        self.dataset_label = 'TarTanAir'
        self.max_distance = max_distance
        self.data_root = TartanAir_DIR

        self.sequences = []
        for seq in os.listdir(self.data_root):
            names = os.listdir(os.path.join(self.data_root, seq, seq, 'Easy'))
            seq_ = [(seq, 'Easy', name) for name in names]
            self.sequences.extend(seq_)
            names = os.listdir(os.path.join(self.data_root, seq, seq, 'Hard'))
            seq_ = [(seq, 'Hard', name) for name in names]
            self.sequences.extend(seq_)

        # if seq_num > 0:
        #     self.sequences = self.sequences[:seq_num]

        self.sequences = sorted(self.sequences)

        if self.verbose:
            print(f'[{self.dataset_label}] Sequences of {self.dataset_label} dataset:', self.sequences)

        print(f'[{self.dataset_label}] Found {len(self.sequences)} unique videos in {self.data_root}', flush=True)

        fx = 320.0  # focal length x
        fy = 320.0  # focal length y
        cx = 320.0  # optical center x
        cy = 240.0  # optical center y

        # width = 640
        # height = 480

        self.intrinsics = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)

        self.num_imgs = {}
        for seq in self.sequences:
            rgb_path = os.path.join(self.data_root, seq[0], seq[0], seq[1], seq[2], 'image_left')
            self.num_imgs[seq] = len(os.listdir(rgb_path))

    def __len__(self):
        return len(self.sequences)
                    
    def get_data(self, 
        seq_index: int = None,
        img_per_seq: int = None,
        seq_name: str = None,
        ids: list = None,
        aspect_ratio: float = 1.0
    ) -> dict:
        
        rng = self.rng
        scene = self.sequences[seq_index]
        num_imgs = self.num_imgs[scene]

        if img_per_seq > 20 and rng.random() < self.random_sample_thres:
            should_replace = num_imgs < img_per_seq
            idxs = list(rng.choice(num_imgs, size=img_per_seq, replace=should_replace))
        else:
            idxs = [rng.integers(0, num_imgs)]

            # max_distance = 12 if scene in self.special_scenes else self.max_distance
            max_distance = int(self.max_distance / 8 * img_per_seq)
            start_idx = max(0, idxs[-1] - max_distance)
            end_idx = min(num_imgs-1, start_idx + 2*max_distance)
            start_idx = max(0, end_idx - 2*max_distance)
            valid_indices = np.arange(start_idx, end_idx + 1)

            should_replace = len(valid_indices) < img_per_seq - 1
            idxs.extend(list(rng.choice(valid_indices, img_per_seq-1, replace=should_replace)))

        self.this_views_info = dict(
            scene=scene,
            pairs=idxs,
        )

        cam_path = os.path.join(self.data_root, scene[0], scene[0], scene[1], scene[2], 'pose_left.txt')
        caminfo = np.loadtxt(cam_path)


        images = []
        depths = []
        extrinsics = []
        intrinsics = []
        cam_points = []
        world_points = []
        point_masks = [] 
        
        for idx in idxs:
            impath = os.path.join(self.data_root, scene[0], scene[0], scene[1], scene[2], 'image_left', f'{idx:06d}_left.png')
            depthpath = os.path.join(self.data_root, scene[0], scene[0], scene[1], scene[2], 'depth_left', f'{idx:06d}_left_depth.npy')

            # load camera params
            camera_pose = np.array(xyzqxqyqxqw_to_c2w(caminfo[idx]), dtype=np.float32)

            # load image and depth
            rgb_image = np.array(Image.open(impath))

            depth_map = np.load(depthpath)
            depth_map[depth_map > 80] = 0.0

            original_size = rgb_image.shape[:2]
            target_image_shape = self.get_target_shape(aspect_ratio)
            extri_opencv = camera_pose.copy()
            extri_opencv = np.linalg.inv(extri_opencv)
            intri_opencv = self.intrinsics.astype(np.float32).copy()
            
            (
                rgb_image,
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
                rgb_image,
                depth_map,
                None, 
                extri_opencv,
                intri_opencv,
                original_size,
                target_image_shape,
                None,
                None, 
            )


            images.append(rgb_image)
            depths.append(depth_map)
            extrinsics.append(extri_opencv[:3, :])
            intrinsics.append(intri_opencv)
            cam_points.append(cam_coords_points)
            world_points.append(world_coords_points)
            point_masks.append(point_mask)
        

        batch = {
            "seq_name": self.dataset_label + "_" + f'{scene[0]}_{scene[1]}_{scene[2]}',
            "ids": idxs,
            "frame_num": len(extrinsics),
            "images": images,
            "depths": depths,
            "extrinsics": extrinsics,
            "intrinsics": intrinsics,
            "cam_points": cam_points,
            "world_points": world_points,
            "point_masks": point_masks,
            "original_sizes": original_size,
            "smplx_params_world_list": np.zeros((1, len(extrinsics), 184)),  # (views, num_humans, param_dim)
            "smplx_params_camera_list": np.zeros((1, len(extrinsics), 184)), 
            "human_mask_list": np.zeros((1, len(extrinsics), *target_image_shape)), 
            "full_mask": np.zeros((len(extrinsics), *target_image_shape)), 
            "view_index": np.arange(len(extrinsics)),
        }
        return batch


import argparse
from hydra import initialize, compose
from omegaconf import DictConfig, OmegaConf
if __name__ == "__main__":
    # random.seed(1)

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
    tartanair_dataset = TarTanAirDataset(
        common_conf=cfg.data.train.common_config,
        split="train",
        TartanAir_DIR="/vast/projects/lingjie6/egocentric-video-model/panxkun/Datasets/tartanair",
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
    loader = DataLoader(IndexWrapper(tartanair_dataset, 4, 1.0), batch_size=1, shuffle=False)

    import torch
    import trimesh
    import cv2
    os.makedirs('test_output', exist_ok=True)
    for batch in loader:
            # "seq_name": self.dataset_label + "_" + scene,
            # "ids": idxs,
            # "frame_num": len(extrinsics),
            # "images": images,
            # "depths": depths,
            # "extrinsics": extrinsics,
            # "intrinsics": intrinsics,
            # "cam_points": cam_points,
            # "world_points": world_points,
            # "point_masks": point_masks,
            # "original_sizes": original_size,
            # "view_index": np.arange(len(extrinsics)),
        print("seq_name: ", batch['seq_name'], "ids: ", batch['ids'], "frame_num: ", batch['frame_num'])
        for i in range(batch['frame_num']):
            # save rgb images:
            rgb_image = batch['images'][i][0].numpy().astype(np.uint8)
            print("rgb_image: shape: ", rgb_image.shape, "min: ", rgb_image.min(), "max: ", rgb_image.max())
            cv2.imwrite(f'test_output/{batch["seq_name"]}_{batch["ids"][i]}_rgb.png', cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR))
            # save depth images:
            min_depth = 0
            max_depth = 80
            depth_image = batch['depths'][i][0].numpy()
            depth_vis = np.clip((depth_image - min_depth) / (max_depth - min_depth), 0, 1)
            depth_vis = (depth_vis * 255).astype(np.uint8)
            cv2.imwrite(f'test_output/{batch["seq_name"]}_{batch["ids"][i]}_depth.png', depth_vis)
            # save point masks:
            point_mask = batch['point_masks'][i][0].numpy().astype(np.uint8) * 255
            print("Point mask shape: ", point_mask.shape, "unique values: ", np.unique(point_mask))
            cv2.imwrite(f'test_output/{batch["seq_name"]}_{batch["ids"][i]}_point_mask.png', point_mask)

            # save point clouds:
            cam_points = batch['cam_points'][i].numpy()
            mask = batch['point_masks'][i].numpy()
            valid_points = cam_points[mask]
            if valid_points.shape[0] > 0:
                point_cloud = trimesh.PointCloud(valid_points)
                point_cloud.export(f'test_output/{batch["seq_name"]}_{batch["ids"][i]}_pointcloud.ply')
            # save world points:
            world_points = batch['world_points'][i].numpy()
            valid_points = world_points[mask]
            if valid_points.shape[0] > 0:
                point_cloud = trimesh.PointCloud(valid_points)
                point_cloud.export(f'test_output/{batch["seq_name"]}_{batch["ids"][i]}_world_pointcloud.ply')

# python -m data.datasets.tartanair --config default.yaml