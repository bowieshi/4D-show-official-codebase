import sys
sys.path.append('/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR')

import os
import numpy as np
import os.path as osp
from PIL import Image
import json
import random
from tqdm import tqdm
from data.dataset_util import *
from data.base_dataset import BaseDataset

class ScannetDataset(BaseDataset):
    def __init__(
        self,
        common_conf,
        split: str = "train",
        Scannet_DIR: str = None,
        min_num_images: int = 20,
        len_train: int = 100000,
        len_test: int = 10000,
        max_distance=240,                    # 80
        **kwargs
    ):

        super().__init__(common_conf=common_conf)

        self.debug = common_conf.debug
        self.training = common_conf.training
        self.get_nearby = common_conf.get_nearby
        self.load_depth = common_conf.load_depth
        self.load_mask = True

        self.rng = np.random.default_rng()
        
        assert Scannet_DIR is not None
        
        self.split = split
        self.dataset_label = 'ScanNet'
        self.data_root = Scannet_DIR
        self.max_distance = max_distance

        self.sequences = os.listdir(self.data_root)
        if self.split == 'train':
            # self.sequences = [seq for seq in self.sequences if int(seq.split('_')[0][5:]) <= 660]
            self.sequences = [seq for seq in self.sequences if int(seq.split('_')[0][5:]) <= 660]
        else:
            self.sequences = [seq for seq in self.sequences if int(seq.split('_')[0][5:]) > 660]

        if self.debug:
            print(f'[{self.dataset_label}] Sequences of {self.dataset_label} dataset:', self.sequences)

        print(f'[{self.dataset_label}] Found %d unique videos in %s' % (len(self.sequences), self.data_root), flush=True)

        with open(f'{self.data_root}/../scannet_invalid_list.json') as f:
            self.invalid_list = json.load(f)

        if not os.path.exists(f'data/dataset_cache/scannetmv_{self.split}_cache.npy'):
            self.num_imgs = {}
            for seq in tqdm(self.sequences):
                rgb_path = os.path.join(self.data_root, seq, 'color')
                self.num_imgs[seq] = len(os.listdir(rgb_path))
            os.makedirs('data/dataset_cache', exist_ok=True)
            np.save(f'data/dataset_cache/scannetmv_{self.split}_cache', self.num_imgs)
        else:
            self.num_imgs = np.load(f'data/dataset_cache/scannetmv_{self.split}_cache.npy', allow_pickle=True).item()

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
        valid_idxs = [i for i in range(num_imgs) if i not in self.invalid_list[scene]]
        num_imgs = len(valid_idxs)

        if img_per_seq > 16 and rng.random() < self.random_sample_thres:
            all_keys = valid_idxs
            should_replace = len(all_keys) < img_per_seq
            idxs = list(rng.choice(all_keys, size=img_per_seq, replace=should_replace))
        else:
            idxs = [rng.integers(0, num_imgs)]

            max_distance = int(self.max_distance / 8 * img_per_seq)
            start_idx = max(0, idxs[-1] - max_distance)
            end_idx = min(num_imgs-1, start_idx + 2*max_distance)
            start_idx = max(0, end_idx - 2*max_distance)
            valid_indices = np.arange(start_idx, end_idx + 1)

            if rng.random() < 0.5:
                should_replace = len(valid_indices) < img_per_seq - 1
                idxs.extend(list(rng.choice(valid_indices, img_per_seq-1, replace=should_replace)))
                idxs = [valid_idxs[i] for i in idxs]
            else:
                ref_frame_val = idxs[0]
                num_additional_to_select = img_per_seq - 1
                additional_selected_values = []
                pool_for_others_values = [val for val in valid_indices]
                pool_for_others_values.sort() 

                should_replace_for_others = len(pool_for_others_values) < num_additional_to_select

                if not pool_for_others_values: 
                    if should_replace_for_others:
                        additional_selected_values = [ref_frame_val] * num_additional_to_select
                else:
                    if not should_replace_for_others and len(pool_for_others_values) >= num_additional_to_select:
                        strata = np.array_split(pool_for_others_values, num_additional_to_select+1)
                        for stratum in strata:
                            if len(stratum) > 0 and ref_frame_val not in stratum: 
                                additional_selected_values.append(rng.choice(stratum))
                    else:
                        additional_selected_values = list(rng.choice(
                            pool_for_others_values,
                            num_additional_to_select,
                            replace=(should_replace_for_others or (len(pool_for_others_values) < num_additional_to_select))
                        ))

                idxs = [ref_frame_val, *additional_selected_values]
                idxs = [valid_idxs[idx] for idx in idxs]


        self.this_views_info = dict(
            scene=scene,
            idxs=idxs,
        )

        base_path = os.path.join(self.data_root, scene)
        intrinsic_path = osp.join(base_path, 'intrinsic/intrinsic_depth.txt')
        with open(intrinsic_path, 'r') as f:
            intrinsic_text = f.read()
        intrinsic = np.array([float(x) for x in intrinsic_text.split()]).astype(np.float32).reshape(4, 4)[:3, :3]
        
        images = []
        depths = []
        extrinsics = []
        intrinsics = []
        cam_points = []
        world_points = []
        point_masks = [] 

        for idx in idxs:
            impath = os.path.join(base_path, 'color', f'{idx}.jpg')
            disppath = os.path.join(base_path, 'depth', f'{idx}.png')
            annotation = os.path.join(base_path, 'pose', f'{idx}.txt')

            # load camera params
            with open(annotation, 'r') as f:
                camera_pose_text = f.read()
            camera_pose = np.array([float(x) for x in camera_pose_text.split()]).astype(np.float32).reshape(4, 4)
            assert np.isfinite(camera_pose).all(), 'Infinite in camera pose for view'
            assert ~np.isnan(camera_pose).any(), 'NaN in camera pose for view'

            rgb_image = np.array(Image.open(impath).resize((640, 480))).astype(np.uint8)

            depth_map = np.array(Image.open(disppath)).astype(np.float32) / 1000.
            original_size = rgb_image.shape[:2]
            target_image_shape = self.get_target_shape(aspect_ratio)
            extri_opencv = camera_pose.copy()
            extri_opencv = np.linalg.inv(extri_opencv)
            intri_opencv = intrinsic.copy()
            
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
            "seq_name": self.dataset_label + "_" + scene,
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
        # extrinsics:  (10, 4, 4)
        # intrinsics:  (10, 3, 3)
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
    scannet_dataset = ScannetDataset(
        common_conf=cfg.data.train.common_config,
        split="train",
        Scannet_DIR="/vast/projects/lingjie6/egocentric-video-model/panxkun/Datasets/ScanNet/scans",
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
    loader = DataLoader(IndexWrapper(scannet_dataset, 4, 1.0), batch_size=1, shuffle=False)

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
            max_depth = 10
            depth_image = batch['depths'][i][0].numpy()
            print("Depth image shape: ", depth_image.shape, "min: ", depth_image.min(), "max: ", depth_image.max())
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

        



# python -m data.datasets.scannet --config default.yaml