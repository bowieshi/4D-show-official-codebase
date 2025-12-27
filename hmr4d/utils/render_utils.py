import torch
import torch.nn as nn
from pytorch3d.renderer import (
    MeshRenderer, MeshRasterizer, 
    RasterizationSettings, BlendParams,
    PerspectiveCameras,
    TexturesVertex, 
    HardPhongShader,
    PointLights, 
    SoftPhongShader,
)
from pytorch3d.structures import Meshes
from pytorch3d.io import load_objs_as_meshes
from pytorch3d.transforms import Transform3d

import numpy as np
import imageio

class BatchDepthRenderer(nn.Module):
    def __init__(self, image_size=(500, 500), device='cuda'):
        super().__init__()
        self.image_size = image_size
        self.device = device
        self.H, self.W = image_size
        raster_settings = RasterizationSettings(
            image_size=(max(self.H, self.W), max(self.H, self.W)), 
            blur_radius=0.0, 
            faces_per_pixel=1, 
            perspective_correct=True, 
            max_faces_per_bin=10000, 
            bin_size=0
        )
        self.raster_settings = raster_settings
        
    def create_cameras_from_intrinsics_extrinsics(self, R, T, K, image_size):
        """
        Create PyTorch3D cameras from intrinsics and extrinsics
        
        Args:
            R: (B, 3, 3) camera rotation matrices
            T: (B, 3) camera translation vectors
            K: (B, 3, 3) camera intrinsic matrices
            image_size: (height, width) tuple
            
        Returns:
            cameras: PyTorch3D camera object
        """
        batch_size = R.shape[0]
        H, W = image_size
        
        # Convert to PyTorch3D camera format
        # PyTorch3D uses NDC coordinates, so we need to convert from pixel coordinates
        focal_length = torch.stack([K[:, 0, 0], K[:, 1, 1]], dim=-1).mean()  # (B, 2)
        focal_length = torch.mean(focal_length, dim=-1)  # (B,)
        principal_point = torch.stack([K[:, 0, 2], K[:, 1, 2]], dim=-1)  # (B, 2)
        origin_H, origin_W = principal_point[:, 1] * 2, principal_point[:, 0] * 2
        cameras = PerspectiveCameras(
            focal_length=[[focal_length]], 
            image_size=[(max(H, W), max(H, W))], 
            principal_point=[(max(H, W) / 2.0, max(H, W) / 2.0)],
            in_ndc=False,
            R=R, 
            T=T,
            device=self.device
        )

        rasterizer = MeshRasterizer(
            cameras=cameras, 
            raster_settings=self.raster_settings
        )

        renderer = MeshRenderer(
            rasterizer=MeshRasterizer(cameras=cameras, raster_settings=self.raster_settings),
            shader=HardPhongShader(cameras=cameras, device=self.device), 
        )
        
        return cameras, rasterizer, renderer

    def forward(self, verts, faces, R, T, K):
        """
        Render depth maps for batch of meshes and cameras
        
        Args:
            verts: (B, V, 3) tensor of vertex positions
            faces: (F, 3) tensor of face indices (same for all meshes)
            R: (B, 3, 3) camera rotation matrices
            T: (B, 3) camera translation vectors  
            K: (B, 3, 3) camera intrinsic matrices
            
        Returns:
            depth_maps: (B, H, W) tensor of depth values
        """
        batch_size = verts.shape[0]
        
        # Ensure tensors are on correct device
        verts = verts.to(self.device)
        faces = faces.to(self.device)
        R = R.to(self.device)
        T = T.to(self.device)
        K = K.to(self.device)
        
        # Create meshes - expand faces to batch size
        faces_batch = faces.unsqueeze(0).expand(batch_size, -1, -1)
        meshes = Meshes(verts=verts, faces=faces_batch)
        
        # Create cameras
        cameras, rasterizer, renderer = self.create_cameras_from_intrinsics_extrinsics(R, T, K, self.image_size)
        
        # Render depth
        fragments = rasterizer(
            meshes_world=meshes, 
            device=self.device
            # R=self.R, 
            # T=self.t, 
        )
        depth_maps = fragments.zbuf.reshape(batch_size, max(self.H, self.W), max(self.H, self.W))
        
        # Clean up - set background to 0 or nan
        depth_maps = torch.where(
            fragments.pix_to_face[..., 0] < 0, 
            torch.tensor(0.0, device=self.device), 
            depth_maps
        )
        
        depth_maps = torch.flip(depth_maps, dims=[1, 2])  # Flip along height and width dimensions

        return depth_maps


class BatchColorRenderer(nn.Module):
    def __init__(self, image_size=(500, 500), device='cuda'):
        super().__init__()
        self.image_size = image_size
        self.device = device
        self.H, self.W = image_size
        raster_settings = RasterizationSettings(
            image_size=(max(self.H, self.W), max(self.H, self.W)), 
            blur_radius=0.0, 
            faces_per_pixel=1, 
            perspective_correct=True, 
            max_faces_per_bin=10000, 
            bin_size=0
        )

        self.raster_settings = raster_settings
        self.lights = PointLights(device=device, location=[[0.0, 1.0, 4.0]])
        
    def create_cameras_from_intrinsics_extrinsics(self, R, T, K, image_size):
        """
        Create PyTorch3D cameras from intrinsics and extrinsics
        
        Args:
            R: (B, 3, 3) camera rotation matrices
            T: (B, 3) camera translation vectors
            K: (B, 3, 3) camera intrinsic matrices
            image_size: (height, width) tuple
            
        Returns:
            cameras: PyTorch3D camera object
        """
        batch_size = R.shape[0]
        H, W = image_size
        
        # Convert to PyTorch3D camera format
        # PyTorch3D uses NDC coordinates, so we need to convert from pixel coordinates
        focal_length = torch.stack([K[:, 0, 0], K[:, 1, 1]], dim=-1).mean()  # (B, 2)
        focal_length = torch.mean(focal_length, dim=-1)  # (B,)
        principal_point = torch.stack([K[:, 0, 2], K[:, 1, 2]], dim=-1)  # (B, 2)
        origin_H, origin_W = principal_point[:, 1] * 2, principal_point[:, 0] * 2
        cameras = PerspectiveCameras(
            focal_length=[[focal_length]], 
            image_size=[(max(H, W), max(H, W))], 
            principal_point=[(max(H, W) / 2.0, max(H, W) / 2.0)],
            in_ndc=False,
            R=R, 
            T=T,
            device=self.device
        )

        rasterizer = MeshRasterizer(
            cameras=cameras, 
            raster_settings=self.raster_settings
        )

        renderer = MeshRenderer(
            rasterizer=MeshRasterizer(cameras=cameras, raster_settings=self.raster_settings),
            shader=SoftPhongShader(device=self.device, cameras=cameras, lights=self.lights)
        )
        
        return cameras, rasterizer, renderer

    def forward(self, verts, faces, R, T, K):
        """
        Render depth maps for batch of meshes and cameras
        
        Args:
            verts: (B, V, 3) tensor of vertex positions
            faces: (F, 3) tensor of face indices (same for all meshes)
            R: (B, 3, 3) camera rotation matrices
            T: (B, 3) camera translation vectors  
            K: (B, 3, 3) camera intrinsic matrices
            
        Returns:
            depth_maps: (B, H, W) tensor of depth values
        """
        batch_size = verts.shape[0]
        
        # Ensure tensors are on correct device
        verts = verts.to(self.device)
        faces = faces.to(self.device)
        R = R.to(self.device)
        T = T.to(self.device)
        K = K.to(self.device)
        
        # Create meshes - expand faces to batch size
        skin_color = torch.tensor([0.96, 0.87, 0.70]).to(self.device)
        verts_rgb = skin_color.expand(verts.shape[0], verts.shape[1], 3)
        textures = TexturesVertex(verts_features=verts_rgb)
        faces_batch = faces.unsqueeze(0).expand(batch_size, -1, -1)
        meshes = Meshes(verts=verts, faces=faces_batch, textures=textures)
        
        # Create cameras
        cameras, rasterizer, renderer = self.create_cameras_from_intrinsics_extrinsics(R, T, K, self.image_size)
        # Render
        images = renderer(meshes)
        image = images[:, ..., :3].cpu().numpy()
        
        # White background
        alpha = images[:, ..., 3].cpu().numpy()
        white_bg = np.ones_like(image)
        final_image = image * alpha[..., None] + white_bg * (1 - alpha[..., None])
        # FIX: Flip the image vertically and horizontally to correct orientation
        final_image = np.flip(final_image, axis=1)  # Flip along height dimension
        final_image = np.flip(final_image, axis=2)  # Flip along width dimension
        # Save
        final_image_uint8 = (np.clip(final_image, 0, 1) * 255).astype(np.uint8)
        
        return final_image_uint8



def render_depth(vertices, faces, R, T, K_fullimg, image_size):
    # K_fullimg: (F, 3, 3)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vertices = vertices.to(device)
    faces = faces.to(device)
    R = R.to(device)
    T = T.to(device)
    K_fullimg = K_fullimg.to(device)
    renderer = BatchDepthRenderer(image_size=image_size, device=device)
    depth = renderer(vertices, faces, R, T, K_fullimg)
    return depth

def render_color(vertices, faces, R, T, K_fullimg, image_size=(256, 256)):
    # K_fullimg: (F, 3, 3)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vertices = vertices.to(device)
    faces = faces.to(device)
    R = R.to(device)
    T = T.to(device)
    K_fullimg = K_fullimg.to(device)
    renderer = BatchColorRenderer(image_size=image_size, device=device)
    color = renderer(vertices, faces, R, T, K_fullimg)
    return color


# Usage example
def example_usage():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    batch_size = 4
    num_vertices = 6890  # SMPL vertices
    num_faces = 13776    # SMPL faces
    
    # Initialize renderer
    renderer = BatchDepthRenderer(image_size=(256, 256), device=device)
    
    # Create dummy data
    verts = torch.randn(batch_size, num_vertices, 3, device=device)
    faces = torch.randint(0, num_vertices, (num_faces, 3), device=device)
    
    R = torch.eye(3).unsqueeze(0).expand(batch_size, 3, 3)
    T = torch.zeros(batch_size, 3)

    
    # Intrinsics - assuming typical camera
    K = torch.eye(3, device=device).unsqueeze(0).expand(batch_size, 3, 3)
    K[:, 0, 0] = 500.0  # fx
    K[:, 1, 1] = 500.0  # fy  
    K[:, 0, 2] = 128.0  # cx
    K[:, 1, 2] = 128.0  # cy
    
    # Render depth maps
    depth_maps = renderer(verts, faces, R, T, K)
    
    print(f"Depth maps shape: {depth_maps.shape}")  # Should be (4, 256, 256)
    print(f"Depth range: [{depth_maps.min():.3f}, {depth_maps.max():.3f}]")
    
    return depth_maps


if __name__ == "__main__":
    depth_maps = example_usage()