import numpy as np
import torch

def rot6d_to_axis_angle(rot6d):
    """
    rot6d: (..., 6) numpy array
    returns: (..., 3) numpy axis-angle
    """
    if not isinstance(rot6d, np.ndarray):
        rot6d = np.asarray(rot6d)

    # (..., 3, 2)
    rot6d = rot6d.reshape(*rot6d.shape[:-1], 3, 2)

    b1 = rot6d[..., 0]
    b2 = rot6d[..., 1]

    # normalize b1
    a1 = b1 / (np.linalg.norm(b1, axis=-1, keepdims=True) + 1e-8)

    # remove projection from b2
    proj = np.sum(a1 * b2, axis=-1, keepdims=True) * a1
    b2 = b2 - proj

    # normalize b2
    a2 = b2 / (np.linalg.norm(b2, axis=-1, keepdims=True) + 1e-8)

    # cross product for third basis
    a3 = np.cross(a1, a2)

    # (..., 3, 3)
    rotmat = np.stack([a1, a2, a3], axis=-1)

    return rotation_matrix_to_axis_angle(rotmat)


def rotation_matrix_to_axis_angle(rotmat, eps=1e-6):
    """
    rotmat: (..., 3, 3) numpy
    returns: (..., 3) numpy axis-angle
    """
    trace = rotmat[..., 0, 0] + rotmat[..., 1, 1] + rotmat[..., 2, 2]

    cos_theta = (trace - 1.0) / 2.0
    cos_theta = np.clip(cos_theta, -1 + eps, 1 - eps)

    theta = np.arccos(cos_theta)

    axis = np.stack([
        rotmat[..., 2, 1] - rotmat[..., 1, 2],
        rotmat[..., 0, 2] - rotmat[..., 2, 0],
        rotmat[..., 1, 0] - rotmat[..., 0, 1],
    ], axis=-1)

    denom = 2.0 * np.sin(theta)[..., None] + eps
    axis = axis / denom

    return axis * theta[..., None]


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
    skew_symmetric = np.stack(
        [
            zero,
            -axis[:, 2],
            axis[:, 1],
            axis[:, 2],
            zero,
            -axis[:, 0],
            -axis[:, 1],
            axis[:, 0],
            zero,
        ],
        axis=-1,
    ).reshape(batch_size, 3, 3)

    # Rodrigues formula: R = I + sin(θ)*K + (1-cos(θ))*K^2
    identity = np.eye(3).reshape(1, 3, 3).repeat(batch_size, axis=0)
    K_squared = np.matmul(skew_symmetric, skew_symmetric)

    rotation_matrix = (
        identity
        + sin_angle[:, :, None] * skew_symmetric
        + (1 - cos_angle)[:, :, None] * K_squared
    )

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

def rot6d_to_axis_angle_torch(rot6d):
    # (..., 3, 2)
    rot6d = rot6d.reshape(*rot6d.shape[:-1], 3, 2)

    b1 = rot6d[..., 0]
    b2 = rot6d[..., 1]

    # normalize b1
    a1 = b1 / (torch.linalg.norm(b1, axis=-1, keepdims=True) + 1e-8)

    # remove projection from b2
    proj = torch.sum(a1 * b2, axis=-1, keepdims=True) * a1
    b2 = b2 - proj

    # normalize b2
    a2 = b2 / (torch.linalg.norm(b2, axis=-1, keepdims=True) + 1e-8)

    # cross product for third basis
    a3 = torch.cross(a1, a2)

    # (..., 3, 3)
    rotmat = torch.stack([a1, a2, a3], axis=-1)

    return rotation_matrix_to_axis_angle_torch(rotmat)


def rotation_matrix_to_axis_angle_torch(rotmat, eps=1e-6):
    trace = rotmat[..., 0, 0] + rotmat[..., 1, 1] + rotmat[..., 2, 2]

    cos_theta = (trace - 1.0) / 2.0
    cos_theta = torch.clip(cos_theta, -1 + eps, 1 - eps)

    theta = torch.arccos(cos_theta)

    axis = torch.stack([
        rotmat[..., 2, 1] - rotmat[..., 1, 2],
        rotmat[..., 0, 2] - rotmat[..., 2, 0],
        rotmat[..., 1, 0] - rotmat[..., 0, 1],
    ], axis=-1)

    denom = 2.0 * torch.sin(theta)[..., None] + eps
    axis = axis / denom

    return axis * theta[..., None]


def axis_angle_to_rotation_matrix_torch(axis_angle):
    """
    Convert axis-angle to rotation matrix using Rodrigues formula

    Args:
        axis_angle: [..., 3] array of axis-angle representations

    Returns:
        rotation_matrix: [..., 3, 3] rotation matrices
    """
    axis_angle = torch.asarray(axis_angle)
    original_shape = axis_angle.shape
    axis_angle = axis_angle.reshape(-1, 3)

    angle = torch.linalg.norm(axis_angle, axis=-1, keepdims=True)
    axis = axis_angle / (angle + 1e-8)

    cos_angle = torch.cos(angle)
    sin_angle = torch.sin(angle)

    # Skew-symmetric matrix for cross product
    batch_size = axis.shape[0]
    zero = torch.zeros(batch_size).to(axis_angle.device)
    skew_symmetric = torch.stack(
        [
            zero,
            -axis[:, 2],
            axis[:, 1],
            axis[:, 2],
            zero,
            -axis[:, 0],
            -axis[:, 1],
            axis[:, 0],
            zero,
        ],
        axis=-1,
    ).reshape(batch_size, 3, 3)

    # Rodrigues formula: R = I + sin(θ)*K + (1-cos(θ))*K^2
    # identity = torch.eye(3).reshape(1, 3, 3).repeat(batch_size, axis=0).to(axis_angle.device)
    identity = torch.eye(3, device=axis_angle.device, dtype=axis_angle.dtype).unsqueeze(0).repeat(batch_size, 1, 1)
    K_squared = torch.matmul(skew_symmetric, skew_symmetric)

    rotation_matrix = (
        identity
        + sin_angle[:, :, None] * skew_symmetric
        + (1 - cos_angle)[:, :, None] * K_squared
    )

    return rotation_matrix.reshape(*original_shape[:-1], 3, 3)


def rotation_matrix_to_rotation_6d_torch(rotation_matrix):
    rotation_matrix = torch.asarray(rotation_matrix)
    return rotation_matrix[..., :2].reshape(*rotation_matrix.shape[:-2], 6)


def axis_angle_to_rotation_6d_torch(axis_angle):
    rotation_matrix = axis_angle_to_rotation_matrix_torch(axis_angle)
    return rotation_matrix_to_rotation_6d_torch(rotation_matrix)
