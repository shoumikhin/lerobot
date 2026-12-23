# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The poses of the single-arm and bimanual rigs, as tensor operations (LeRobot addition).

The processor steps, the sessions, the training windows and the exported programs share these functions. They repeat
the operations of ``scipy.spatial.transform`` and of the original implementation, so their float32 results have the
bits of the praxis training data.

* A DROID row is ``[xyz3, roll, pitch, yaw, grip1]`` with extrinsic x-y-z Euler angles.
* pose8 is ``[xyz3, quat_wxyz4, grip1]``.
* A 10-D row is ``[xyz3, rot6d6, grip1]``. rot6d holds the first two columns of the rotation matrix.
* A command is ``[xyz3, R_flat9, grip1]`` with a row-major rotation.
"""

from __future__ import annotations

import torch
from torch import Tensor

# ---------------------------------------------------------------------------
# Rotations
# ---------------------------------------------------------------------------


def _quat_mul_xyzw(p: Tensor, q: Tensor) -> Tensor:
    p0, p1, p2, p3 = p.unbind(-1)
    q0, q1, q2, q3 = q.unbind(-1)
    c0 = p1 * q2 - p2 * q1
    c1 = p2 * q0 - p0 * q2
    c2 = p0 * q1 - p1 * q0
    w = p3 * q3 - p0 * q0 - p1 * q1
    return torch.stack(
        [p3 * q0 + q3 * p0 + c0, p3 * q1 + q3 * p1 + c1, p3 * q2 + q3 * p2 + c2, w - p2 * q2], dim=-1
    )


def _unit_quat_xyzw(q: Tensor) -> Tensor:
    x, y, z, w = q.unbind(-1)
    return q / (x * x + y * y + z * z + w * w).sqrt()[..., None]


def _quat_xyzw_to_matrix(q: Tensor) -> Tensor:
    """The matrix of a quaternion that is not normalized here."""
    x, y, z, w = q.unbind(-1)
    x2, y2, z2, w2 = x * x, y * y, z * z, w * w
    xy, zw, xz, yw, yz, xw = x * y, z * w, x * z, y * w, y * z, x * w
    rows = [
        [x2 - y2 - z2 + w2, 2 * (xy - zw), 2 * (xz + yw)],
        [2 * (xy + zw), -x2 + y2 - z2 + w2, 2 * (yz - xw)],
        [2 * (xz - yw), 2 * (yz + xw), -x2 - y2 + z2 + w2],
    ]
    return torch.stack([torch.stack(row, dim=-1) for row in rows], dim=-2)


def euler_xyz_to_matrix(rpy: Tensor) -> Tensor:
    """Convert ``(..., 3)`` extrinsic x-y-z Euler angles to float64 matrices, as ``Rotation.from_euler("xyz", rpy)``."""
    zeros = torch.zeros_like(rpy[..., 0], dtype=torch.float64)
    elements = []
    for axis in range(3):
        half = rpy[..., axis].double() / 2
        parts = [zeros, zeros, zeros, half.cos()]
        parts[axis] = half.sin()
        elements.append(torch.stack(parts, dim=-1))
    x, y, z = elements
    return _quat_xyzw_to_matrix(_quat_mul_xyzw(z, _quat_mul_xyzw(y, x)))


def matrix_to_euler_xyz(rot: Tensor) -> Tensor:
    """Convert ``(..., 3, 3)`` matrices to float64 extrinsic x-y-z Euler angles, the inverse of ``euler_xyz_to_matrix``.

    Within 1e-6 rad of a right angle of pitch the roll is 0 and the yaw absorbs the turn.
    """
    r = rot.double()
    pitch = (-r[..., 2, 0]).clamp(-1, 1).asin()
    regular = pitch.cos().abs() > 1e-6
    roll = torch.where(regular, torch.atan2(r[..., 2, 1], r[..., 2, 2]), torch.zeros_like(pitch))
    yaw = torch.where(
        regular, torch.atan2(r[..., 1, 0], r[..., 0, 0]), torch.atan2(-r[..., 0, 1], r[..., 1, 1])
    )
    return torch.stack([roll, pitch, yaw], dim=-1)


def matrix_to_quat_wxyz(rot: Tensor) -> Tensor:
    """Convert ``(..., 3, 3)`` matrices to wxyz quaternions, as ``Rotation.from_matrix(rot).as_quat()``: from the
    largest component, which gives the sign, then normalized."""
    trace = rot[..., 0, 0] + rot[..., 1, 1] + rot[..., 2, 2]
    branches = []
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        q = [trace] * 4
        q[i] = 1 - trace + 2 * rot[..., i, i]
        q[j] = rot[..., j, i] + rot[..., i, j]
        q[k] = rot[..., k, i] + rot[..., i, k]
        q[3] = rot[..., k, j] - rot[..., j, k]
        branches.append(torch.stack(q, dim=-1))
    branches.append(
        torch.stack(
            [
                rot[..., 2, 1] - rot[..., 1, 2],
                rot[..., 0, 2] - rot[..., 2, 0],
                rot[..., 1, 0] - rot[..., 0, 1],
                1 + trace,
            ],
            dim=-1,
        )
    )
    largest = torch.stack([rot[..., 0, 0], rot[..., 1, 1], rot[..., 2, 2], trace], dim=-1).argmax(dim=-1)
    picked = torch.stack(branches, dim=-2).gather(-2, largest[..., None, None].expand(*largest.shape, 1, 4))
    return _unit_quat_xyzw(picked.squeeze(-2))[..., [3, 0, 1, 2]]


def unit_quat_wxyz_to_matrix(quat: Tensor) -> Tensor:
    """Convert ``(..., 4)`` wxyz quaternions to float64 matrices, as ``Rotation.from_quat(...).as_matrix()``.

    This is the convention of the command path: an exact normalization.
    """
    return _quat_xyzw_to_matrix(_unit_quat_xyzw(quat[..., [1, 2, 3, 0]].double()))


def quat_wxyz_to_matrix(quat: Tensor) -> Tensor:
    """Convert ``(..., 4)`` wxyz quaternions to matrices of their dtype.

    This is the convention of the proprio and of the training targets: normalized with a 1e-8 guard.
    """
    w, x, y, z = (quat / (quat.square().sum(-1, keepdim=True).sqrt() + 1e-8)).unbind(-1)
    rows = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]
    return torch.stack([torch.stack(row, dim=-1) for row in rows], dim=-2)


def rot6d_to_matrix(r6: Tensor) -> Tensor:
    """Convert ``(..., 6)`` rot6d rows to float64 matrices: Gram-Schmidt on the two columns, then their cross product."""
    a0, a1 = r6[..., :3].double(), r6[..., 3:6].double()
    c0 = a0 / (a0.square().sum(-1, keepdim=True).sqrt() + 1e-8)
    a1 = a1 - (c0 * a1).sum(-1, keepdim=True) * c0
    c1 = a1 / (a1.square().sum(-1, keepdim=True).sqrt() + 1e-8)
    return torch.stack([c0, c1, torch.linalg.cross(c0, c1)], dim=-1)


# ---------------------------------------------------------------------------
# Poses
# ---------------------------------------------------------------------------


def droid7_to_pose8(rows: Tensor) -> Tensor:
    """Convert the DROID rows of each arm, ``(..., 7 * arms)``, to pose8 rows, ``(..., 8 * arms)`` float32.

    The gripper of a single arm is clipped to [0, 1], as the DROID data code does. The bimanual rig keeps the gripper
    value of the rig in its proprio, as its training data does.
    """
    arms = rows.double().unflatten(-1, (-1, 7))
    quat = matrix_to_quat_wxyz(euler_xyz_to_matrix(arms[..., 3:6]))
    grip = arms[..., 6:].clamp(0, 1) if arms.shape[-2] == 1 else arms[..., 6:]
    return torch.cat([arms[..., :3], quat, grip], dim=-1).float().flatten(-2)


def pose8_to_model(pose8: Tensor) -> Tensor:
    """Normalize the pose8 rows of a single arm as the praxis session does for the flange frame, float32.

    LeRobot clients report the Franka flange itself (the DROID convention): no tool offset, no turn, no base offset.
    The praxis session still routes the quaternion through the matrix and clips the gripper to [0, 1].
    """
    pose = pose8.double()
    quat = matrix_to_quat_wxyz(unit_quat_wxyz_to_matrix(pose[..., 3:7]))
    return torch.cat([pose[..., :3], quat, pose[..., 7:].clamp(0, 1)], dim=-1).float()


def pose8_to_10d(pose8: Tensor, anchor8: Tensor | None = None) -> Tensor:
    """Convert float32 pose8 rows ``(..., 8)`` to 10-D rows ``(..., 10)``.

    With ``anchor8`` the position is relative to the anchor position and the rotation is ``R @ R_anchor^T``. The
    gripper stays absolute.
    """
    xyz, rot = pose8[..., :3], quat_wxyz_to_matrix(pose8[..., 3:7])
    if anchor8 is not None:
        xyz = xyz - anchor8[..., :3]
        # Not a matmul, which picks another kernel, with other bits, when many rows share one anchor.
        rot = (rot[..., None, :] * quat_wxyz_to_matrix(anchor8[..., 3:7])[..., None, :, :]).sum(-1)
    return torch.cat([xyz, rot[..., 0], rot[..., 1], pose8[..., 7:]], dim=-1)


def rel10_to_command(rel: Tensor, pose8: Tensor) -> Tensor:
    """Compose the denormalized rows ``(T, 10)`` of one arm with its current pose ``(8,)``: its commands ``(T, 13)``.

    ``xyz_abs = xyz_rel + anchor_xyz`` and ``R_abs = R_rel @ R_anchor`` run in float64 and the result is float32. The
    gripper is absolute.
    """
    xyz = rel[:, :3].double() + pose8[:3].double()
    rot = rot6d_to_matrix(rel[:, 3:9]) @ unit_quat_wxyz_to_matrix(pose8[3:7])
    return torch.cat([xyz, rot.flatten(1), rel[:, 9:].double()], dim=-1).float()


def command_to_droid7(command: Tensor) -> Tensor:
    """Convert the commands of each arm, ``(..., 13 * arms)`` float32, to DROID rows, ``(..., 7 * arms)`` float32."""
    arms = command.unflatten(-1, (-1, 13))
    rpy = matrix_to_euler_xyz(arms[..., 3:12].unflatten(-1, (3, 3))).float()
    return torch.cat([arms[..., :3], rpy, arms[..., 12:]], dim=-1).flatten(-2)
