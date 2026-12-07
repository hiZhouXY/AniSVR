# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

import torch
import anisvr_cuda
from anisvr_cuda.meta import MAX_NUM_LEVELS

'''
Define many low-level functions for the sparse voxels under Octree layout.
Some notes
1. `octpath` (int64):
    Define the path encodings from Octree root to the leave.
2. `octlevel` (int8):
    The Octree level of the voxels.
    Root is level 0, which is not used. The minimum voxel level is 1.
3. When representing 3D coordinate, we follow the (x, y, z) tuple order.
'''

# Binary encoding of the eight octants
subtree_shift_int64 = torch.tensor([
    [0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1],
    [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1],
], dtype=torch.int64, device="cuda")
subtree_shift = subtree_shift_int64.float()


def octpath_sanity_check(octpath, octlevel):
    '''
    Sanity check if the given pvoxel (octpath, octleve) is valid.

    Input:
        @octpath:  [N, 1]
        @octlevel: [N, 1]
    '''
    assert octlevel.min() >= 1, 'Minimum level should be larger than 1.'
    assert octlevel.max() <= MAX_NUM_LEVELS, 'Maximum level out of bound.'
    assert len(octpath) == len(octlevel), 'Size mismatch.'
    for lv in range(1, 1+MAX_NUM_LEVELS):
        bit_shift = 3 * (MAX_NUM_LEVELS-lv)
        lv_mask = 0b111 << bit_shift
        subtree_id = (octpath & lv_mask) >> bit_shift
        assert ((lv <= octlevel) | (subtree_id == 0)).all(), \
            'Inconsist octpath and octlevel encoding.'


def level_2_vox_size(scene_extent, octlevel):
    '''
    The voxel size at the given levels.

    Input:
        @scene_extent:  [1]
        @octlevel:      [N, 1]
    '''
    # Formula of voxel size: scene_extent * pow(2, -L)
    return torch.ldexp(scene_extent, -octlevel)

def vox_size_2_level(scene_extent, vox_size):
    '''
    The Octree levels in floating point of the given voxel sizes.

    Input:
        @scene_extent:  [1]
        @vox_size:      [N, 1]
    '''
    return -torch.log2(vox_size / scene_extent)

def xyz_2_octpath(xyz, octlevel, scene_center, scene_extent):
    '''
    Compute the voxels' octpath containing the input xyz.

    Input:
        @xyz:           [N, 3]
        @octlevel:      [N, 1]
        @scene_center:  [3]
        @scene_extent:  [1]
    Output:
        @octpath:       [N, 1] int64 tensor
    '''
    assert len(xyz.shape) == 2 and xyz.shape[-1] == 3, \
        "Expect xyz in [*, 3] shape."

    scene_min_xyz = scene_center - 0.5 * scene_extent
    vox_size = level_2_vox_size(scene_extent, octlevel)

    ijk = ((xyz - scene_min_xyz) * (1 / vox_size)).long()
    if (ijk < 0).any():
        raise Exception("xyz out of scene bound")
    if (ijk >= (1 << octlevel.long())).any():
        raise Exception("xyz out of scene bound")
    octpath = anisvr_cuda.utils.ijk_2_octpath(ijk, octlevel)
    return octpath


def octpath_decoding(octpath, octlevel, scene_center, scene_extent):
    '''
    Compute world-space voxel center positions and voxel size.

    Input:
        @octpath        [N, 1]
        @octlevel:      [N, 1]
        @scene_center:  [3]
        @scene_extent:  [1]
    Output:
        @vox_center:    [N, 3] float tensor
        @vox_size:      [N, 1] float tensor
    '''
    # Sanity check
    octpath_sanity_check(octpath, octlevel)

    # Ensure trailing dim
    octpath = octpath.reshape(-1, 1)
    octlevel = octlevel.reshape(-1, 1)

    # Compute voxel sizes and centers
    scene_min_xyz = scene_center - 0.5 * scene_extent

    vox_size = level_2_vox_size(scene_extent, octlevel)

    vox_ijk = anisvr_cuda.utils.octpath_2_ijk(octpath, octlevel)
    vox_center = scene_min_xyz + (vox_ijk + 0.5) * vox_size
    return vox_center, vox_size


def octpath_decoding_aniso(octpath, vox_size_xyz_cells, scene_center, scene_extent):
    '''
    Compute world-space voxel center positions and anisotropic voxel sizes
    from Morton codes under a virtual finest-resolution grid.

    This function assumes:
    1. `octpath` encodes the Morton index of the voxel's minimum corner
       (left-bottom-near corner) on a virtual grid of size
       (2^MAX_NUM_LEVELS)^3.
    2. `vox_size_xyz_cells` provides the voxel extent in units of this
       virtual grid along x/y/z for each voxel.

    Input:
        @octpath            [N, 1] or [N] int64 tensor
        @vox_size_xyz_cells [N, 3] int64 or float tensor
                            Per-voxel size in number of finest-grid cells.
        @scene_center       [3]
        @scene_extent       [1]
    Output:
        @vox_center         [N, 3] float tensor, world-space centers
        @vox_size_xyz       [N, 3] float tensor, world-space sizes along xyz
    '''
    # Ensure trailing dim for octpath
    octpath = octpath.reshape(-1, 1)

    # Treat all paths as going down to the virtual finest level. For any
    # level below the actual depth, the path bits should be zero so that
    # the decoded ijk corresponds to the minimum corner of the voxel.
    virtual_level = torch.full_like(octpath, MAX_NUM_LEVELS, dtype=torch.int8)

    scene_min_xyz = scene_center - 0.5 * scene_extent

    # Size of one finest-grid cell in world units (scalar).
    finest_vox_size = level_2_vox_size(
        scene_extent,
        torch.tensor(MAX_NUM_LEVELS, dtype=torch.int64, device=scene_extent.device),
    )

    # Integer ijk coordinate of the minimum corner in the virtual finest grid.
    vox_min_ijk = anisvr_cuda.utils.octpath_2_ijk(octpath, virtual_level)

    # Ensure vox_size_xyz_cells has correct shape on the same device.
    vox_size_xyz_cells = vox_size_xyz_cells.reshape(-1, 3).to(vox_min_ijk.device)

    # World-space anisotropic voxel size.
    vox_size_xyz = vox_size_xyz_cells.to(finest_vox_size.dtype) * finest_vox_size

    # Center = min + 0.5 * size in world space.
    vox_min = scene_min_xyz + vox_min_ijk.to(finest_vox_size.dtype) * finest_vox_size
    vox_center = vox_min + 0.5 * vox_size_xyz

    return vox_center, vox_size_xyz


def gen_gridpoints_coordinate(octpath, octlevel):
    '''
    Compute the eight grid points integer coordinate of each voxel.
    The grid point coordinate is represtened as (x, y, z) under the finest Octree level.
    
    Input:
        @octpath        [N, 1]
        @octlevel:      [N, 1]
    Output:
        @gridpts:       [N, 8, 3] int64 tensor
    '''
    vox_ijk = anisvr_cuda.utils.octpath_2_ijk(octpath, octlevel)
    lv2max = (MAX_NUM_LEVELS - octlevel).long()
    base_grid_ijk = (vox_ijk << lv2max).view(-1, 1, 3)
    gridpts = base_grid_ijk + (subtree_shift_int64 << lv2max.view(-1, 1, 1))

    # Sanity check: all corners must lie inside the virtual finest grid.
    # The virtual grid has 2^MAX_NUM_LEVELS cells per axis, hence node
    # coordinates range from 0 to 2^MAX_NUM_LEVELS (inclusive).
    max_cells = 1 << MAX_NUM_LEVELS
    assert (gridpts >= 0).all() and (gridpts <= max_cells).all(), \
        "gen_gridpoints_coordinate: corner out of virtual finest grid range."
    return gridpts


def gen_gridpoints_coordinate_aniso(octpath, vox_size_xyz_cells):
    '''
    Compute the eight grid points integer coordinates of each voxel under
    a virtual finest-resolution grid, for anisotropic voxels.

    Input:
        @octpath            [N, 1] or [N] int64 tensor
                            Morton code of the minimum corner cell.
        @vox_size_xyz_cells [N, 3] int64 or float tensor
                            Per-voxel size in number of finest-grid cells.
    Output:
        @gridpts            [N, 8, 3] int64 tensor
                            Integer coordinates of the eight voxel corners in
                            the virtual finest grid.
    '''
    # Ensure proper shapes
    octpath = octpath.reshape(-1, 1)
    vox_size_xyz_cells = vox_size_xyz_cells.reshape(-1, 3).to(torch.int64)

    # Decode minimum-corner ijk on the virtual finest grid by treating
    # every path as going down to MAX_NUM_LEVELS, with remaining bits
    # implicitly zero.
    virtual_level = torch.full_like(octpath, MAX_NUM_LEVELS, dtype=torch.int8)
    vox_min_ijk = anisvr_cuda.utils.octpath_2_ijk(octpath, virtual_level)

    # Build the eight corners by stepping in units of size_xyz_cells.
    # Corner offsets in {0,1}^3
    corner_offsets = subtree_shift_int64.view(8, 3)  # shape [8,3] with 0/1

    # vox_min_ijk: [N,3], size_xyz_cells: [N,3]
    base = vox_min_ijk.view(-1, 1, 3)
    size_xyz = vox_size_xyz_cells.view(-1, 1, 3)
    gridpts = base + corner_offsets.view(1, 8, 3) * size_xyz

    # Sanity check: all anisotropic corners must lie inside the virtual finest grid.
    # The virtual grid has 2^MAX_NUM_LEVELS cells per axis, hence node
    # coordinates range from 0 to 2^MAX_NUM_LEVELS (inclusive).
    max_cells = 1 << MAX_NUM_LEVELS
    bad_mask = (gridpts < 0) | (gridpts > max_cells)
    if bad_mask.any():
        with torch.no_grad():
            bad_voxel_idx = bad_mask.any(dim=2).any(dim=1).nonzero(as_tuple=False).squeeze(1)
            # 只打印前若干个，避免刷屏
            max_print = min(8, bad_voxel_idx.numel())
            sel = bad_voxel_idx[:max_print]
            print("[gen_gridpoints_coordinate_aniso][DEBUG] corner out of virtual finest grid range.")
            print(f"  MAX_NUM_LEVELS={MAX_NUM_LEVELS}, max_cells={max_cells}")
            print(f"  num_bad_voxels={bad_voxel_idx.numel()}, show_first={max_print}")
            print("  sample_voxel_indices:", sel.tolist())
            print("  sample_octpath:", octpath.view(-1)[sel].tolist())
            print("  sample_size_xyz_cells:", vox_size_xyz_cells[sel].tolist())
            print("  sample_min_ijk:", vox_min_ijk[sel].tolist())
            # 只打印这些 voxel 的 8 个角点坐标
            print("  sample_corners:", gridpts[sel].tolist())
        assert False, "gen_gridpoints_coordinate_aniso: corner out of virtual finest grid range."
    return gridpts

def compute_gridpoints_xyz(gridpts, scene_center, scene_extent):
    '''
    Compute grid points position from the integer coordinates.

    Input:
        @gridpts:       [N, 3] int64 tensor
                        The grid point int coordinate. See `gen_gridpoints_coordinate`.
        @scene_center:  [3]
        @scene_extent:  [1]
    Output:
        @gridxyz:       [N, 3] float tensor
    '''
    scene_min_xyz = scene_center - 0.5 * scene_extent
    finest_vox_size = level_2_vox_size(
        scene_extent,
        torch.tensor(MAX_NUM_LEVELS, dtype=torch.int64, device="cuda"))
    gridxyz = scene_min_xyz + gridpts * finest_vox_size
    return gridxyz


def gen_children(octpath, octlevel):
    '''
    Compute the eight subdivided Octree paths and levels.

    Input:
        @octpath        [N, 1]
        @octlevel:      [N, 1]
    Output:
        @octpath        [N*8, 1]
        @octlevel:      [N*8, 1]
    '''
    # Sanity check
    octpath_sanity_check(octpath, octlevel)

    # Ensure trailing dim
    octpath = octpath.reshape(-1, 1)
    octlevel = octlevel.reshape(-1, 1)

    # Next level
    octlevel = octlevel + 1
    assert octlevel.max() <= MAX_NUM_LEVELS, \
        'Maximum level out of bound after subdivision.'

    # The eight octans
    # TODO: remove sanity check
    children = torch.arange(8, dtype=torch.int64, device="cuda")
    assert not (octpath & (children << (3 * (MAX_NUM_LEVELS - octlevel)))).any()
    octpath = octpath | (children << (3 * (MAX_NUM_LEVELS - octlevel)))

    # Reshape
    octpath = octpath.reshape(-1, 1)
    octlevel = octlevel.repeat_interleave(8, dim=0)
    assert torch.stack([octpath, octlevel]).unique(sorted=True, dim=1).shape[1] == len(octpath)

    return octpath, octlevel


def gen_children_aniso(octpath, vox_size_xyz_cells, split_mask):
    '''
    Compute anisotropic subdivided children for each voxel under the virtual
    finest-resolution grid.

    Each voxel can be split independently along x/y/z. For a given voxel:
        split_mask bit 0 -> split along x
        split_mask bit 1 -> split along y
        split_mask bit 2 -> split along z

    If a direction is split, the child size along that axis is halved and we
    create two children along that axis; otherwise the size is kept and only
    one child is kept (offset 0).

    Input:
        @octpath            [N,1] or [N] int64 tensor
        @vox_size_xyz_cells [N,3] int tensor, voxel extents in finest-grid cells
        @split_mask         [N,1] or [N] uint8 tensor, per-voxel split bits
    Output:
        @child_octpath      [M,1] int64 tensor
        @child_octlevel     [M,1] int8 tensor (always MAX_NUM_LEVELS for aniso)
        @child_size_cells   [M,3] int64 tensor, child extents in finest-grid cells
        @child_split_mask   [M,1] uint8 tensor, initialized to zero
    '''
    # Ensure shapes
    octpath = octpath.reshape(-1, 1)
    vox_size_xyz_cells = vox_size_xyz_cells.reshape(-1, 3).to(torch.int64)
    split_mask = split_mask.reshape(-1).to(torch.uint8)

    N = octpath.shape[0]
    device = octpath.device

    # Decode parent minimum-corner ijk in finest grid.
    virtual_level = torch.full_like(octpath, MAX_NUM_LEVELS, dtype=torch.int8)
    parent_min_ijk = anisvr_cuda.utils.octpath_2_ijk(octpath, virtual_level)  # [N,3]

    # Parent sizes and split flags
    sx, sy, sz = vox_size_xyz_cells.unbind(dim=1)  # [N]
    sx2 = torch.where((split_mask & 0b001) != 0, sx // 2, sx)
    sy2 = torch.where((split_mask & 0b010) != 0, sy // 2, sy)
    sz2 = torch.where((split_mask & 0b100) != 0, sz // 2, sz)

    # Sanity: require divisibility by 2 when split is requested.
    assert (((split_mask & 0b001) == 0) | (sx % 2 == 0)).all(), "sx not divisible by 2 for split"
    assert (((split_mask & 0b010) == 0) | (sy % 2 == 0)).all(), "sy not divisible by 2 for split"
    assert (((split_mask & 0b100) == 0) | (sz % 2 == 0)).all(), "sz not divisible by 2 for split"

    # Offsets in {0,1}^3 for up to 8 children.
    offsets = subtree_shift_int64.view(8, 3)  # [8,3] with 0/1
    ox, oy, oz = offsets.t()  # [8]

    # For each parent, determine which of the 8 offsets are valid:
    # if split bit is set, keep both halves (offset 0 and 1) on that axis;
    # if split bit is 0, keep only offset 0 on that axis.
    ox_b = ox.view(1, 8).to(device)
    oy_b = oy.view(1, 8).to(device)
    oz_b = oz.view(1, 8).to(device)
    sm = split_mask.view(N, 1)
    valid_x = ((sm & 0b001) != 0) | (ox_b == 0)
    valid_y = ((sm & 0b010) != 0) | (oy_b == 0)
    valid_z = ((sm & 0b100) != 0) | (oz_b == 0)
    valid = (valid_x & valid_y & valid_z)  # [N,8]

    # Compute child mins and sizes for all 8 possibilities, then mask.
    size_child = torch.stack([sx2, sy2, sz2], dim=1).to(torch.int64)  # [N,3]
    size_child_e = size_child.view(N, 1, 3)  # [N,1,3]
    parent_min_e = parent_min_ijk.view(N, 1, 3)  # [N,1,3]
    offsets_e = offsets.view(1, 8, 3).to(device)  # [1,8,3]
    child_min_all = parent_min_e + offsets_e * size_child_e  # [N,8,3]

    # Flatten and filter by valid mask.
    valid_flat = valid.view(-1)  # [N*8]
    child_min_flat = child_min_all.view(-1, 3)[valid_flat]  # [M,3]
    child_size_flat = size_child_e.expand(-1, 8, -1).contiguous().view(-1, 3)[valid_flat]  # [M,3]

    # Encode child octpath at virtual finest level.
    child_level = torch.full((child_min_flat.shape[0], 1), MAX_NUM_LEVELS, dtype=torch.int8, device=device)
    child_octpath = anisvr_cuda.utils.ijk_2_octpath(child_min_flat, child_level)  # [M,1]

    # Child split_mask starts from zero; future passes can update it.
    child_split_mask = torch.zeros((child_min_flat.shape[0], 1), dtype=torch.uint8, device=device)

    return child_octpath, child_level, child_size_flat, child_split_mask


def aniso_child_count_and_valid_mask(split_mask, device="cuda"):
    '''
    由 split_mask [N] (uint8, bit0/1/2 = x/y/z 是否二分) 得到每父节点子节点个数及 8 子位有效掩码，
    与 gen_children_aniso 中逻辑一致，用于 Python 侧按实际子节点数复制属性、筛选插值结果。
    Returns:
        n_children_per: [N] int64, 每体素子节点数 2/4/8
        valid: [N, 8] bool, 对应 8 个子位是否有效
    '''
    split_mask = split_mask.reshape(-1).to(device=device).to(torch.uint8)
    N = split_mask.shape[0]
    offsets = subtree_shift_int64.to(device)  # [8, 3]
    ox = offsets[:, 0].view(1, 8)
    oy = offsets[:, 1].view(1, 8)
    oz = offsets[:, 2].view(1, 8)
    sm = split_mask.view(N, 1)
    valid_x = ((sm & 0b001) != 0) | (ox == 0)
    valid_y = ((sm & 0b010) != 0) | (oy == 0)
    valid_z = ((sm & 0b100) != 0) | (oz == 0)
    valid = (valid_x & valid_y & valid_z)  # [N, 8]
    n_children_per = valid.sum(dim=1).to(torch.int64)  # [N]
    return n_children_per, valid


def build_grid_pts_link(octpath, octlevel):
    '''
    Build link between voxel and grid_pts.

    Input:
        @octpath:      [N, 1]
        @octlevel:     [N, 1]
    Output:
        @grid_pts_key: [M, 3] int64 tensor
                       The integer coordinate of each grid_pts entry.
                       See `gen_gridpoints_coordinate` and `compute_gridpoints_xyz`.
        @vox_key:      [N, 8] int64 tensor
                       The indices to the eight corner grid points of each voxel.
    '''
    assert octpath.shape == octlevel.shape
    gridpts = gen_gridpoints_coordinate(octpath, octlevel)
    grid_pts_key, vox_key = gridpts.reshape(-1, 3).unique(dim=0, return_inverse=True)
    grid_pts_key = grid_pts_key.contiguous()
    vox_key = vox_key.reshape(-1, 8).contiguous()
    return grid_pts_key, vox_key


def gen_octpath_dense(outside_level, n_level_inside):
    '''
    It contructs octpath for dense (2**n_level_inside) ** 3 voxels inside.
    The region covers the inside part of (outside_level+1) level.

    The final node level is "outside_level + n_level_inside".
    '''
    assert n_level_inside > 0

    # Compute the path from outside to the eight inside nodes.
    the_eight = torch.arange(8, dtype=torch.int64, device="cuda")
    octpath = the_eight << (3 * (MAX_NUM_LEVELS-1))
    for k in range(outside_level):
        octpath |= (the_eight ^ 0b111) << (3 * (MAX_NUM_LEVELS-(k+2)))

    # Construct dense voxel inside the eight inside nodes.
    if n_level_inside > 1:
        dense_octpath = torch.arange((2**(n_level_inside-1)) ** 3, dtype=torch.int64, device="cuda")
        dense_octpath = dense_octpath << (3 * (MAX_NUM_LEVELS-(outside_level+1)-(n_level_inside-1)))
        octpath = (octpath.view(8,1) | dense_octpath)

    octpath = octpath.reshape(-1, 1)
    octlevel = torch.full_like(octpath, outside_level + n_level_inside, dtype=torch.int8)
    return octpath, octlevel


def gen_octpath_shell(shell_level, n_level_inside):
    '''
    It contructs octpath for a shell at the given levels.
    The region covers the shell part of shell_level level.

    The final node level is "shell_level + n_level_inside".
    '''
    assert shell_level > 0
    assert n_level_inside > 0

    # Compute the path from outside to the eight inside nodes.
    the_eight = torch.arange(8, dtype=torch.int64, device="cuda")
    octpath = the_eight << (3 * (MAX_NUM_LEVELS-1))
    for k in range(shell_level-1):
        octpath |= (the_eight ^ 0b111) << (3 * (MAX_NUM_LEVELS-(k+2)))
    
    # Produce the shell part
    octpath = octpath.view(8,1) | (the_eight << (3 * (MAX_NUM_LEVELS-shell_level-1)))
    octpath = octpath[the_eight != (the_eight ^ 0b111).view(8, 1)]

    # Construct dense voxel inside the eight inside nodes.
    if n_level_inside > 1:
        dense_octpath = torch.arange((2**(n_level_inside-1)) ** 3, dtype=torch.int64, device="cuda")
        dense_octpath = dense_octpath << (3 * (MAX_NUM_LEVELS - shell_level - n_level_inside))
        octpath = (octpath.view(56,1) | dense_octpath)

    octpath = octpath.reshape(-1, 1)
    octlevel = torch.full_like(octpath, shell_level + n_level_inside, dtype=torch.int8)
    return octpath, octlevel


def clamp_level(octpath, octlevel, max_lv):
    num_bit_to_mask = 3 * max(0, MAX_NUM_LEVELS - max_lv)
    octpath = (octpath >> num_bit_to_mask) << num_bit_to_mask
    octlevel = octlevel.clamp_max(max_lv)

    # Keep only the unique voxels
    octpath, octlevel = torch.stack([octpath, octlevel]).unique(sorted=True, dim=1)
    octlevel = octlevel.to(torch.int8)

    return octpath, octlevel
