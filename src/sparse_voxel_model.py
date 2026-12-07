# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

from src.sparse_voxel_gears.constructor import SVConstructor
from src.sparse_voxel_gears.properties import SVProperties
from src.sparse_voxel_gears.renderer import SVRenderer
from src.sparse_voxel_gears.adaptive import SVAdaptive
from src.sparse_voxel_gears.io import SVInOut
from src.sparse_voxel_gears.pooling import SVPooling


class SparseVoxelModel(SVConstructor, SVProperties, SVRenderer, SVAdaptive, SVInOut, SVPooling):

    def __init__(self,
                 n_samp_per_vox=1,       # Number of sampled points per visited voxel
                 sh_degree=3,            # Use 3 * (k+1)^2 params per voxels for view-dependent colors
                 ss=1.5,                 # Super-sampling rates for anti-aliasing
                 white_background=False, # Assum white background
                 black_background=False, # Assum black background
                 aniso_enable=None,      # 启用各向异性体素（None 时走全局 cfg）
                 aniso_enable_topo=None, # 仅拓扑各向异性（None 时走全局 cfg）
                 ):
        '''
        Setup of the model meta. At this point, no voxel is allocated.
        Use the following methods to allocate voxels and parameters.

        1. `model_load` defined in `src/sparse_voxel_gears/io.py`.
           Load the saved models from a given path.

        2. `model_init` defined in `src/sparse_voxel_gears/constructor.py`.
           Heuristically initial the sparse grid layout and parameters from the training datas.
        '''
        from src.config import cfg

        super().__init__()

        self.n_samp_per_vox = n_samp_per_vox
        self.max_sh_degree = sh_degree
        self.ss = ss
        self.white_background = white_background
        self.black_background = black_background

        # Anisotropic flags: 显式参数优先，否则回退到全局配置
        if aniso_enable is None:
            aniso_enable = getattr(cfg.model, "aniso_enable", False)
        if aniso_enable_topo is None:
            aniso_enable_topo = getattr(cfg.model, "aniso_enable_topo", False)
        self.aniso_enable = bool(aniso_enable)
        self.aniso_enable_topo = bool(aniso_enable_topo)
        self.normal_grad_scale_fw = bool(getattr(cfg.model, "normal_grad_scale_fw", True))
        self.normal_grad_scale_bw = bool(getattr(cfg.model, "normal_grad_scale_bw", True))

        # List the variable names (_split_mask 仅在各向异性模式下存在)
        # _subdiv_priority_xyz: [N,3] 由 loss 对 8 角点密度的梯度汇总得到，用于各向异性细分方向
        self.per_voxel_attr_lst = [
            'octpath', 'octlevel',
            '_subdiv_p',
            '_subdiv_priority_xyz',
        ]
        if self.aniso_enable or self.aniso_enable_topo:
            self.per_voxel_attr_lst.append('_split_mask')
        self.per_voxel_param_lst = [
            '_sh0', '_shs',
        ]
        self.grid_pts_param_lst = [
            '_geo_grid_pts',
        ]

        # To be init from model_init
        self.scene_center = None
        self.scene_extent = None
        self.inside_extent = None
        self.octpath = None
        self.octlevel = None
        self.active_sh_degree = sh_degree

        self._geo_grid_pts = None
        self._sh0 = None
        self._shs = None
        self._subdiv_p = None
        self._subdiv_priority_xyz = None  # [N, 3], 各轴方向上的“细分优先级”，由 dL/d(密度) 梯度方向累积

        # Per-voxel auxiliary attributes (e.g., anisotropic sizes) indexed by Morton code.
        # Key: int(octpath), Value: dict containing at least 'size_xyz_cells' (tensor of shape [3])
        self._voxel_attr = {}
        # Cached tensor of per-voxel sizes in units of the virtual finest grid, aligned with self.octpath.
        # Shape: [num_voxels, 3]
        self._vox_size_xyz_cells = None
