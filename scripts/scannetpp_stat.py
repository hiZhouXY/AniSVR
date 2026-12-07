# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

from result_stat import run


if __name__ == "__main__":
    run(['39f36da05b', '5a269ba6fe', 'dc263dfbf0', '08bbbdcc3d'], metric='nvs')
