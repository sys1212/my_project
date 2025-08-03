from __future__ import print_function, absolute_import, division

import argparse
import os
import zipfile
import numpy as np
from glob import glob
from shutil import rmtree
import sys

sys.path.append('../')

from common.camera import world_to_camera, project_to_2d, image_coordinates
from common.utils import wrap

subjects = ['S1', 'S5', 'S6', 'S7', 'S8', 'S9', 'S11']
output_dir = 'processed'

if __name__ == '__main__':
    if os.path.basename(os.getcwd()) != 'data':
        print('This script must be launched from the "data" directory')
        exit(0)

    parser = argparse.ArgumentParser(description='Human3.6M dataset downloader/converter')
    parser.add_argument('--from-archive', default='', type=str, metavar='PATH', help='convert preprocessed dataset')
    args = parser.parse_args()

    # 创建处理后数据的存放目录
    os.makedirs(output_dir, exist_ok=True)

    if len(glob(f'./{output_dir}/*.npz')) == len(subjects):
        print('The dataset already seems to be processed and split by subject.')
        exit(0)

    if args.from_archive:
        print('Extracting Human3.6M dataset from', args.from_archive)
        with zipfile.ZipFile(args.from_archive, 'r') as archive:
            archive.extractall()

        import h5py

        print('Reading camera parameters...')
        all_cameras = {s: {} for s in subjects}
        with h5py.File('h36m/cameras.h5', 'r') as hf:
            for subject_name_h5 in hf.keys():
                s_id = ''.join(filter(str.isdigit, subject_name_h5))
                subject = f'S{s_id}'
                if subject not in subjects:
                    continue
                for i, camera_name in enumerate(hf[subject_name_h5]):
                    cam_group = hf[subject_name_h5][camera_name]
                    f = cam_group['f'][()] if 'f' in cam_group else None
                    c = cam_group['c'][()] if 'c' in cam_group else None
                    if f is not None and c is not None:
                        intrinsic_matrix = np.array([[f[0], 0, c[0]], [0, f[1], c[1]], [0, 0, 1]], dtype=np.float32)
                    else:
                        intrinsic_matrix = None

                    cam_dict = {
                        'orientation': cam_group['R'][()] if 'R' in cam_group else None,
                        'translation': cam_group['T'][()] if 'T' in cam_group else None,
                        'intrinsic': intrinsic_matrix,
                        'res_w': 1000,
                        'res_h': 1002,
                    }
                    if all(v is not None for v in cam_dict.values()):
                        all_cameras[subject][i] = cam_dict

        print("\nProcessing subjects one by one to save memory...")
        for subject in subjects:
            print(f"--- Processing {subject} ---")
            output_3d_subject = {}
            output_2d_subject = {}

            # 加载3D姿态
            file_list = glob(f'h36m/{subject}/MyPoses/3D_positions/*.h5')
            if not file_list:
                print(f"Warning: No 3D pose files found for {subject}. Skipping.")
                continue

            for f in file_list:
                action = os.path.splitext(os.path.basename(f))[0]
                if subject == 'S11' and action == 'Directions':
                    continue
                with h5py.File(f, 'r') as hf:
                    positions_3d = hf['3D_positions'][()].reshape(32, 3, -1).transpose(2, 0, 1)
                    positions_3d /= 1000
                    output_3d_subject[action] = positions_3d.astype('float32')

            # 计算2D姿态
            subject_cameras = all_cameras.get(subject)
            if not subject_cameras:
                print(f"Warning: No valid camera data for {subject}. Cannot generate 2D poses.")
                continue

            for action, positions_3d in output_3d_subject.items():
                positions_2d_action = []
                for i in range(len(subject_cameras)):
                    cam = subject_cameras[i]
                    pos_3d_cam = world_to_camera(positions_3d, R=cam['orientation'], t=cam['translation'])
                    pos_2d = wrap(project_to_2d, True, pos_3d_cam, cam['intrinsic'])
                    pos_2d_pixel_space = image_coordinates(pos_2d, w=cam['res_w'], h=cam['res_h'])
                    positions_2d_action.append(pos_2d_pixel_space.astype('float32'))
                output_2d_subject[action] = np.array(positions_2d_action)

            # 为每个受试者保存一个单独的文件
            subject_output_path = os.path.join(output_dir, f'{subject}.npz')
            np.savez_compressed(
                subject_output_path,
                positions_3d=output_3d_subject,
                positions_2d=output_2d_subject
            )
            print(f"Saved data for {subject} to {subject_output_path}")

        # 保存元数据
        metadata = {
            'num_joints': 17,
            'keypoints_symmetry': ((4, 5, 6, 11, 12, 13), (1, 2, 3, 14, 15, 16))
        }
        np.savez_compressed(os.path.join(output_dir, 'metadata.npz'), metadata=metadata)

        print('\nCleaning up extracted files...')
        if os.path.exists('h36m'):
            rmtree('h36m')
        print('Done.')

    else:
        print('Please specify the dataset source using --from-archive')
        exit(0)
