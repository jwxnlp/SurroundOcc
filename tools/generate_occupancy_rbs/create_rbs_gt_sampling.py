# -*- coding: utf-8 -*-
# @author: Jiang Wei
# @date: 2023/06/09
#**************************************************************************************
import os, json, glob, shutil, tqdm, cv2, argparse, uuid, pickle, torch, yaml, copy
import numpy as np
import pandas as pd

import multiprocessing
#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def parse_args():
    """"""
    parser = argparse.ArgumentParser(
        description="Collect GT INFOs for the whole Rbs(chenchao) Occupancy Dataset",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    #----------------------------------------------------------------------------------------------------------------------------
    parser.add_argument(
        "--raw_data_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/centerpoint/data/inceptio_lidar/raw_data_v2", help=""
    )
    parser.add_argument(
        "--occ_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/SurroundOcc/data/rbs_occ_v0.0.1", help=""
    )
    parser.add_argument(
        "--gt_data_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/SurroundOcc/data/fullFov_anno_3435", help=""
    )
    parser.add_argument(
        "--split", type=str, default="train", help=""
    )

    # slam feature
    #-----------------------------------------------------------
    parser.add_argument(
        "--raw_data_slam_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/SurroundOcc/data/raw_data_v2_slam", help=""
    )
    parser.add_argument(
        "--slam", action='store_true', default=False, help=""
    )

    #------------------------------------------------
    # multi_processing
    parser.add_argument(
        "--n_proc", type=int, default=1, help="number of processing"
    )
    return parser.parse_args()

# camera functions
#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
from scipy.spatial.transform import Rotation as R

def get_l2c_matrix(line_content):
    """"""
    rotation = np.array([float(line_content[4]), float(line_content[5]),
                         float(line_content[6]), float(line_content[7])])
    translation = np.array([float(line_content[1]), float(line_content[2]),
                            float(line_content[3])])
    # x,y,z,w format
    rotation_mat = R.from_quat(rotation).as_matrix()
    # extrinsic = np.eye(4) # homogeneous representation
    # extrinsic[0:3, 0:3] = rotation_mat.T
    # extrinsic[3, 0:3] = translation
    # l2c = np.linalg.inv(extrinsic)
    rotation_quat_wxyz = np.array([float(line_content[7]), float(line_content[4]), float(line_content[5]),
                         float(line_content[6])])
    return rotation_mat, rotation_quat_wxyz, translation


def get_k_matrix(line_content):
    """"""
    intrinsic = [[float(line_content[1]), float(line_content[2]), float(line_content[3])],
                 [float(line_content[4]), float(line_content[5]), float(line_content[6])],
                 [float(line_content[7]), float(line_content[8]), float(line_content[9])]]
    intrinsic = np.array(intrinsic)
    return intrinsic


def get_d_matrix(line_content):
    """"""
    distortion = [float(line_content[1]), float(line_content[2]),
                  float(line_content[3]), float(line_content[4]),
                  float(line_content[5])]
    distortion = np.array(distortion)
    return distortion


def read_calib(calib_path, cam_types):
    """"""
    cam_calib_infos = dict(
        [(cam_type, dict()) for cam_type in cam_types])
    with open(calib_path, 'r') as f:
        for i, line in enumerate(f):
            line_content = line.split()
            # print(line_content)
            if len(line_content) > 0:
                if line_content[0].startswith("calib_") and line_content[0].endswith("_to_velodyne32:"):
                    cam_type = line_content[0].split("_")[1]
                    # print(cam_type)
                    if cam_type in cam_types:
                        rotation_mat, rotation_quat_wxyz, translation = get_l2c_matrix(line_content)
                        cam_calib_infos[cam_type]["c2l_rotation"] = rotation_mat # 3x3 numpy.array
                        cam_calib_infos[cam_type]["c2l_quat_wxyz"] = rotation_quat_wxyz
                        cam_calib_infos[cam_type]["c2l_translation"] = translation
                elif line_content[0].endswith("_D:"):
                    cam_type = line_content[0].split("_")[0]
                    if cam_type in cam_types:
                        cam_calib_infos[cam_type]["distortion"] = get_d_matrix(line_content)
                elif line_content[0].endswith("_K:"):
                    cam_type = line_content[0].split("_")[0]
                    if cam_type in cam_types:
                        cam_calib_infos[cam_type]["intrinsic"] = get_k_matrix(line_content)
                elif line_content[0].endswith("_image_width:"):
                    cam_type = line_content[0].split("_")[0]
                    if cam_type in cam_types:
                        cam_calib_infos[cam_type]["width"] = int(line_content[1])
                elif line_content[0].endswith("_image_height:"):
                    cam_type = line_content[0].split("_")[0]
                    if cam_type in cam_types:
                        cam_calib_infos[cam_type]["height"] = int(line_content[1])
                elif line_content[0].endswith("_image_scale:"):
                    cam_type = line_content[0].split("_")[0]
                    if cam_type in cam_types:
                        cam_calib_infos[cam_type]["scale"] = float(line_content[1])
    return cam_calib_infos


def sample_moments(moment_ids, split, K=1000):
    """"""
    if split == "train" and len(moment_ids) > K:
        # todo
        np.random.seed(234)
        indices = np.arange(len(moment_ids))
        np.random.shuffle(indices)
        moment_ids = np.array(moment_ids)
        moment_ids = sorted(moment_ids[indices[:K]].tolist())
    return moment_ids

def sample_frames(occ_paths, K=50, n_head=5, n_tail=10):
    """
    params:
        occ_paths: must be sorted accordding timestamp before sampling
    """
    # sample frames
    N = len(occ_paths)
    selected_indices = []
    np.random.seed(456)
    if N - (n_head + n_tail) > K:
        indices = np.arange(n_head, N-n_tail)
        np.random.shuffle(indices)
        selected_indices = sorted(indices[:K].tolist())    
    elif N > K:
        indices = np.arange(0, N)
        np.random.shuffle(indices)
        selected_indices = sorted(indices[:K].tolist())
    else:
        pass
    # collect
    if len(selected_indices) != 0:
        occ_paths = [
            occ_path for index, occ_path in enumerate(occ_paths)
            if index in selected_indices]
    return occ_paths


# utils functions
#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def main(args):
    """"""
    # 
    occ_moment_ids = os.listdir(args.occ_dir)
    print("--- number of occ moment ids: {}".format(len(occ_moment_ids)))
    gt_list_file_path = os.path.join(
        args.gt_data_dir, "mmts_{}.list".format(args.split))
    moment_ids = []
    with open(gt_list_file_path) as f:
        for line in f: # 3435 moments
            moment_id = line.strip()
            if len(moment_id) != 36 or moment_id.count('-') != 4:
                print("ERROR: [ {} ]: Novalid Moment ID Format!".format(moment_id))
                continue
            if moment_id in occ_moment_ids:
                moment_ids.append(moment_id)
    moment_ids = sorted(moment_ids)
    print("--- number of moment ids in split {}: {}".format(args.split, len(moment_ids)))
    # sample moments if it's train split and number of moments are more than 1k
    # moment_ids = sample_moments(moment_ids, args.split)
    # print("--- number of moment ids in split {} after sampling: {}".format(args.split, len(moment_ids)))
    
    
    #---------------------------------------------
    infos = []
    for moment_id in tqdm.tqdm(moment_ids):
        moment_dir = os.path.join(args.raw_data_dir, moment_id)

        # print("--- moment id: {}".format(moment_id))
        
        # num_pcd_files = glob.glob(os.path.join(moment_dir, "lidar_points", "*.pcd"))
        # print("--- number of all frames: {}".format(len(num_pcd_files)))

        # load meta info dict
        #---------------------------------------------------------
        meta_path = os.path.join(moment_dir, "meta.json")
        with open(meta_path) as f:
            meta = json.load(f)
        metas = dict()
        for frame_meta in meta:
            # 'lidar_timestamp': '1627733318702927946'
            metas[frame_meta['lidar_timestamp']] = frame_meta
        # print("--- number of frame metas: {}".format(len(metas)))

        #-------------------------------------------------------------
        occ_moment_dir = os.path.join(args.occ_dir, moment_id)
        occ_paths = glob.glob(os.path.join(occ_moment_dir, "*-NOCOMP_semantic.npy"))
        if len(occ_paths) == 0:
            print("INFO: [ {} ]: No OGM GT FIles".format(occ_moment_dir))
            continue
        occ_paths = sorted(occ_paths, 
            key=lambda occ_path: float(os.path.basename(occ_path).split("-")[0]))
        print("--- moment id: {}, number of occ frame before sampling: {}".format(moment_id, len(occ_paths)))
        # sample frames
        occ_paths = sample_frames(occ_paths)
        print("--- moment id: {}, number of occ frame after sampling: {}".format(moment_id, len(occ_paths)))       
        for occ_path in occ_paths:
            lidar_timestamp = os.path.basename(occ_path).split("-")[0]
            # print(lidar_timestamp)

            # print(metas[lidar_timestamp])

            lidar_path = os.path.join(
                moment_dir, metas[lidar_timestamp]["lidar_points"]) # not from lidar_points_slam
            if args.slam:
                pose_path = os.path.join(args.raw_data_slam_dir, moment_id, 
                    "ego_pose_slam", os.path.basename(metas[lidar_timestamp]['pose']))
            else:
                pose_path = os.path.join(moment_dir, metas[lidar_timestamp]['pose'])
            if not os.path.exists(pose_path):
                raise Exception("ERROR: [ {} ]: Not Exist!".format(pose_path))
            with open(pose_path) as f:
                line = f.read().strip('\n').split(' ')
            pose = [float(x) for x in line]
            pose = pose[:9]

            info = {
                "lidar_path": lidar_path,
                "occ_path": occ_path[:-4], # remove suffix(.npy)
                #--------------------------------------------
                'cams': dict(),
                'lidar2ego_translation': [0., 0., 0.],
                'lidar2ego_rotation': [1., 0., 0., 0.], # w,x,y,z format, not corrresponds to the following
                'ego2global_translation': [pose[2], pose[3], pose[4]],
                'ego2global_rotation': [pose[8], pose[5], pose[6], pose[7]], # w,x,y,z format
                "timestamp": lidar_timestamp,
            }
            # six cameras
            cam_types = [
                'obstacle',
                'narrow',
                'left-fisheye',
                'right-fisheye',
                'spherical-left-backward',
                'spherical-right-backward',
                # 'wide-fisheye', # corresponding image is not download or not exist?
            ]
            params_txt_path = os.path.join(moment_dir, "params.txt")
            cam_calib_infos = read_calib(params_txt_path, cam_types)
            valid_cam_suite = True
            for cam_type in cam_types:
                # path to camera's image
                sub_data_path = metas[lidar_timestamp]["camera_{}".format(cam_type)]
                if sub_data_path == "-1":
                    valid_cam_suite = False
                    break
                data_path = os.path.join(moment_dir, sub_data_path)
                #-------------------------------------------------------------------
                cam_info = {
                    'data_path': data_path,
                    'type': cam_type,
                    
                    'sensor2ego_translation': cam_calib_infos[cam_type]["c2l_translation"].tolist(), # (3,)
                    'sensor2ego_rotation': cam_calib_infos[cam_type]["c2l_quat_wxyz"].tolist(), # w,x,y,z format
                    'ego2global_translation': [pose[2], pose[3], pose[4]],
                    'ego2global_rotation': [pose[8], pose[5], pose[6], pose[7]], # w,x,y,z format
                    'timestamp': lidar_timestamp, # why not use timestamp of camera

                    'sensor2lidar_rotation': cam_calib_infos[cam_type]["c2l_rotation"], # (3, 3) numpy.array
                    'sensor2lidar_translation': cam_calib_infos[cam_type]["c2l_translation"], # (3,) numpy.array

                    'cam_intrinsic': cam_calib_infos[cam_type]["intrinsic"], # (3, 3) numpy.array
                    'cam_distortion': cam_calib_infos[cam_type]["distortion"], # (5,) numpy.array
                }
                # print(cam_info['sensor2lidar_rotation'])
                # print(cam_info['sensor2lidar_translation'])
                # exit(-1)


                info['cams'].update({cam_type: cam_info})
            if not valid_cam_suite:
                print("INFO: [ {} ]: Not Valid Camera Suite!".format(occ_path))
                continue
            infos.append(info)
            # break

    # save info pkl file
    version = "v0.0.1"
    info_pkl_path = os.path.join(
        os.path.dirname(args.occ_dir), 
        "rbs_occ_{}_infos_{}_sampling.pkl".format(version, args.split))
    if os.path.exists(info_pkl_path):
        os.remove(info_pkl_path)
    data = dict(
        infos = infos,
        metadata = dict(
            version="{}-{}".format(version, args.split),
            moment_sample_params=None,
            frame_sample_params=dict(K=50, n_head=5, n_tail=10))
    )
    with open(info_pkl_path, "wb") as f:
        pickle.dump(data, f)
    return

#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
if __name__ == '__main__':
    main(parse_args())
