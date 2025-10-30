# -*- coding: utf-8 -*-
# @author: Jiang Wei
# @date: 2023/06/09
#**************************************************************************************
import os, json, glob, shutil, tqdm, cv2, argparse, uuid, pickle, torch, yaml, copy
import numpy as np
import pandas as pd
import open3d as o3d

import multiprocessing

from collections import Counter
from pypcd import pypcd, pdutil
from mmcv.ops.points_in_boxes import points_in_boxes_cpu

#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def parse_args():
    """"""
    parser = argparse.ArgumentParser(
        description="Refine and Project Lidar GTs of Lane",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    #----------------------------------------------------------------------------------------------------------------------------
    parser.add_argument(
        "--data_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/SurroundOcc/data/rbs_occ_v0.0.1", help=""
    )
    parser.add_argument(
        "--raw_data_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/centerpoint/data/inceptio_lidar/raw_data_v2", help=""
    )
    parser.add_argument(
        "--raw_data_slam_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/SurroundOcc/data/raw_data_v2_slam", help=""
    )
    parser.add_argument(
        "--gt_data_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/SurroundOcc/data/fullFov_anno_3435", help=""
    )

    #------------------------------------------------
    parser.add_argument(
        "--label_mapping", type=str, default=r"rbs.yaml", help=""
    )
    parser.add_argument(
        "--config_path", type=str, default=r"config.yaml", help=""
    )
    #------------------------------------------------------------------------
    parser.add_argument(
        "--with_semantic", action='store_true', default=False, help=""
    )
    
    parser.add_argument(
        "--to_mesh", action='store_true', default=False, help=""
    )
    parser.add_argument(
        "--whole_scene_to_mesh", action='store_true', default=False, help=""
    )

    # multi_processing
    #---------------------------------------------------------------------------------
    parser.add_argument(
        "--n_proc", type=int, default=1, help="number of processing"
    )
    parser.add_argument(
        "--gpu_ids", type=str, default="0", help="GPU ids"
    )
    return parser.parse_args()


# utils functions
#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def read_pcd(path, slam=False):
    """"""
    pc = pypcd.PointCloud.from_path(path)
    if slam:
        points = np.vstack((
            pc.pc_data['x'],
            pc.pc_data['y'],
            pc.pc_data['z'],
            # pc.pc_data['intensity'],
            pc.pc_data['cluster_id'],
            pc.pc_data['label']
        )).T  # 26 means rbs, 27 (zv_left) and 29 (zv_right) means zvision(side direction), 28 and 30 mean velodyne
        points = points[(points[:, 4] == 28) | (points[:, 4] == 30) | (points[:, 4] == 26)]
    else:
        points = np.vstack((
            pc.pc_data['x'],
            pc.pc_data['y'],
            pc.pc_data['z'],
            pc.pc_data['intensity'],
            pc.pc_data['label']
        )).T
        forward_points = points[(points[:, 0] >= 0) & (points[:, 4] == 26)]
        backward_points = points[(points[:, 0] < 0) & ((points[:, 4] == 28) | (points[:, 4] == 30))]
        points = np.vstack((forward_points, backward_points))
    # print("--- set of lidar sensor ids: {}".format(np.unique(points[:, 4])))

    points = points[:, :4]
    points = points.astype(np.float32)
    return points

def write_pcd(path, points):
    """"""
    points = points.astype(np.float32)
    pc_data = {
        'x': points[:, 0],
        'y': points[:, 1],
        'z': points[:, 2],
        'intensity': np.zeros_like(points[:, 0]),
    }
    pc_df = pd.DataFrame(pc_data)
    pc = pdutil.data_frame_to_point_cloud(pc_df)
    pc.save_pcd(path, 'binary_compressed')
    return

def parse_gt(object_gts):
    """"""
    bboxes_gt = []
    for object_gt in object_gts:
        bbox_gt = [
            object_gt["cx"], object_gt["cy"], object_gt["cz"],
            object_gt["ext_x"], object_gt["ext_y"], object_gt["ext_z"],
            object_gt["yaw"], int(object_gt["track_id"])
        ]
        bboxes_gt.append(bbox_gt)
    bboxes_gt = np.array(bboxes_gt)
    return bboxes_gt

def collect_frame_info(gt, moment_dir, slam_moment_dir, metas, config, invs_yaml):
    """"""
    lidar_name = "{}-NOCOMP.pcd".format(gt["timestamp"])
    lidar_path = os.path.join(moment_dir, 'lidar_points', lidar_name)
    slam_lidar_path = os.path.join(slam_moment_dir, 'lidar_points_slam', lidar_name)
    if not os.path.exists(slam_lidar_path):
        print("ERROR: [ {} ]: Correspondding SLAM Lidar Point Frame is Not Exist!".format(lidar_path))
        return None, None, None, None, None

    # process gts of dynamic part
    #----------------------------------------------------------
    moment_id = os.path.basename(moment_dir)
    slam_moment_id = os.path.basename(slam_moment_dir)
    assert slam_moment_id == moment_id, \
        "ERROR: Expect {}, but {} from {}".format(moment_id, slam_moment_id, slam_moment_dir)

    # bbox, cls_id, track_id
    #--------------------------------------------------------------------------------
    learning_map = invs_yaml['learning_map']
    gt_cls_ids = []
    valid_indices = []
    for i, object_gt in enumerate(gt["labels"]):
        if object_gt["category"] not in invs_yaml['labels_reverse']: # it is not right to skip dynamic object of VEHICLES class
            print("ERROR: [ {} ]: Invalid Class Names!".format(object_gt["category"]))
            continue
        if object_gt["category"] in ['TRAFFIC_CONE_BUCKET', 'ROAD_BARRIER']:
            print("INFO: [ {} ]: Static Class, Not Process Now!".format(object_gt["category"]))
            continue
        gt_cls_ids.append(invs_yaml['labels_reverse'][object_gt["category"]])
        valid_indices.append(i)
    
    if len(valid_indices) == 0:
        print("ERROR: [ {} ]: Number of Valid Objects is 0!".format(gt["timestamp"]))
        return None, None, None, None, None
    
    # cx, cy, cz, ext_x, ext_y, ext_z, yaw, track_id
    bboxes_gt = parse_gt([gt["labels"][index] for index in valid_indices])

    # bboxes_gt = gt['gt_boxes'].copy()

    gt_cls_ids = np.array(gt_cls_ids, dtype=bboxes_gt.dtype).reshape((-1, 1))
    gt_cls_ids = np.vectorize(learning_map.__getitem__)(gt_cls_ids) # nice usage

    # gt_track_ids = gt['gt_track_ids'].astype(bboxes_gt.dtype).reshape((-1, 1))
    
    bboxes_gt = np.hstack(
        (bboxes_gt[:, :6], bboxes_gt[:, -2:-1], gt_cls_ids, bboxes_gt[:, -1:])) # -1 corresponds to yaw
    
    # get dynamic part of point clouds with semantic
    #----------------------------------------------------------
    pc = read_pcd(os.path.join(moment_dir, 'lidar_points',
        lidar_name)) # [N, 4], 3 index intensity
    # pc[:,3] = invs_yaml['labels_occ_reverse']['other']
    
    # x,y,z --> x,y,z-z_dim/2, buttom center
    bboxes_gt[:, 2] -= bboxes_gt[:, 5] / 2
    # scale bbox to reduce FN
    # bboxes_gt[:, 3] *= 2.0
    # bboxes_gt[:, 4] *= 1.5
    # bboxes_gt[:, 5] *= 1.1
    # [1, N, M] <-- [1, N, 3], [1, M, 7]
    points_in_boxes = points_in_boxes_cpu(
        torch.from_numpy(pc[:, :3][np.newaxis, :, :]),
        torch.from_numpy(bboxes_gt[:, :7][np.newaxis, :, :]))
    # cut dynamic object's point cloud
    object_points_list = []
    j = 0
    while j < points_in_boxes.shape[-1]:
        object_points_mask = points_in_boxes[0][:,j].bool()
        object_points = pc[object_points_mask] # [N1, 4], 3 index intensity

        semantics = np.ones_like(object_points[:,0:1]) * bboxes_gt[j, -2]
        object_points_semantic = np.concatenate([object_points[:, :3], semantics], axis=1) # [N1, 4], 3 index semantic

        object_points_list.append(object_points_semantic)
        j = j + 1

    # get semantic of ground in static part
    #--------------------------------------------------------------------------------------------
    pc_static = read_pcd(slam_lidar_path, slam=True) # [N, 4], 3 index semantic
    pc_static[pc_static[:, -1] == 1, -1] = invs_yaml['labels_occ_reverse']['ground']
    pc_static[pc_static[:, -1] == 0, -1] = invs_yaml['labels_occ_reverse']['other']
    # get point mask of the vehicle itself
    ego_range = config['self_range']
    oneself_mask = torch.from_numpy(
        (np.abs(pc_static[:, 0]) > ego_range[0]) |
        (np.abs(pc_static[:, 1]) > ego_range[1]) |
        (np.abs(pc_static[:, 2]) > ego_range[2]))
    # get static scene segment
    pc_static = pc_static[oneself_mask]
    
    # pose: vcs --> wcs
    #----------------------------------------------------------------------------------------
    if gt["timestamp"] in metas:
        # pose_path = os.path.join(moment_dir, metas[timestamp]['pose'])
        pose_path = os.path.join(slam_moment_dir, 'ego_pose_slam',
            os.path.basename(metas[gt["timestamp"]]['pose']))
        with open(pose_path) as f:
            line = f.read().strip('\n').split(' ')
        pose = [float(x) for x in line]
        pose = pose[:9]
        # vcs --> wcs
        lidar_ego_pose = {
            'timestamp': gt["timestamp"], 
            'rotation': [pose[8], pose[5], pose[6], pose[7]], # w,x,y,z format for pyquaterionion
            'translation': [pose[2], pose[3], pose[4]]
        }
    else:
        print("ERROR: [ {} ]: Lidar Timestamp is not in Meta!".format(
            gt["timestamp"]))
        return None, None, None, None, None

    # calib: scs --> vcs
    #--------------------------------------------------------------------
    lidar_calibrated_sensor = {
        'timestamp': gt["timestamp"],
        'translation': [0., 0., 0.], 
        'rotation': [1., 0., 0., 0.], # w,x,y,z format for pyquaterioion
        'camera_intrinsic': []
    }
    return bboxes_gt, object_points_list, pc_static, lidar_ego_pose, lidar_calibrated_sensor


def collect_moment_info(gts, moment_dir, slam_moment_dir, metas, config, invs_yaml, occ_moment_dir):
    """"""
    dict_list = []
    valid_num = 0
    valid_gts = []
    for gt in gts:
        lidar_name = "{}-NOCOMP.pcd".format(gt["timestamp"])
        lidar_path = os.path.join(moment_dir, 'lidar_points', lidar_name)
        
        # process gt
        bboxes_gt, object_points_list, pc_static, lidar_ego_pose, lidar_calibrated_sensor = \
            collect_frame_info(gt, moment_dir, slam_moment_dir, metas, config, invs_yaml)
        
        if bboxes_gt is None or object_points_list is None or\
            pc_static is None or lidar_ego_pose is None or lidar_calibrated_sensor is None:
            continue

        if valid_num == 0:
            lidar_ego_pose0 = copy.deepcopy(lidar_ego_pose)
            lidar_calibrated_sensor0 = copy.deepcopy(lidar_calibrated_sensor)

        boxes = bboxes_gt[..., :7]

        ################## coordinate conversion to the same (first) LiDAR coordinate  ##################
        # pc, [N, 3], is point cloud of static object
        lidar_pc = lidar_to_world_to_lidar(pc_static.copy(),
            lidar_calibrated_sensor.copy(), lidar_ego_pose.copy(),
            lidar_calibrated_sensor0, lidar_ego_pose0)

        lidar_dict = {
            "object_tokens": bboxes_gt[..., -1].astype(int).tolist(), # -1 mean track id
            "object_points_list": object_points_list, # list of [N, 4], 3 index semantic
            "lidar_pc": lidar_pc.points, # [4, N]
            "lidar_ego_pose": lidar_ego_pose,
            "lidar_calibrated_sensor": lidar_calibrated_sensor,
            "gt_bbox_3d": bboxes_gt[..., :7], # x, y, buttom_z, x_dim, y_dim, z_dim, yaw
            "converted_object_category": bboxes_gt[..., -2].astype(int).tolist(), # -2 mean cls id
            "pc_file_name": lidar_path}
        dict_list.append(lidar_dict)
        valid_gts.append(gt)

        # save pc with semantic
        pc_scene_with_semantic = np.vstack(object_points_list + [pc_static])
        pc_file_name = os.path.basename(lidar_path)
        pc_save_path = os.path.join(
            occ_moment_dir, "{}.npy".format(pc_file_name[:-4]))
        np.save(pc_save_path, pc_scene_with_semantic)

        valid_num += 1   
    assert len(dict_list) == len(valid_gts) == valid_num, \
        "EEROR: [ {} ]: Number of Collected Infos is Not RIght!".format(moment_dir)
    if len(valid_gts) == 0:
        lidar_ego_pose0 = None
        lidar_calibrated_sensor0 = None
    return dict_list, valid_gts, lidar_ego_pose0, lidar_calibrated_sensor0


#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
import chamfer
from nuscenes.utils.data_classes import LidarPointCloud
from pyquaternion import Quaternion
# from mmcv.ops.points_in_boxes import (points_in_boxes_all, points_in_boxes_cpu,
#                                       points_in_boxes_part)
from scipy.spatial.transform import Rotation
from copy import deepcopy

def run_poisson(pcd, depth, n_threads, min_density=None):
    """"""
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=depth, n_threads=8)
    # Post-process the mesh
    if min_density:
        vertices_to_remove = densities < np.quantile(densities, min_density)
        mesh.remove_vertices_by_mask(vertices_to_remove)
    mesh.compute_vertex_normals()

    return mesh, densities

def create_mesh_from_map(buffer, depth, n_threads, min_density=None, point_cloud_original= None):
    """"""
    if point_cloud_original is None:
        pcd = buffer_to_pointcloud(buffer)
    else:
        pcd = point_cloud_original

    return run_poisson(pcd, depth, n_threads, min_density)

def buffer_to_pointcloud(buffer, compute_normals=False):
    """"""
    pcd = o3d.geometry.PointCloud()
    for cloud in buffer:
        pcd += cloud
    if compute_normals:
        pcd.estimate_normals()

    return pcd

def preprocess_cloud(pcd, max_nn=20, normals=None,):
    """"""
    cloud = deepcopy(pcd)
    if normals:
        params = o3d.geometry.KDTreeSearchParamKNN(max_nn)
        cloud.estimate_normals(params)
        cloud.orient_normals_towards_camera_location()
    return cloud

def preprocess(pcd, config):
    """"""
    return preprocess_cloud(pcd, config['max_nn'], normals=True)

def nn_correspondance(verts1, verts2):
    """ for each vertex in verts2 find the nearest vertex in verts1
    Args:
        nx3 np.array's
    Returns:
        ([indices], [distances])
    """
    import open3d as o3d

    indices = []
    distances = []
    if len(verts1) == 0 or len(verts2) == 0:
        return indices, distances

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(verts1)
    kdtree = o3d.geometry.KDTreeFlann(pcd)
    for vert in verts2:
        _, inds, dist = kdtree.search_knn_vector_3d(vert, 1)
        indices.append(inds[0])
        distances.append(np.sqrt(dist[0]))
    return indices, distances

def lidar_to_world_to_lidar(pc,
    lidar_calibrated_sensor,lidar_ego_pose,
    cam_calibrated_sensor, cam_ego_pose):
    """"""
    pc = LidarPointCloud(pc.T)
    pc.rotate(Quaternion(lidar_calibrated_sensor['rotation']).rotation_matrix) # w, x, y, z format
    pc.translate(np.array(lidar_calibrated_sensor['translation']))
    # print("scs-->vcs: ")
    # print(Quaternion(lidar_calibrated_sensor['rotation']).rotation_matrix)
    # print(np.array(lidar_calibrated_sensor['translation']))


    pc.rotate(Quaternion(lidar_ego_pose['rotation']).rotation_matrix)
    pc.translate(np.array(lidar_ego_pose['translation']))
    # print("vcs-->wcs: ")
    # print(Quaternion(lidar_ego_pose['rotation']).rotation_matrix)
    # print(np.array(lidar_ego_pose['translation']))

    pc.translate(-np.array(cam_ego_pose['translation']))
    pc.rotate(Quaternion(cam_ego_pose['rotation']).rotation_matrix.T)
    # print("wcs-->v0cs: ")
    # print(Quaternion(cam_ego_pose['rotation']).rotation_matrix.T)
    # print(np.dot(Quaternion(cam_ego_pose['rotation']).rotation_matrix.T,
    #     -np.array(cam_ego_pose['translation'])))

    pc.translate(-np.array(cam_calibrated_sensor['translation']))
    pc.rotate(Quaternion(cam_calibrated_sensor['rotation']).rotation_matrix.T)
    # print("v0cs-->s0cs: ")
    # print(Quaternion(cam_calibrated_sensor['rotation']).rotation_matrix.T)
    # print(np.dot(Quaternion(cam_calibrated_sensor['rotation']).rotation_matrix.T,
    #     -np.array(cam_calibrated_sensor['translation'])))
    return pc


#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def process(proc_ordinal, gpu_id, args, config, invs_yaml, moment_ids, moment2gts):
    """"""
    # os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(list(map(str, [gpu_id])))
    print("+" * 70)
    print("--- gpu_id: ", gpu_id)
    # print(os.environ["CUDA_VISIBLE_DEVICES"])
    # device = torch.device('cuda:{}'.format(gpu_id))
    torch.cuda.set_device(gpu_id)
    # os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    # generate occupancy gts for every moment
    #------------------------------------------------------------------
    # some settings
    voxel_size = config['voxel_size']
    pc_range = config['pc_range']
    occ_size = config['occ_size']
    # for moment_id, gts in moment2gts.items():
    for moment_id in tqdm.tqdm(moment_ids):
        # load GTs
        #------------------------------------------------------------
        gts = moment2gts[moment_id]
        moment_dir = os.path.join(args.raw_data_dir, moment_id)
        slam_moment_dir = os.path.join(args.raw_data_slam_dir, moment_id)
        print("--- moment id: {}".format(moment_id))
        print("--- number of annotated frames: {}".format(len(gts)))
        num_pcd_files = glob.glob(os.path.join(moment_dir, "lidar_points", "*.pcd"))
        print("--- number of all frames: {}".format(len(num_pcd_files)))

        # initialize related dir
        #---------------------------------------------------------------------------------------------
        # bbox calib pc pc_seman pose
        occ_moment_dir = os.path.join(args.data_dir, moment_id)
        if not os.path.exists(occ_moment_dir):
            os.makedirs(occ_moment_dir)
        else:
            npy_paths = glob.glob(os.path.join(occ_moment_dir, "*-NOCOMP.npy"))
            semantic_npy_paths = glob.glob(os.path.join(occ_moment_dir, "*-NOCOMP_semantic.npy"))
            if len(npy_paths) != 0 and len(semantic_npy_paths) == len(npy_paths): # todo: check exact number of semantic npy files
                continue
            else:
                shutil.rmtree(occ_moment_dir)
                os.makedirs(occ_moment_dir)


        # load Meta
        #---------------------------------------------------------
        meta_path = os.path.join(moment_dir, "meta.json")
        with open(meta_path) as f:
            meta = json.load(f)
        metas = dict()
        for frame_meta in meta:
            metas[frame_meta['lidar_timestamp']] = frame_meta
        print("--- number of frame metas: {}".format(len(metas)))
        
        # collect LiDAR sequence
        #-------------------------------------------------------------------------------
        dict_list, valid_gts, lidar_ego_pose0, lidar_calibrated_sensor0 = collect_moment_info(
            gts, moment_dir, slam_moment_dir, metas, config, invs_yaml, occ_moment_dir)
        gts = valid_gts

        if len(dict_list) == 0 or len(valid_gts) == 0 or \
            lidar_ego_pose0 is None or lidar_calibrated_sensor0 is None:
            print("ERROR: [ {} ]: No Valid GT!".format(moment_dir))
            continue
        
        # process infos across the whole moment
        #++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
        ################## concatenate all static scene segments  ########################
        lidar_pc_list = [lidar_dict['lidar_pc'] for lidar_dict in dict_list]
        lidar_pc = np.concatenate(lidar_pc_list, axis=1).T # [N, 4]

        # pc_save_path = os.path.join(
        #     occ_moment_dir, "{}_static_ego0.npy".format(moment_id))
        # np.save(pc_save_path, lidar_pc) 
        # pc_save_path = os.path.join(
        #     occ_moment_dir, "{}_static_ego0.pcd".format(moment_id))
        # write_pcd(pc_save_path, lidar_pc)
        # exit(-1)

        ################## concatenate all object segments (including non-key frames)  ########################
        object_token_zoo = []
        object_semantic = []
        for lidar_dict in dict_list:
            for i,object_token in enumerate(lidar_dict['object_tokens']):
                if object_token not in object_token_zoo:
                    if (lidar_dict['object_points_list'][i].shape[0] > 0):
                        object_token_zoo.append(object_token)
                        object_semantic.append(lidar_dict['converted_object_category'][i])
                    else:
                        continue
        print("--- object_token_zoo: {}".format(object_token_zoo))
        
        object_points_dict = {}
        for query_object_token in object_token_zoo:
            object_points_dict[query_object_token] = []
            for lidar_dict in dict_list:
                for i, object_token in enumerate(lidar_dict['object_tokens']):
                    if query_object_token == object_token:
                        object_points = lidar_dict['object_points_list'][i]
                        if object_points.shape[0] > 0:
                            object_points = object_points[:,:3] - lidar_dict['gt_bbox_3d'][i][:3]
                            rots = lidar_dict['gt_bbox_3d'][i][6]
                            Rot = Rotation.from_euler('z', -rots, degrees=False)
                            rotated_object_points = Rot.apply(object_points) # object points [N, 3]
                            object_points_dict[query_object_token].append(rotated_object_points)
                    else:
                        continue
            object_points_dict[query_object_token] = np.concatenate(object_points_dict[query_object_token],
                                                            axis=0) # [N, 3]

        object_points_vertice = []
        for key in object_points_dict.keys():
            point_cloud = object_points_dict[key]
            object_points_vertice.append(point_cloud[:,:3])
        
        
        # generate occ
        #-------------------------------------------------------------
        i = 0
        # len(dict_list) may not equal to len(gts), 
        # because some elements of gts is parsed as None
        while int(i) < len(gts):  # Assuming the sequence does not have more than 10000 frames
            if i >= len(dict_list):
                print('finish scene!')
                break
            lidar_dict = dict_list[i]
            pc_file_name = os.path.basename(lidar_dict["pc_file_name"])
            ################## convert the static scene to the target coordinate system ##############
            lidar_calibrated_sensor = lidar_dict['lidar_calibrated_sensor']
            lidar_ego_pose = lidar_dict['lidar_ego_pose']
            lidar_pc_i = lidar_to_world_to_lidar(lidar_pc.copy(),
                lidar_calibrated_sensor0.copy(), lidar_ego_pose0.copy(),
                lidar_calibrated_sensor, lidar_ego_pose)
            point_cloud = lidar_pc_i.points.T[:,:3]
            if args.with_semantic:        
                point_cloud_with_semantic = lidar_pc_i.points.T[:,:4]

            gt_bbox_3d = lidar_dict['gt_bbox_3d']
            locs = gt_bbox_3d[:,0:3]
            dims = gt_bbox_3d[:,3:6]
            rots = gt_bbox_3d[:,6:7] # [N, 1]

            ################## bbox placement ##############
            object_points_list = []
            object_semantic_list = []
            for j, object_token in enumerate(lidar_dict['object_tokens']):
                for k, object_token_in_zoo in enumerate(object_token_zoo):
                    if object_token==object_token_in_zoo:
                        points = object_points_vertice[k]
                        Rot = Rotation.from_euler('z', rots[j], degrees=False)
                        rotated_object_points = Rot.apply(points)
                        points = rotated_object_points + locs[j]
                        if points.shape[0] >= 5:
                            # [b, num_point, num_box]
                            points_in_boxes = points_in_boxes_cpu(torch.from_numpy(points[:, :3][np.newaxis, :, :]),
                                                                torch.from_numpy(gt_bbox_3d[j:j+1][np.newaxis, :]))
                            points = points[points_in_boxes[0,:,0].bool()]

                        object_points_list.append(points)
                        semantics = np.ones_like(points[:,0:1]) * object_semantic[k]
                        object_semantic_list.append(np.concatenate([points[:, :3], semantics], axis=1))
            
            ############## concate into whole scene in single lidar frame #################
            try: # avoid concatenate an empty array
                temp = np.concatenate(object_points_list)
                scene_points = np.concatenate([point_cloud, temp]) # background and foreground
            except:
                scene_points = point_cloud

            if args.with_semantic:
                try:
                    temp = np.concatenate(object_semantic_list)
                    scene_semantic_points = np.concatenate([point_cloud_with_semantic, temp])

                    # pc_save_path = os.path.join(
                    #     occ_moment_dir, "{}_scene.npy".format(pc_file_name[:-4]))
                    # np.save(pc_save_path, scene_semantic_points)
                except:
                    scene_semantic_points = point_cloud_with_semantic

            ################## remain points with a spatial range ##############
            mask = (scene_points[:, 0] > pc_range[0]) & (scene_points[:, 0] < pc_range[3]) \
                & (scene_points[:, 1] > pc_range[1]) & (scene_points[:, 1] < pc_range[4]) \
                & (scene_points[:, 2] > pc_range[2]) & (scene_points[:, 2] < pc_range[5])
            scene_points = scene_points[mask]

            if args.to_mesh and not args.whole_scene_to_mesh:
                ################## get mesh via Possion Surface Reconstruction ##############
                point_cloud_original = o3d.geometry.PointCloud()
                with_normal2 = o3d.geometry.PointCloud()
                point_cloud_original.points = o3d.utility.Vector3dVector(scene_points[:, :3])
                with_normal = preprocess(point_cloud_original, config)
                with_normal2.points = with_normal.points
                with_normal2.normals = with_normal.normals
                mesh, _ = create_mesh_from_map(
                    None, config['depth'], config['n_threads'],
                    config['min_density'], with_normal2)
                scene_points = np.asarray(mesh.vertices, dtype=float)
            
                ################## remain points with a spatial range ##############
                # print(pc_range[0], pc_range[3])
                mask = (scene_points[:, 0] > pc_range[0]) & (scene_points[:, 0] < pc_range[3]) \
                    & (scene_points[:, 1] > pc_range[1]) & (scene_points[:, 1] < pc_range[4]) \
                    & (scene_points[:, 2] > pc_range[2]) & (scene_points[:, 2] < pc_range[5])
                scene_points = scene_points[mask]

            ################## convert points to voxels ##############
            pcd_np = scene_points.copy().astype(np.float64)
            pcd_np[:, 0] = (pcd_np[:, 0] - pc_range[0]) / voxel_size[0]
            pcd_np[:, 1] = (pcd_np[:, 1] - pc_range[1]) / voxel_size[1]
            pcd_np[:, 2] = (pcd_np[:, 2] - pc_range[2]) / voxel_size[2]
            pcd_np = np.floor(pcd_np).astype(int) # max integer <= x

            voxel = np.zeros(occ_size)
            try:
                # IndexError: index 600 is out of bounds for axis 0 with size 600
                voxel[pcd_np[:, 0], pcd_np[:, 1], pcd_np[:, 2]] = 1 # background and foregroud
            except Exception as e:
                print(e)
                print(scene_points.dtype)
                print("--- voxel index x: {}, {}".format(pcd_np[:, 0].min(), pcd_np[:, 0].max()))
                print("--- voxel index y: {}, {}".format(pcd_np[:, 1].min(), pcd_np[:, 1].max()))
                print(scene_points[:, 1].min(), scene_points[:, 1].max())
                print(pc_range[1], pc_range[4], voxel_size[1])
                print((scene_points[:, 1].max() - pc_range[1]) / voxel_size[1])
                print(type((scene_points[:, 1].max() - pc_range[1]) / voxel_size[1]))
                print(np.floor((scene_points[:, 1].max() - pc_range[1]) / voxel_size[1]))
                print(((scene_points[:, 1] - pc_range[1]) / voxel_size[1]).max())
                print(((scene_points[:, 1] - pc_range[1]) / voxel_size[1]).dtype)
                print(np.floor(((scene_points[:, 1] - pc_range[1]) / voxel_size[1]).max()))
                print("--- voxel index z: {}, {}".format(pcd_np[:, 2].min(), pcd_np[:, 2].max()))
                exit(-1)

            ################## convert voxel coordinates to LiDAR system  ##############
            gt_ = voxel
            x = np.linspace(0, gt_.shape[0] - 1, gt_.shape[0])
            y = np.linspace(0, gt_.shape[1] - 1, gt_.shape[1])
            z = np.linspace(0, gt_.shape[2] - 1, gt_.shape[2])
            X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
            # [gt_.shape[0], gt_.shape[1], gt_.shape[2], 3]
            vv = np.stack([X, Y, Z], axis=-1)
            fov_voxels = vv[gt_ > 0] # why not use np.where((voxel > 0)) to get indices
            # fov_voxels[:, :3] = (fov_voxels[:, :3] + 0.5) * voxel_size
            fov_voxels[:, 0] = (fov_voxels[:, 0] + 0.5) * voxel_size[0]
            fov_voxels[:, 1] = (fov_voxels[:, 1] + 0.5) * voxel_size[1]
            fov_voxels[:, 2] = (fov_voxels[:, 2] + 0.5) * voxel_size[2]
            fov_voxels[:, 0] += pc_range[0]
            fov_voxels[:, 1] += pc_range[1]
            fov_voxels[:, 2] += pc_range[2]        

            if args.with_semantic:
                ################## remain points with a spatial range  ##############
                mask = (scene_semantic_points[:, 0] > pc_range[0]) & (scene_semantic_points[:, 0] < pc_range[3]) \
                & (scene_semantic_points[:, 1] > pc_range[1]) & (scene_semantic_points[:, 1] < pc_range[4]) \
                & (scene_semantic_points[:, 2] > pc_range[2]) & (scene_semantic_points[:, 2] < pc_range[5])
                scene_semantic_points = scene_semantic_points[mask]
                
                if i == 0:
                    pc_save_path = os.path.join(
                            occ_moment_dir, "{}_scene_crop.npy".format(pc_file_name[:-4]))
                    np.save(pc_save_path, scene_semantic_points)
                
                ################## Nearest Neighbor to assign semantics ##############
                # if 3d surface reconstruction is used , then fov_voxels are dense
                dense_voxels = fov_voxels # [N, 3], fov_voxels have been converted to Lidar system
                sparse_voxels_semantic = scene_semantic_points # [M, 4]

                x = torch.from_numpy(dense_voxels).cuda().unsqueeze(0).float() # [1, N, 3]
                y = torch.from_numpy(sparse_voxels_semantic[:,:3]).cuda().unsqueeze(0).float() # [1, M, 3]
                d1, d2, idx1, idx2 = chamfer.forward(x,y) # [1, N], [1, M], [1, N], [1, M]
                indices = idx1[0].cpu().numpy()


                dense_semantic = sparse_voxels_semantic[:, 3][np.array(indices)]
                dense_voxels_with_semantic = np.concatenate([fov_voxels, dense_semantic[:, np.newaxis]], axis=1) # [N, 4]

                # to voxel coordinate
                pcd_np = dense_voxels_with_semantic
                pcd_np[:, 0] = (pcd_np[:, 0] - pc_range[0]) / voxel_size[0]
                pcd_np[:, 1] = (pcd_np[:, 1] - pc_range[1]) / voxel_size[1]
                pcd_np[:, 2] = (pcd_np[:, 2] - pc_range[2]) / voxel_size[2]
                dense_voxels_with_semantic = np.floor(pcd_np).astype(int)

                pc_save_path = os.path.join(
                    occ_moment_dir, "{}_semantic.npy".format(pc_file_name[:-4]))
                np.save(pc_save_path, dense_voxels_with_semantic)
            
            i = i + 1
    return


def check_finish(data_dir, raw_data_slam_dir, moment_id):
    """"""
    # slam_moment_dir = os.path.join(raw_data_slam_dir, moment_id)
    # # check slam_moment_dir
    # num_pcd_files = len(glob.glob(os.path.join(slam_moment_dir, "lidar_points_slam", "*.pcd")))
    # num_pose_files = len(glob.glob(os.path.join(slam_moment_dir, "ego_pose_slam", "*.txt")))
    # assert num_pcd_files == num_pose_files, \
    #     "ERROR: [ {} ]: number of pcd files is not equal to number of ego pose files!".format(
    #         slam_moment_dir)
    
    # check occ_moment_dir
    #---------------------------------------------------------------------------------
    occ_moment_dir = os.path.join(data_dir, moment_id)
    finish = False
    if os.path.exists(occ_moment_dir):
        num_occ_paths = len(glob.glob(os.path.join(occ_moment_dir, "*-NOCOMP.npy")))
        num_semantic_occ_paths = len(glob.glob(os.path.join(occ_moment_dir, "*-NOCOMP_semantic.npy")))
        crop_scene_paths = glob.glob(os.path.join(occ_moment_dir, "*-NOCOMP_scene_crop.npy"))
        # judge whether has been done
        if num_occ_paths != 0 and num_occ_paths == num_semantic_occ_paths:
            finish = True
    return finish


def main(args):
    """"""
    # initialize save dir
    #---------------------------------------
    if not os.path.exists(args.data_dir):
        os.makedirs(args.data_dir)
    
    # load settings
    #----------------------------------------------------
    # load config
    with open(args.config_path, 'r') as f:
        config = yaml.safe_load(f)
    # load label map
    with open(args.label_mapping, 'r') as f:
        invs_yaml = yaml.safe_load(f)
    invs_yaml['labels_reverse'] = dict(
        [(v, k) for k, v in invs_yaml['labels'].items()])
    invs_yaml['labels_occ_reverse'] = dict(
        [(v, k) for k, v in invs_yaml['labels_occ'].items()])

    # load gts
    #---------------------------------------------------
    slam_moment_ids = os.listdir(args.raw_data_slam_dir)
    finished_moment_ids = os.listdir(args.data_dir)
    moment_ids = list(set(slam_moment_ids) - set(finished_moment_ids))
    # moment_ids = ["741cfdd5-e0c6-468a-80c5-d00479abb57e"]
    # moment_ids = os.listdir(args.raw_data_slam_dir)
    
    moment_ids = sorted(moment_ids)
    print("--- number of moment ids in raw_data_slam_dir: {}".format(len(moment_ids)))
    print("--- five head moment ids: \n", moment_ids[:5])
    
    unfinished_moment_ids = []
    for moment_id in tqdm.tqdm(moment_ids):
        occ_moment_dir = os.path.join(args.data_dir, moment_id)
        if not os.path.exists(occ_moment_dir):
            unfinished_moment_ids.append(moment_id)
        else:
            if check_finish(args.data_dir, args.raw_data_slam_dir, moment_id):
                print("INFO: [ {} ]: OCC Already Exists!".format(moment_id))
            else:
                print("INFO: [ {} ]: Unfinished!".format(moment_id))
                shutil.rmtree(occ_moment_dir) # clean
                unfinished_moment_ids.append(moment_id)
    print("--- number of unfinished moment ids: {}".format(len(unfinished_moment_ids)))
    
    # load gts
    moment2gts = dict()
    for moment_id in tqdm.tqdm(unfinished_moment_ids):
        # Load GTs of moment
        gt_moment_path = os.path.join(args.gt_data_dir,
            "labels_rbs-rbszv_smooth_numpts-cx-refine_withvelo", "{}.json".format(moment_id))
        if not os.path.exists(gt_moment_path):
            raise Exception("ERROR: [ {} ]: Not Exist!".format(gt_moment_path))
        with open(gt_moment_path) as f:
            gts = json.load(f)
        moment2gts[moment_id] = sorted(gts, 
            key=lambda gt: float(gt["timestamp"]))
    print("--- number of moments with gts: {}".format(len(moment2gts)))

    moment_lens = [len(moment2gts[mmt]) for mmt in moment2gts]
    statistics = Counter(moment_lens)
    print("--- statistics of moment's lengths' frequency: ")
    print(statistics)
    print("\n")
    
    # multiprocessing: consuming
    #----------------------------------------------------------------------
    gpu_ids = list(map(int, args.gpu_ids.split(",")))
    moment_ids = list(moment2gts.keys()) #

    split = len(moment_ids) // args.n_proc
    p_list = []
    for i in range(args.n_proc):
        if i < args.n_proc - 1:
            moment_ids_split = moment_ids[i*split: (i+1)*split]
        else:
            moment_ids_split = moment_ids[i*split:]
        p = multiprocessing.Process(
            target=process,
            args=(i, gpu_ids[i%len(gpu_ids)], args, config, invs_yaml, moment_ids_split, moment2gts))
        p.start()
        print(f"ID of process p{i}: {p.pid}, {len(moment_ids_split)} moments")
        p_list.append(p)

    for p in p_list:
        p.join()
    
    return

#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
if __name__ == '__main__':
    multiprocessing.set_start_method('forkserver')

    main(parse_args())
