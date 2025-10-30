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
from datetime import datetime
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
        "--raw_data_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/centerpoint/data/inceptio_lidar/raw_data_invs", help=""
    )
    parser.add_argument(
        "--lidar_gt_pkl_path", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/centerpoint/data/inceptio_lidar/dataset/invs_v1.0/infos_val_veh_invs_v1.0_02sweeps_withvelo_filter_True.pkl", help=""
    )
    parser.add_argument(
        "--template_path", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/SurroundOcc/tools/generate_occupancy_invs/slam/1671524801500271616.json", help=""
    )

    # multi_processing
    parser.add_argument(
        "--n_proc", type=int, default=16, help="number of processing"
    )
    return parser.parse_args()

#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def process(proc_ordinal, args, moment_ids, moment2gts, template):
    """"""
    # process template
    gt_template = copy.deepcopy(template)
    gt_object_template = copy.deepcopy(template["frameAnnotations"][1]["objects"][0])
    gt_template["frameAnnotations"][1]["objects"] = []

    # process moments
    for moment_id in tqdm.tqdm(moment_ids):
        # load GTs
        #------------------------------------------------------------
        gts = moment2gts[moment_id]
        moment_dir = os.path.join(args.raw_data_dir, moment_id)
        json_dir = os.path.join(moment_dir, "2d_3d_bounding_box_{}".format("slam"))
        if os.path.exists(json_dir):
            json_paths = glob.glob(os.path.join(json_dir, "*.json"))
            if len(json_paths) == len(gts):
                continue
            else:
                shutil.rmtree(json_dir)
                os.makedirs(json_dir)
        else:
            os.makedirs(json_dir)
        for gt in gts:
            gt_dict = copy.deepcopy(gt_template)
            
            momnet_id, timestamp = gt['token'].split("/")
            for i in range(len(gt['gt_boxes'])):
                gt_object_dict = copy.deepcopy(gt_object_template)

                gt_object_dict["trackId"] = str(gt['gt_track_ids'][i].tolist())
                gt_object_dict["category"] = gt['gt_names'][i].tolist()
                gt_object_dict["bbox3d"]["extension"]["x"] = gt['gt_boxes'][i, 3].tolist()
                gt_object_dict["bbox3d"]["extension"]["y"] = gt['gt_boxes'][i, 4].tolist()
                gt_object_dict["bbox3d"]["extension"]["z"] = gt['gt_boxes'][i, 5].tolist()
                gt_object_dict["bbox3d"]["pose"]["translation"]["x"] = gt['gt_boxes'][i, 0].tolist()
                gt_object_dict["bbox3d"]["pose"]["translation"]["y"] = gt['gt_boxes'][i, 1].tolist()
                gt_object_dict["bbox3d"]["pose"]["translation"]["z"] = gt['gt_boxes'][i, 2].tolist()
                gt_object_dict["bbox3d"]["pose"]["rotationEuler"]["z"] = gt['gt_boxes'][i, -1].tolist()

                gt_object_dict["motion"]["velocity"]["x"] = gt['gt_boxes_velocity'][i, 0, 0].tolist()
                gt_object_dict["motion"]["velocity"]["y"] = gt['gt_boxes_velocity'][i, 0, 1].tolist()
                gt_object_dict["motion"]["velocity"]["z"] = gt['gt_boxes_velocity'][i, 0, 2].tolist()

                gt_object_dict["initTimestamp"] = datetime.fromtimestamp(int(timestamp) / 1e9).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

                gt_dict["frameAnnotations"][1]["objects"].append(gt_object_dict)
            # write json file
            save_json_path = os.path.join(json_dir, "{}.json".format(timestamp))
            with open(save_json_path, "w") as f:
                json.dump(gt_dict, f)
    return



def main(args):
    """"""
    # load gts
    #---------------------------------------------------
    with open(args.lidar_gt_pkl_path, "rb") as f:
        gts = pickle.load(f)
    print("--- number of gt elements(lidar frame): {}".format(len(gts)))
    
    # refactor into moment level
    moment2gts = dict()
    for gt in tqdm.tqdm(gts):
        moment_id, timestamp = gt['token'].split("/")
        if moment_id not in moment2gts:
            moment2gts[moment_id] = [gt]
        else:
            moment2gts[moment_id].append(gt)
    # sort each gt sequence by timestamp
    for moment_id in moment2gts:
        moment2gts[moment_id] = sorted(
            moment2gts[moment_id], 
            key=lambda gt: float(gt['token'].split("/")[1]))
    print("--- number of moments with gts: {}".format(len(moment2gts)))

    moment_lens = [len(moment2gts[m]) for m in moment2gts]
    statistics = Counter(moment_lens)
    print("--- statistics of moment's lengths' frequency: ")
    print(statistics)
    print("\n")

    # Load template
    #------------------------------------------------------------
    with open(args.template_path, "r") as f:
        template = json.load(f)
    
    # multiprocessing: consuming
    #----------------------------------------------------------------------
    moment_ids = list(moment2gts.keys()) #
    # moment_ids = ["1a7ea4bc-4f8f-4d64-a020-4e4229110479"]

    split = len(moment_ids) // args.n_proc
    p_list = []
    for i in range(args.n_proc):
        if i < args.n_proc - 1:
            moment_ids_split = moment_ids[i*split: (i+1)*split]
        else:
            moment_ids_split = moment_ids[i*split:]
        p = multiprocessing.Process(
            target=process,
            args=(i, args, moment_ids_split, moment2gts, template))
        p.start()
        print(f"ID of process p{i}: {p.pid}")
        p_list.append(p)

    for p in p_list:
        p.join()
    
    return

#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
if __name__ == '__main__':
    main(parse_args())