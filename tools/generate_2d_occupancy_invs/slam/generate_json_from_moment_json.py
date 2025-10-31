# -*- coding: utf-8 -*-
# @author: Jiang Wei
# @date: 2023/06/09
#**************************************************************************************
import os, json, glob, shutil, tqdm, argparse, pickle, copy
import numpy as np

import multiprocessing

from collections import Counter
from datetime import datetime

#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def parse_args():
    """"""
    parser = argparse.ArgumentParser(
        description="Refine and Project Lidar GTs of Lane",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    #----------------------------------------------------------------------------------------------------------------------------
    parser.add_argument(
        "--raw_data_dir", type=str, default=r"/mnt/exterior-perception-cpfs/training_data/innovusion_add_wide/raw_data", help=""
    )
    parser.add_argument(
        "--gt_data_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/SurroundOcc/data/bev_data_202310/train/small_objects/sm_inv-front_3919", help=""
    )
    parser.add_argument(
        "--template_path", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/SurroundOcc/tools/generate_2d_occupancy_invs/slam/1671524801500271616.json", help=""
    )

    # multi_processing
    parser.add_argument(
        "--n_proc", type=int, default=1, help="number of processing"
    )
    return parser.parse_args()

#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def check_nan(x):
    """"""
    if isinstance(x, str):
        return x
    else:
        return 'NaN' if np.isnan(x) else x


def process(proc_ordinal, args, moment_ids, template):
    """"""
    # process template
    gt_template = copy.deepcopy(template)
    gt_object_template = copy.deepcopy(template["frameAnnotations"][1]["objects"][0])
    gt_template["frameAnnotations"][1]["objects"] = []

    for moment_id in tqdm.tqdm(moment_ids):
        # moment_id = "001cecc5-6aec-4515-bd00-df3aa77b949d"
        # Load GTs of moment
        gt_moment_path = os.path.join(args.gt_data_dir,
            "labels", "{}.json".format(moment_id))
        if not os.path.exists(gt_moment_path):
            raise Exception("ERROR: [ {} ]: Not Exist!".format(gt_moment_path))
        with open(gt_moment_path) as f:
            gts = json.load(f)
        
        #-------------------------------------------------------------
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

        #----------------------------------------------------------
        for gt in gts:
            gt_dict = copy.deepcopy(gt_template)

            timestamp = gt["timestamp"]
            for object_gt in gt["labels"]:
                gt_object_dict = copy.deepcopy(gt_object_template)

                gt_object_dict["trackId"] =  check_nan(object_gt["track_id"])
                gt_object_dict["category"] =  check_nan(object_gt["category"])
                gt_object_dict["bbox3d"]["extension"]["x"] =  check_nan(object_gt["ext_x"])
                gt_object_dict["bbox3d"]["extension"]["y"] =  check_nan(object_gt['ext_y'])
                gt_object_dict["bbox3d"]["extension"]["z"] =  check_nan(object_gt['ext_z'])
                gt_object_dict["bbox3d"]["pose"]["translation"]["x"] =  check_nan(object_gt["cx"])
                gt_object_dict["bbox3d"]["pose"]["translation"]["y"] =  check_nan(object_gt["cy"])
                gt_object_dict["bbox3d"]["pose"]["translation"]["z"] =  check_nan(object_gt["cz"])
                gt_object_dict["bbox3d"]["pose"]["rotationEuler"]["z"] =  check_nan(object_gt["yaw"])

                gt_object_dict["motion"]["velocity"]["x"] =  check_nan(object_gt["velocity"][0])
                gt_object_dict["motion"]["velocity"]["y"] =  check_nan(object_gt["velocity"][1])
                gt_object_dict["motion"]["velocity"]["z"] =  check_nan(object_gt["velocity"][2])

                gt_object_dict["initTimestamp"] = datetime.fromtimestamp(int(timestamp) / 1e9).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

                gt_dict["frameAnnotations"][1]["objects"].append(gt_object_dict)
            # write json file
            save_json_path = os.path.join(json_dir, "{}.json".format(timestamp))
            with open(save_json_path, "w") as f:
                json.dump(gt_dict, f)
    return



def main(args):
    """"""
    # parse moment ids
    #------------------------------------------
    gt_list_file_path = os.path.join(args.gt_data_dir, "train.list")
    moment_ids = []
    with open(gt_list_file_path) as f:
        for line in f: # 3435 moments
            moment_id = line.strip()
            if len(moment_id) != 36 or moment_id.count('-') != 4:
                print("ERROR: [ {} ]: Wrong Moment ID Format!".format(moment_id))
                continue
            moment_ids.append(moment_id)
    raw_moment_ids = [moment_id 
        for moment_id in os.listdir(args.raw_data_dir)
        if len(moment_id) == 36 and moment_id.count('-') == 4]
    
    moment_ids = sorted(set(moment_ids) & set(raw_moment_ids))
    print("--- number of moment ids: {}".format(len(moment_ids)))
    print(moment_ids[:5])
    # moment_ids = ["1a7ea4bc-4f8f-4d64-a020-4e4229110479"]

    # Load template
    #------------------------------------------------------------
    with open(args.template_path, "r") as f:
        template = json.load(f)
    
    # multiprocessing: consuming
    #----------------------------------------------------------------------
    split = len(moment_ids) // args.n_proc
    p_list = []
    for i in range(args.n_proc):
        if i < args.n_proc - 1:
            moment_ids_split = moment_ids[i*split: (i+1)*split]
        else:
            moment_ids_split = moment_ids[i*split:]
        p = multiprocessing.Process(
            target=process,
            args=(i, args, moment_ids_split, template))
        p.start()
        print(f"ID of process p{i}: {p.pid}")
        p_list.append(p)

    for p in p_list:
        p.join()
    
    return

#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
if __name__ == '__main__':
    main(parse_args())