import os, json, glob, shutil, tqdm, argparse

import multiprocessing
#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def parse_args():
    """"""
    parser = argparse.ArgumentParser(
        description="",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    #----------------------------------------------------------------------------------------------------------------------------
    parser.add_argument(
        "--raw_data_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/centerpoint/data/inceptio_lidar/raw_data_v2", help=""
    )
    parser.add_argument(
        "--gt_data_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/SurroundOcc/data/fullFov_anno_3435", help=""
    )
    parser.add_argument(
        "--save_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/SurroundOcc/data/raw_data_v2_chariot", help=""
    )
    # multi_processing
    parser.add_argument(
        "--n_proc", type=int, default=16, help="number of processing"
    )
    return parser.parse_args()


def process(proc_ordinal, args, moment_ids):
    """"""
    for moment_id in tqdm.tqdm(moment_ids):
        save_moment_dir = os.path.join(args.save_dir, moment_id)
        # dense pose file
        dense_path_json_path = os.path.join(
            save_moment_dir, "parsed", "localization_result.json")
        # sensor_factory_calibration.yaml
        calib_yaml_path = os.path.join(
            save_moment_dir, "calibration", "sensor_factory_calibration.yaml")
        
        if os.path.exists(save_moment_dir):
            if os.path.exists(dense_path_json_path) and \
                os.path.exists(calib_yaml_path):
                continue
            else:
                shutil.rmtree(save_moment_dir)

        cmd = "/mnt/luci-nas/jiangwei/bin/chariot download -y -f --output=json \
            --include=localization_result \
            --exclude-prefix=config \
            --output-dir={} \
            moments {}".format(save_moment_dir, moment_id)
        print(cmd)
        
        state = os.system(cmd)
        if state != 0:
            print("ERROR: [ {} ]: Not Finished!".format(moment_id))
            shutil.rmtree(save_moment_dir)
        
        # process dense pose file
        #--------------------------------------------
        # save_moment_dir_tmp = save_moment_dir + "_tmp"
        # os.makedirs(save_moment_dir_tmp)
        
        # shutil.copy(
        #     os.path.join(save_moment_dir, "parsed", "localization_result.json"),
        #     save_moment_dir_tmp)
        # shutil.rmtree(save_moment_dir)
        # os.rename(save_moment_dir_tmp, save_moment_dir)
        
        
        
        # break
    return


def main(args):
    """"""
    # parse moment ids
    #------------------------------------------
    gt_list_file_path = os.path.join(args.gt_data_dir, "mmts_hasAll.list")
    with open(gt_list_file_path) as f:
        moment_ids = f.read().strip().split("\n") # 3435 moments
    moment_ids = sorted(moment_ids)
    print("--- number of moment ids: {}".format(len(moment_ids)))
    print(moment_ids[:5])

    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)
    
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
            args=(i, args, moment_ids_split))
        p.start()
        print(f"ID of process p{i}: {p.pid}")
        p_list.append(p)

    for p in p_list:
        p.join()
    

    return
        

#+++++++++++++++++++++++++++++++++++++++++++++++++
if __name__ == "__main__":
    main(parse_args())
    