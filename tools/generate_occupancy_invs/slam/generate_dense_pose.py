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
        "--raw_data_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/centerpoint/data/inceptio_lidar/raw_data_invs", help=""
    )
    parser.add_argument(
        "--save_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/SurroundOcc/data/raw_data_invs_chariot", help=""
    )
    # multi_processing
    parser.add_argument(
        "--n_proc", type=int, default=48, help="number of processing"
    )
    return parser.parse_args()


def process(proc_ordinal, args, moment_ids):
    """"""
    for moment_id in tqdm.tqdm(moment_ids):
        PATH = os.path.join(args.save_dir, moment_id)
        # dense pose file
        dense_path_json_path = os.path.join(
            args.save_dir, moment_id, "parsed", "localization_result.json")
        # sensor_factory_calibration.yaml
        calib_yaml_path = os.path.join(
            args.save_dir, moment_id, "calibration", "sensor_factory_calibration.yaml")
        
        if os.path.exists(PATH):
            if os.path.exists(dense_path_json_path) and \
                os.path.exists(calib_yaml_path):
                continue
            else:
                shutil.rmtree(PATH)

        cmd = "/mnt/luci-nas/jiangwei/bin/chariot download -y -f --output=json \
            --include=localization_result \
            --exclude-prefix=config \
            --output-dir={} \
            moments {}".format(PATH, moment_id)
        print(cmd)
        
        state = os.system(cmd)
        if state != 0:
            print("ERROR: [ {} ]: Not Finished!".format(moment_id))
            shutil.rmtree(PATH)
        
        # process dense pose file
        #--------------------------------------------
        # PATH_tmp = PATH + "_tmp"
        # os.makedirs(PATH_tmp)
        
        # shutil.copy(
        #     os.path.join(PATH, "parsed", "localization_result.json"),
        #     PATH_tmp)
        # shutil.rmtree(PATH)
        # os.rename(PATH_tmp, PATH)
        
        
        
        # break
    return


def main(args):
    """"""
    # parse moment ids
    #------------------------------------------
    moment_ids = os.listdir(args.raw_data_dir)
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
    