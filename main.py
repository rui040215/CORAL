# main.py
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("OMP_NUM_THREADS", "4")

from config import RUN_DIR

import step1_preprocess_TS
import step2_preprocess_SS
import step3_residual_Model
import step4_element_PLSR
import step5_element_contant



if __name__ == "__main__":
    step1_preprocess_TS.run()
    step2_preprocess_SS.run()
    step3_residual_Model.run()
    step4_element_PLSR.run()
    step5_element_contant.run()


    print("全部完成，结果保存在：", RUN_DIR)