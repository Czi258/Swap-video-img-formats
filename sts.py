import torch
import cv2
import os, sys
import numpy as np
import random
from tqdm import tqdm
import torch.nn.functional as F
import matplotlib.pyplot as plt

### parameters 
adc_bit_prec = 8
digital_type = torch.int8 if adc_bit_prec <= 8 else torch.int16 if adc_bit_prec <= 16 else torch.int32 if adc_bit_prec <= 24 else torch.float32
cop_cone_skip = 25 # the interval of RGB generation 
threshold = 0.05
# threshold = 0.05 # threshold for quantization, you can change it to a larger value, like 0.1, 0.2, etc.

td_num = 0
sdl_num = 0
sdr_num = 0
def push_to_fifo(tensor, x):
    """push to fifo, depth = self defined

    Args:
        tensor (torch.tensor): fifo tensor
        x (torch.tensor): new data

    Returns:
       torch.tensor : new fifo tensor
    """
    return torch.cat((tensor[1:], x))

def visualize_diff(diff_out, vis_gain, color='rg'):
    """diff data visualization

    Args:
        diff_out (_type_): _description_
        vis_gain (_type_): _description_
        color (str, optional): _description_. Defaults to 'rg'.

    Returns:
        _type_: _description_
    """
    height, width = diff_out.shape
   
    if color == 'rg' or color == 'rgwb':
        diff = (diff_out.astype(np.int32) * vis_gain).clip(min=-255, max=255)
        diff_vis = np.zeros((height, width, 3), dtype=np.uint8)
        diff_pos = diff * (diff > 0)
        diff_neg = -diff * (diff < 0)    
        diff_vis[..., 0] = diff_pos.astype(np.uint8)
        diff_vis[..., 1] = diff_neg.astype(np.uint8)

        return diff_vis

    elif color == 'gray':
        diff_vis = np.zeros((height, width), dtype=np.uint8)
        diff = (diff_out.astype(np.int32) * vis_gain).clip(min=-127, max=127)
        diff = diff + 127
        #diff = diff 
        diff_vis = diff.astype(np.uint8)
        return diff_vis
 
def diff_quant(diff, th):
    max_digi_num = 2 ** (adc_bit_prec- 1)
    lin_lsb = 1.0 / max_digi_num
    diff_th = (diff - th) * (diff > th) + (diff + th) * (diff < -th)
    diff_quantized = diff_th / lin_lsb
    diff_quantized = diff_quantized.clip(min=-max_digi_num, max=max_digi_num)
    diff_quantized = diff_quantized.ceil() * (diff > 0) + diff_quantized.floor() * (diff < 0)
    diff_quantized = diff_quantized.char() if digital_type == torch.int8 \
        else diff_quantized.short() if digital_type == torch.int16 \
        else diff_quantized.int() if digital_type == torch.int32 \
        else diff_quantized

    return diff_quantized

def diff_response(pix_v_out, threshold, sim_cnt, device):
    '''
    :param pix_v_out, original input, please convert to float: 3D tensor, [2, H, W]
    :param threshold: dict, {'td': float, 'sd': float}
    :param sim_cnt: int, simulation counter, the number of frames simulated
    :param device: torch.device, cuda or cpu
    :return: td_quantized, sdl_quant, sdr_quant
    '''
    assert pix_v_out.shape[0] >= 2
    td_th = threshold['td']
    if sim_cnt == 0 :
        x_s, y_s = int(random.uniform(1,5)),int(random.uniform(1,5))
        response_org = pix_v_out[1, :, :].cpu().numpy()
        matShift = np.float32([[1,0,x_s],[0,1,y_s]])
        response_shift = cv2.warpAffine(response_org, matShift,(response_org.shape[1],response_org.shape[0]))
        torch_tensor = torch.from_numpy(response_shift)

        response_shift = torch_tensor.to(device)#torch.FloatTensor(response_shift, device=device)
        temp_diff = response_shift - pix_v_out[1, :, :]
    else:
        temp_diff = pix_v_out[1, :, :] - pix_v_out[0, :, :]
   # get quantized TD
    td_quantized = diff_quant(temp_diff, td_th)
    
    ### SD
    sd_th = threshold['sd']
    sd_cal = pix_v_out[-1, :, :]
    sdl = torch.zeros_like(sd_cal)
    sdr = torch.zeros_like(sd_cal)
    sdl_proc =  sd_cal[1:, :]- sd_cal[:-1, :]
    sdl_proc[1::2, :] = -sdl_proc[1::2, :]
    sdl[:-1, :] = sdl_proc
    #sdr_cal = sd_cal[1:, :-1] - sd_cal[-1:, :1]
    interleved_sd = torch.zeros(size=(sd_cal.shape[0], sd_cal.shape[1]-1), dtype=sd_cal.dtype)
    interleved_sd[0::2] = sd_cal[0::2, 1:]
    interleved_sd[1::2] = sd_cal[1::2, :-1]
    sdr_proc = interleved_sd[1:, :] - interleved_sd[:-1, :]
    sdr_proc[1::2, :] = -sdr_proc[1::2, :]
    sdr[:-1, :-1] = sdr_proc
   # get quantized SD left and right
    sdl_quant = diff_quant(sdl, sd_th)
    sdr_quant = diff_quant(sdr, sd_th)

    rod_height, rod_width = sdl_quant.shape  # 从sdl_quant获取当前尺寸
    sd_quant = torch.zeros(size=(rod_height, rod_width * 2), dtype=sd_cal.dtype, device=device)
    sd_quant[:, 0::2] = sdl_quant
    sd_quant[:, 1::2] = sdr_quant
    # np.save("test.npy", sd_quant)

    # sd_quant = torch.zeros(size=(160,160), dtype=sd_cal.dtype)
    # sd_quant = sdl_quant.cpu()
    # np.save("test1.npy", sd_quant)

    for i in range(td_quantized.shape[0]):
        for j in range(td_quantized.shape[1]):
            if td_quantized[i, j] != 0:
                global td_num
                td_num += 1
            if sdl_quant[i, j] != 0:
                global sdl_num
                sdl_num += 1
            if sdr_quant[i, j] != 0:
                global sdr_num
                sdr_num += 1
    # global td_num, sdl_num, sdr_num
    # td_num  += np.count_nonzero(td_quantized)
    # sdl_num += np.count_nonzero(sdl_quant)
    # sdr_num += np.count_nonzero(sdr_quant)

    return td_quantized, sdl_quant, sdr_quant, sd_quant

# def run_sim(datapath,sensor_width, sensor_height,  device, display = False, saved = False):
def run_sim(datapath,sensor_width, sensor_height,  device, start=0, length=None, display = False, saved = False):
    # assum you have a png, 8bit rgb dataset，current dataset sensor_width = 640 sensor_height = 320
    # if use some other dataset, please write your own code
    flist = sorted(os.listdir(datapath))
    # 筛选支持的图片格式（避免非图片文件干扰）
    flist = [f for f in flist if f.endswith((".png", ".jpg"))]
    # 控制开始帧数：跳过前 start 帧
    if start > 0:
        flist = flist[start:]
    # 控制总帧数：只处理前 length 帧（None 则处理所有剩余帧）
    if length is not None and length > 0:
        flist = flist[:length]
   
    sim_cnt = 0
    rod_height = sensor_height // 2
    rod_width = sensor_width // 4
    rod_v_buf = torch.zeros(size=(2, rod_height, rod_width), dtype=torch.float32, device=device)

    for img_file in tqdm(flist):
        if img_file.endswith(".png") or img_file.endswith(".jpg"): # You can add more endings, liek .bmp, .tiff, etc.
            img = cv2.imread(os.path.join(datapath, img_file))
            img = cv2.resize(img, (sensor_width ,sensor_height))
            img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            img_gray_tensor = torch.FloatTensor(img_gray).to(device)
            if sim_cnt % cop_cone_skip == 0:
                rgb = torch.ShortTensor(img).to(device)
            img_diff_sim = img_gray_tensor / 255.0 # (将图片归一化到0~1之间)if you use 10bit, or higher precision img, please divide by the max value!
            
            # img_rod = cv2.resize(img_gray, (rod_height ,rod_width))
            # img_rod_tensor = torch.FloatTensor(img_rod).to(device)
            # etron_img_rod = img_rod_tensor / 255.0
            etron_img_rod = torch.zeros(size=(rod_height,rod_width), device=device)
            etron_img_bin =  (img_diff_sim[0::2, 0::2] + img_diff_sim[1::2, 0::2] + img_diff_sim[0::2, 1::2] + img_diff_sim[1::2, 1::2]) / 4
            etron_img_rod[0::2, :] = etron_img_bin[0::2, 0::2] #+ etron_img[1::4, 0::4] + etron_img[0::4, 1::4] + etron_img[1::4, 1::4]
            etron_img_rod[1::2, :] = etron_img_bin[1::2, 1::2]#etron_img[2::4, 2::4] + etron_img[3::4, 2::4] + etron_img[2::4, 3::4] + etron_img[3::4, 3::4]

            img_diff_sim = etron_img_rod.unsqueeze(0)
            rod_v_buf = push_to_fifo(rod_v_buf, img_diff_sim)
            td, sdl, sdr, sd = diff_response(rod_v_buf, {'td': threshold, 'sd': threshold}, sim_cnt, device)
            sim_cnt += 1
            
            if display:
                rgb_np = rgb.cpu().numpy().astype(np.uint8)
                td_np = td.cpu().numpy()
                sdl_np = sdl.cpu().numpy()
                sdr_np = sdr.cpu().numpy()
                sd_np = sd.cpu().numpy()
                td_np = visualize_diff(td_np, 8, color='gray')
                sdl_np = visualize_diff(sdl_np, 8, color='gray')
                sdr_np = visualize_diff(sdr_np, 8, color='gray')
                sd_np = visualize_diff(sd_np, 8, color='gray')
                # cv2.imshow("rgb", rgb_np)
                # cv2.imshow("td", td_np)
                # cv2.imshow("sdl", sdl_np)
                # cv2.imshow("sdr", sdr_np)
                cv2.imwrite("syn_single/output/td.png", td_np)
                cv2.imwrite("syn_single/output/sdl.png", sdl_np)
                cv2.imwrite("syn_single/output/sdr.png", sdr_np)
                cv2.imwrite("syn_single/output/sd.png", sd_np)
                etron_img_rod_np = etron_img_rod.cpu().numpy() * 255
                etron_img_rod_np = etron_img_rod_np.astype(np.uint8)
                # etron_img_bin_np = etron_img_bin.cpu().numpy() * 255
                # etron_img_bin_np = etron_img_bin_np.astype(np.uint8)
                
                # cv2.imshow("resized", cv2.resize(img_gray, (640, 320)))
                # cv2.imshow("Diff org", cv2.resize(etron_img_rod_np, (640, 640)))
                # cv2.imshow("Diff bin", cv2.resize(etron_img_bin_np, (640, 640)))
                # cv2.imshow("sdl", cv2.resize(sdl_np, (640, 640)))
                # cv2.imshow("sdr", cv2.resize(sdr_np, (640, 640)))
                cv2.waitKey(0)
            if saved:
                rgb_np = rgb.cpu().numpy().astype(np.uint8)
                td_np = td.cpu().numpy()
                sdl_np = sdl.cpu().numpy()
                sdr_np = sdr.cpu().numpy()
                sd_np = sd.cpu().numpy()
                td_np = visualize_diff(td_np, 8, color='gray')
                sdl_np = visualize_diff(sdl_np, 8, color='gray')
                sdr_np = visualize_diff(sdr_np, 8, color='gray')
                sd_np = visualize_diff(sd_np, 8, color='gray')
                # cv2.imwrite(f"dataset_tm/test/images/{img_file[:-4]}_td.jpg", td_np)
                # cv2.imwrite(f"dataset_tm/test/images/{img_file[:-4]}_sdl.jpg", sdl_np)
                # cv2.imwrite(f"dataset_tm/test/images/{img_file[:-4]}_sdr.jpg", sdr_np)
                cv2.imwrite(f"sts/灰色楼宇背景/{img_file[:-4]}.jpg", sd_np) # 保存结果


def display_sd():
    img = np.load("syn_single/test.npy")   # 读回来
    print(f"img shape is {img.shape}, and unique values are {np.unique(img)}")

    # # 扩展成 3 通道
    # img_3ch = np.stack([img, img, img], axis=0)  # (3, 160, 320)

    # # 保存为 .npy 文件
    # np.save("img_3ch.npy", img_3ch)
    # print("保存完成，shape:", img_3ch.shape)
    # plt.imshow(img.astype(np.uint8))  # 转成 uint8 再显示
    # plt.axis("off")
    # plt.savefig('test1.jpg') 
    
    # img_hwc = np.transpose(img_3ch, (1, 2, 0))
    cv2.imwrite("syn_single/test.jpg", img.astype(np.uint8))
    # cv2.imwrite("syn_single/test_3ch.jpg", img_hwc)

def draw_yolo_boxes(img_path, txt_path, class_names=None):
    # 读取图像
    img = cv2.imread(img_path)
    h, w = img.shape[:2]
    print(f"h is {h}, w is {w}, img shape is {img.shape}")
    
    # 读取标注
    with open(txt_path, "r") as f:
        lines = f.readlines()
    
    for line in lines:
        cls, x_center, y_center, bw, bh = map(float, line.split())
        cls = int(cls)
        
        # 转换成像素坐标
        x_center, y_center, bw, bh = x_center * w, y_center * h, bw * w, bh * h
        x1 = int(x_center - bw / 2)
        y1 = int(y_center - bh / 2)
        x2 = int(x_center + bw / 2)
        y2 = int(y_center + bh / 2)
        
        # 画矩形框
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # 写类别名字
        if class_names:
            label = class_names[cls]
        else:
            label = str(cls)
        cv2.putText(img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (0, 255, 0), 1, lineType=cv2.LINE_AA)
    
    return img

if __name__ == '__main__':
    # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # data_path = 'syn_single2/' 
    # sensor_width = 640
    # sensor_height = 320
    # display = False
    # saved = True
    # run_sim(data_path, sensor_width, sensor_height, device, display, saved)
    # print(f"threshold is {threshold}, and data path is {data_path}")
    # print(f"td_num: {td_num}, sdl_num: {sdl_num}, sdr_num: {sdr_num}")
    
    # 可视化图片
    # display_sd()

    # # 可视化标签
    # img_path = "syn_single/output/sd.png"   # RGB 图片路径
    # txt_path = "syn_single/test.txt"         # YOLO 标注文件
    # class_names = ["Person"]      # 类别名称（如果有多类，按顺序写）
    # out_img = draw_yolo_boxes(img_path, txt_path, class_names)
    # cv2.imwrite("syn_single/test_Labels.jpg", out_img)

    # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    device = torch.device('cpu')
    data_path = 'Video2imgs/灰色楼宇背景/' 
    sensor_width = 2688
    sensor_height = 1520
    display = False
    saved = True
    start = 2487  # 开始帧数（索引从 0 开始，10 表示跳过前 10 帧，从第 11 帧开始）
    length = 200  # 要处理的总帧数（None 表示处理所有剩余帧）
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"Using device: {device}")
    # print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    run_sim(data_path, sensor_width, sensor_height, device, start=start, length=length, display=display, saved=saved)
    print(f"threshold is {threshold}, and data path is {data_path}")
    print(f"td_num: {td_num}, sdl_num: {sdl_num}, sdr_num: {sdr_num}")