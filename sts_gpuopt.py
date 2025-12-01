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

# 使用torch的全局变量，避免CPU操作
td_num = torch.tensor(0, device='cuda')
sdl_num = torch.tensor(0, device='cuda') 
sdr_num = torch.tensor(0, device='cuda')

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
    # 使用torch操作替代条件判断
    diff_th = torch.where(diff > th, diff - th, 
                         torch.where(diff < -th, diff + th, 
                                    torch.zeros_like(diff)))    
    diff_quantized = diff_th / lin_lsb
    # 使用torch.clamp在GPU上操作
    diff_quantized = torch.clamp(diff_quantized, -max_digi_num, max_digi_num)

    # 使用torch的round操作
    diff_quantized = torch.where(diff > 0, torch.ceil(diff_quantized),
                            torch.where(diff < 0, torch.floor(diff_quantized),
                                        torch.zeros_like(diff_quantized)))
    # 类型转换
    if digital_type == torch.int8:
        diff_quantized = diff_quantized.char()
    elif digital_type == torch.int16:
        diff_quantized = diff_quantized.short()
    elif digital_type == torch.int32:
        diff_quantized = diff_quantized.int()    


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
        response_org = pix_v_out[1, :, :]
        
        # 使用torch的roll操作替代OpenCV的warpAffine
        response_shift = torch.roll(response_org, shifts=(y_s, x_s), dims=(0, 1))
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
    interleved_sd = torch.zeros(size=(sd_cal.shape[0], sd_cal.shape[1]-1), dtype=sd_cal.dtype, device=device)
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

    # 使用向量化操作统计非零元素 - 完全在GPU上
    global td_num, sdl_num, sdr_num
    td_num += torch.sum(td_quantized != 0)
    sdl_num += torch.sum(sdl_quant != 0)
    sdr_num += torch.sum(sdr_quant != 0)
    
    # global td_num, sdl_num, sdr_num
    # td_num  += np.count_nonzero(td_quantized)
    # sdl_num += np.count_nonzero(sdl_quant)
    # sdr_num += np.count_nonzero(sdr_quant)

    return td_quantized, sdl_quant, sdr_quant, sd_quant

def batch_image_processing(image_paths, sensor_width, sensor_height, device):
    '''
    批量处理图像 - 减少CPU-GPU传输次数
    '''
    batch_images = []
    
    for img_path in image_paths:
        img = cv2.imread(img_path)
        if img is None:
            continue
            
        img = cv2.resize(img, (sensor_width, sensor_height))
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        batch_images.append(img_gray)
    
    if not batch_images:
        return None
    
    # 一次性将整个batch传输到GPU
    batch_tensor = torch.from_numpy(np.array(batch_images)).float().to(device) / 255.0
    return batch_tensor   

def optimized_run_sim(datapath, sensor_width, sensor_height, device, start=0, length=None, display=False, saved=False, batch_size=4):
    """
    优化的运行函数 - 使用批处理和减少数据传输
    """
    flist = sorted(os.listdir(datapath))
    # 筛选支持的图片格式（避免非图片文件干扰）
    flist = [f for f in flist if f.endswith((".png", ".jpg"))]
    
    if start > 0:
        flist = flist[start:]
    if length is not None and length > 0:
        flist = flist[:length]
    
    sim_cnt = 0
    rod_height = sensor_height // 2
    rod_width = sensor_width // 4
    
    # 预分配GPU内存
    rod_v_buf = torch.zeros(size=(2, rod_height, rod_width), dtype=torch.float32, device=device)
    
    # 分批处理
    for batch_start in tqdm(range(0, len(flist), batch_size)):
        batch_files = flist[batch_start:batch_start + batch_size]
        batch_paths = [os.path.join(datapath, f) for f in batch_files]
        
        # 批量处理图像
        batch_tensor = batch_image_processing(batch_paths, sensor_width, sensor_height, device)
        if batch_tensor is None:
            continue
        
        for i in range(len(batch_files)):
            img_gray_tensor = batch_tensor[i]
            
            if sim_cnt % cop_cone_skip == 0:
                # 只在需要时处理RGB
                img = cv2.imread(batch_paths[i])
                img = cv2.resize(img, (sensor_width, sensor_height))
                rgb = torch.ShortTensor(img).to(device)
            
            # ROD处理 - 完全在GPU上
            etron_img_rod = torch.zeros(size=(rod_height, rod_width), device=device)
            etron_img_bin = (img_gray_tensor[0::2, 0::2] + img_gray_tensor[1::2, 0::2] + 
                           img_gray_tensor[0::2, 1::2] + img_gray_tensor[1::2, 1::2]) / 4
            etron_img_rod[0::2, :] = etron_img_bin[0::2, 0::2]
            etron_img_rod[1::2, :] = etron_img_bin[1::2, 1::2]
            
            img_diff_sim = etron_img_rod.unsqueeze(0)
            rod_v_buf = push_to_fifo(rod_v_buf, img_diff_sim)
            td, sdl, sdr, sd = diff_response(rod_v_buf, {'td': threshold, 'sd': threshold}, sim_cnt, device)
            sim_cnt += 1
            
            # 显示和保存逻辑保持不变
            if display or saved:
                process_outputs(rgb, td, sdl, sdr, sd, etron_img_rod, batch_files[i], display, saved)

def process_outputs(rgb, td, sdl, sdr, sd, etron_img_rod, img_file, display, saved):
    """处理输出，减少重复的CPU-GPU传输"""
    if display or saved:
        # 一次性将所有张量移到CPU
        with torch.no_grad():
            rgb_np = rgb.cpu().numpy().astype(np.uint8)
            td_np = td.cpu().numpy()
            sdl_np = sdl.cpu().numpy()
            sdr_np = sdr.cpu().numpy()
            sd_np = sd.cpu().numpy()
            etron_img_rod_np = (etron_img_rod.cpu().numpy() * 255).astype(np.uint8)
        
        if display:
            # 显示逻辑
            td_vis = visualize_diff(td_np, 8, color='gray')
            sdl_vis = visualize_diff(sdl_np, 8, color='gray')
            sdr_vis = visualize_diff(sdr_np, 8, color='gray')
            sd_vis = visualize_diff(sd_np, 8, color='gray')
            
            cv2.imwrite("syn_single/output/td.png", td_vis)
            cv2.imwrite("syn_single/output/sdl.png", sdl_vis)
            cv2.imwrite("syn_single/output/sdr.png", sdr_vis)
            cv2.imwrite("syn_single/output/sd.png", sd_vis)
            cv2.waitKey(0)
        
        if saved:
            sd_vis = visualize_diff(sd_np, 8, color='gray')
            cv2.imwrite(f"sts/灰色楼宇背景/{img_file[:-4]}.jpg", sd_vis)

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

    # device = torch.device('cpu')
    # data_path = 'Video2imgs/灰色楼宇背景/' 
    # sensor_width = 2688
    # sensor_height = 1520
    # display = False
    # saved = True
    # start = 2087  # 开始帧数（索引从 0 开始，10 表示跳过前 10 帧，从第 11 帧开始）
    # length = 200  # 要处理的总帧数（None 表示处理所有剩余帧）
    # print(f"CUDA available: {torch.cuda.is_available()}")
    # print(f"Using device: {device}")
    # # print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    # run_sim(data_path, sensor_width, sensor_height, device, start=start, length=length, display=display, saved=saved)
    # print(f"threshold is {threshold}, and data path is {data_path}")
    # print(f"td_num: {td_num}, sdl_num: {sdl_num}, sdr_num: {sdr_num}")

    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 如果是GPU，设置一些优化选项
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True  # 启用cuDNN自动优化
        torch.backends.cuda.matmul.allow_tf32 = True  # 允许TF32计算
    
    data_path = 'Video2imgs/灰色楼宇背景/' 
    sensor_width = 2688
    sensor_height = 1520
    display = False
    saved = True
    start = 0       # 开始帧数（索引从 0 开始，10 表示跳过前 10 帧，从第 11 帧开始）
    length = None    # 要处理的总帧数（None 表示处理所有剩余帧）
    
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"Using device: {device}")
    if device.type == 'cuda':
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    # 使用优化后的函数
    optimized_run_sim(data_path, sensor_width, sensor_height, device, 
                     start=start, length=length, display=display, saved=saved, batch_size=4)
    
    # 将统计结果移回CPU显示
    print(f"threshold is {threshold}, and data path is {data_path}")
    print(f"td_num: {td_num.cpu().item()}, sdl_num: {sdl_num.cpu().item()}, sdr_num: {sdr_num.cpu().item()}")