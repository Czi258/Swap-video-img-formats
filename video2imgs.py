import cv2
import os
import argparse

def extract_frames(video_path, output_dir, fps=1, crop_region=None):
    """
    从视频中提取帧并保存为图片（支持裁剪指定区域）
    
    参数:
    video_path: 视频文件路径
    output_dir: 输出图片的目录
    fps: 每秒提取的帧数
    crop_region: 裁剪区域 (x, y, w, h)，None 表示不裁剪（x,y为左上角坐标，w,h为宽高）
    """
    # 创建输出目录（如果不存在）
    os.makedirs(output_dir, exist_ok=True)
    
    # 打开视频文件
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"无法打开视频文件: {video_path}")
        return
    
    # 获取视频的帧率
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps <= 0:
        video_fps = 30  # 默认假设30fps
    
    # 计算每隔多少帧提取一次（确保达到指定的fps）
    interval = max(1, int(video_fps / fps))
    
    # 获取视频文件名（不含扩展名）
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    
    # 获取视频帧的宽高（用于验证裁剪区域有效性）
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"视频原始尺寸: {frame_width}x{frame_height}")
    
    # 验证并处理裁剪区域
    if crop_region:
        x, y, w, h = crop_region
        # 检查坐标是否合法（非负）
        if x < 0 or y < 0:
            print("警告：裁剪区域x/y坐标不能为负数，将取消裁剪")
            crop_region = None
        # 检查宽高是否合法（非负）
        elif w <= 0 or h <= 0:
            print("警告：裁剪区域宽高必须大于0，将取消裁剪")
            crop_region = None
        # 检查裁剪区域是否超出视频范围（超出则自动调整到边界）
        else:
            # 计算裁剪区域的右下角坐标
            x_end = x + w
            y_end = y + h
            # 调整超出的边界
            if x_end > frame_width:
                x_end = frame_width
                w = x_end - x  # 修正宽
                print(f"警告：裁剪区域宽度超出视频范围，自动调整为 {w}")
            if y_end > frame_height:
                y_end = frame_height
                h = y_end - y  # 修正高
                print(f"警告：裁剪区域高度超出视频范围，自动调整为 {h}")
            # 更新裁剪区域（确保合法）
            crop_region = (x, y, w, h)
            print(f"裁剪区域（调整后）: 左上角({x},{y}) 宽{w}x高{h}")
    
    frame_count = 0
    extracted_count = 0
    
    while True:
        # 读取一帧
        ret, frame = cap.read()
        if not ret:
            break  # 视频结束
        
        # 按照间隔提取帧
        if frame_count % interval == 0:
            # 裁剪帧（如果指定了裁剪区域）
            if crop_region:
                x, y, w, h = crop_region
                frame = frame[y:y+h, x:x+w]  # OpenCV的裁剪格式：[y_start:y_end, x_start:x_end]
            
            # 构造输出文件名
            output_filename = f"{video_name}_frame_{extracted_count:06d}.jpg"
            output_path = os.path.join(output_dir, output_filename)
            
            # 保存帧为图片
            cv2.imwrite(output_path, frame)
            extracted_count += 1
        
        frame_count += 1
    
    # 释放资源
    cap.release()
    print(f"从 {video_name} 中提取了 {extracted_count} 帧图片（{'已裁剪' if crop_region else '未裁剪'}）")

def main():
    # 设置命令行参数
    parser = argparse.ArgumentParser(description='从视频文件中提取帧并保存为图片（支持裁剪）')
    parser.add_argument('--fps', type=int, default=5, help='每秒提取的帧数，默认1')
    parser.add_argument('--output', type=str, default='extracted_frames', help='输出目录，默认extracted_frames')
    # 新增裁剪参数（可选，需同时指定x、y、w、h）
    parser.add_argument('--crop-x', type=int, help='裁剪区域左上角x坐标（可选）')
    parser.add_argument('--crop-y', type=int, help='裁剪区域左上角y坐标（可选）')
    parser.add_argument('--crop-w', type=int, help='裁剪区域宽度（可选）')
    parser.add_argument('--crop-h', type=int, help='裁剪区域高度（可选）')
    args = parser.parse_args()
    
    # 视频文件列表（可修改为自己的视频路径）
    video_files = ['Videos/灰色楼宇背景.mp4']
    
    # 检查视频文件是否存在
    for video_file in video_files:
        if not os.path.exists(video_file):
            print(f"警告: 视频文件 {video_file} 不存在，将跳过")
    
    # 处理裁剪参数（如果用户指定了所有裁剪参数，则构造crop_region）
    crop_region = None
    if all([args.crop_x is not None, args.crop_y is not None, 
            args.crop_w is not None, args.crop_h is not None]):
        crop_region = (args.crop_x, args.crop_y, args.crop_w, args.crop_h)
    elif any([args.crop_x, args.crop_y, args.crop_w, args.crop_h]):
        # 只指定了部分裁剪参数，提示警告
        print("警告：裁剪参数需同时指定 --crop-x、--crop-y、--crop-w、--crop-h，将取消裁剪")
    
    # 对每个视频文件提取帧
    for video_file in video_files:
        if os.path.exists(video_file):
            extract_frames(video_file, args.output, args.fps, crop_region)
    
    print("所有视频处理完成")

if __name__ == "__main__":
    # 只需要修改输入路径的‘videos_files = ['xxxx.mp4']’
    # 输出路径默认为'extracted_frames'
    main()
