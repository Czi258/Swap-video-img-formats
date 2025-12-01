import cv2
import os
import argparse
import numpy as np
from pathlib import Path

# -------------------------- 基础配置参数 --------------------------
# 图片路径（按用户提供的路径设置）
IMAGE_DIR = Path("sts/灰色楼宇背景3/")
# 输出视频路径及名称
OUTPUT_VIDEO = "Imgs2video/灰色楼宇背景3_proc.mp4"
# 视频帧率（每秒显示的图片数量，可调整）
FPS = 25
# 视频分辨率（宽x高，需与图片比例匹配，避免拉伸）
# 建议设置为图片的实际尺寸，这里默认1920x1080，可根据实际图片修改
VIDEO_WIDTH = 2688
VIDEO_HEIGHT = 1520
# 支持的图片格式（可添加更多格式）
SUPPORTED_FORMATS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# -------------------------- 核心功能函数 --------------------------
def get_sorted_images(image_dir):
    """读取图片目录下的所有支持格式图片，并按文件名排序"""
    # 检查图片目录是否存在
    if not image_dir.exists():
        raise FileNotFoundError(f"图片目录不存在：{image_dir}")
    
    # 遍历目录，收集所有支持的图片路径
    image_paths = []
    for file in image_dir.iterdir():
        if file.suffix.lower() in SUPPORTED_FORMATS:
            image_paths.append(str(file))
    
    # 按文件名排序（确保视频顺序正确，可根据需求修改排序规则）
    image_paths.sort()
    
    if not image_paths:
        raise ValueError(f"目录下未找到支持的图片文件：{image_dir}")
    
    print(f"成功读取 {len(image_paths)} 张图片")
    return image_paths

def crop_image(image, crop_region):
    """裁剪图片到指定区域"""
    if crop_region is None:
        return image
    
    x, y, w, h = crop_region
    h_img, w_img = image.shape[:2]
    
    # 验证并调整裁剪区域（避免超出图片范围）
    x = max(0, min(x, w_img - 1))
    y = max(0, min(y, h_img - 1))
    w = max(1, min(w, w_img - x))
    h = max(1, min(h, h_img - y))
    
    # 裁剪图片
    cropped_image = image[y:y+h, x:x+w]
    return cropped_image

def resize_image(image, target_width, target_height):
    """将图片调整为目标分辨率，保持比例并填充黑边（避免拉伸）"""
    h, w = image.shape[:2]
    # 计算缩放比例
    scale = min(target_width / w, target_height / h)
    # 缩放图片
    resized_w = int(w * scale)
    resized_h = int(h * scale)
    resized_image = cv2.resize(image, (resized_w, resized_h))
    # 创建目标尺寸的空白画布（黑色背景）
    canvas = np.zeros((target_height, target_width, 3), dtype=np.uint8)
    # 计算图片在画布中的居中位置
    x_offset = (target_width - resized_w) // 2
    y_offset = (target_height - resized_h) // 2
    # 将缩放后的图片放入画布
    canvas[y_offset:y_offset+resized_h, x_offset:x_offset+resized_w, :] = resized_image
    return canvas

def create_image_video(image_paths, output_video, fps, video_width, video_height, crop_region=None):
    # 定义视频编码器
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    # 创建VideoWriter对象
    video_writer = cv2.VideoWriter(
        output_video,
        fourcc,
        fps,
        (video_width, video_height)
    )
    
    if not video_writer.isOpened():
        raise RuntimeError(f"无法创建输出视频：{output_video}")
    
    # 遍历图片并写入视频
    for i, img_path in enumerate(image_paths, 1):
        image = cv2.imread(img_path)
        if image is None:
            print(f"警告：跳过无法读取的图片 {img_path}")
            continue
        
        # 先裁剪图片（如果指定了裁剪区域）
        cropped_image = crop_image(image, crop_region)
        # 再调整尺寸到视频分辨率
        processed_image = resize_image(cropped_image, video_width, video_height)
        
        # 写入视频帧
        video_writer.write(processed_image)
        
        if i % 5 == 0:
            print(f"进度：已处理 {i}/{len(image_paths)} 张图片")
    
    video_writer.release()
    print(f"视频生成完成！保存路径：{output_video}")

# -------------------------- 脚本执行入口 --------------------------
if __name__ == "__main__":
    # 设置命令行参数
    parser = argparse.ArgumentParser(description='将图片合成视频（支持裁剪）')
    parser.add_argument('--fps', type=int, default=FPS, help=f'视频帧率，默认{FPS}')
    parser.add_argument('--width', type=int, default=VIDEO_WIDTH, help=f'视频宽度，默认{VIDEO_WIDTH}')
    parser.add_argument('--height', type=int, default=VIDEO_HEIGHT, help=f'视频高度，默认{VIDEO_HEIGHT}')
    parser.add_argument('--crop-x', type=int, help='裁剪区域左上角x坐标（可选）')
    parser.add_argument('--crop-y', type=int, help='裁剪区域左上角y坐标（可选）')
    parser.add_argument('--crop-w', type=int, help='裁剪区域宽度（可选）')
    parser.add_argument('--crop-h', type=int, help='裁剪区域高度（可选）')
    args = parser.parse_args()
    
    # 处理裁剪参数
    crop_region = None
    if all([args.crop_x is not None, args.crop_y is not None, 
            args.crop_w is not None, args.crop_h is not None]):
        crop_region = (args.crop_x, args.crop_y, args.crop_w, args.crop_h)
        print(f"启用裁剪功能，裁剪区域：左上角({args.crop_x},{args.crop_y}) 宽{args.crop_w}x高{args.crop_h}")
    elif any([args.crop_x, args.crop_y, args.crop_w, args.crop_h]):
        print("警告：裁剪参数需同时指定 --crop-x、--crop-y、--crop-w、--crop-h，将不启用裁剪")
    
    # 创建输出目录（如果不存在）
    Path(OUTPUT_VIDEO).parent.mkdir(exist_ok=True)
    
    try:
        # 1. 读取并排序图片
        image_paths = get_sorted_images(IMAGE_DIR)
        # 2. 生成视频
        create_image_video(
            image_paths=image_paths,
            output_video=OUTPUT_VIDEO,
            fps=args.fps,
            video_width=args.width,
            video_height=args.height,
            crop_region=crop_region
        )
    except Exception as e:
        print(f"脚本执行失败：{str(e)}")
