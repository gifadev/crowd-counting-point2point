import argparse
import datetime
import random
import time
from pathlib import Path
import torch
import torchvision.transforms as standard_transforms
import numpy as np
from PIL import Image
import cv2
from crowd_datasets import build_dataset
from engine import *
from models import build_model
import os
import warnings

warnings.filterwarnings('ignore')


def get_args_parser():
    parser = argparse.ArgumentParser('Set parameters for P2PNet evaluation', add_help=False)
    
    # * Backbone
    parser.add_argument('--backbone', default='vgg16_bn', type=str,
                        help="name of the convolutional backbone to use")

    parser.add_argument('--threshold', default=0.5,type=float)

    parser.add_argument('--row', default=2, type=int,
                        help="row number of anchor points")


    parser.add_argument('--line', default=2, type=int,
                        help="line number of anchor points")

    parser.add_argument('--output_dir', default='',
                        help='path where to save')

    parser.add_argument('--weight_path', default='',
                        help='path where the trained weights saved')

    parser.add_argument('--video_path', default='',
                        help='path where the images loaded')                   

    parser.add_argument('--gpu_id', default=0, type=int, help='the gpu used for evaluation')

    return parser


def main(args, debug=False):

    os.environ["CUDA_VISIBLE_DEVICES"] = '{}'.format(args.gpu_id)

    print(args)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # get the P2PNet
    model = build_model(args)
    # move to GPU
    model.to(device)
    # load trained model
    if args.weight_path is not None:
        checkpoint = torch.load(args.weight_path, map_location='cpu')
        model.load_state_dict(checkpoint['model'])
    # convert to eval mode
    model.eval()
    # create the pre-processing transform
    transform = standard_transforms.Compose([
        standard_transforms.ToTensor(), 
        standard_transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    video_path = args.video_path
    vidcap = cv2.VideoCapture(video_path)
    
    # Capture video properties
    total_frames = int(vidcap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = vidcap.get(cv2.CAP_PROP_FPS) or 20
    
    print(f"Start processing video: {video_path}")
    print(f"Total frames: {total_frames}, FPS: {fps}")

    c=1
    count = 0
    while True:
        hasFrames, image = vidcap.read()
        if not hasFrames:
            if 'out' in locals():
                out.release()
            cv2.destroyAllWindows()
            vidcap.release()
            print("\nVideo processing finished.")
            break
        
        count += 1
        if count % 10 == 0:
            print(f"Processing frame {count}/{total_frames}", end='\r')

        img_raw = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        width, height = img_raw.size
        if width>2000 or height>2000:
              r=width/height
              width=2000
              height=int(2000/r)
        new_width = width // 128 * 128
        new_height = height // 128 * 128
        
        img_raw = img_raw.resize((new_width, new_height), Image.Resampling.LANCZOS)
        
        if c==1:
              size=img_raw.size
              # Using MP4V or XVID for better compatibility locally
              fourcc = cv2.VideoWriter_fourcc(*'mp4v')
              out = cv2.VideoWriter(args.output_dir, fourcc, fps, size)
              c+=1
              
        # pre-proccessing
        img = transform(img_raw)
            

        samples = torch.Tensor(img).unsqueeze(0)
        samples = samples.to(device)
        # run inference
        outputs = model(samples)
        outputs_scores = torch.nn.functional.softmax(outputs['pred_logits'], -1)[:, :, 1][0]

        outputs_points = outputs['pred_points'][0]

        threshold = args.threshold
        # filter the predictions
        points = outputs_points[outputs_scores > threshold].detach().cpu().numpy().tolist()
        predict_cnt = int((outputs_scores > threshold).sum())

        img_to_draw = cv2.cvtColor(np.array(img_raw), cv2.COLOR_RGB2BGR)
        size = 2 if new_width < 1200 else 3
        
        for p in points:
            img_to_draw = cv2.circle(img_to_draw, (int(p[0]), int(p[1])), size, (0, 0, 255), -1)
            
        # Draw count on frame
        font = cv2.FONT_HERSHEY_SIMPLEX
        text = f'Count: {predict_cnt}'
        # Calculate text width to align to the right
        text_size = cv2.getTextSize(text, font, 1, 2)[0]
        text_width = text_size[0]
        # Position 50 pixels from the right edge
        text_x = new_width - text_width - 50
        cv2.putText(img_to_draw, text, (text_x, 50), font, 1, (0, 250, 255), 2, cv2.LINE_AA)
            
        out.write(img_to_draw)

if __name__ == '__main__':
    parser = argparse.ArgumentParser('P2PNet evaluation script', parents=[get_args_parser()])
    args = parser.parse_args()
    main(args)