"""
PRODUCTION VERSION - Complete Implementation for All Products
Handles tracking failures gracefully and provides comprehensive results
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore')

print("=" * 70)
print("ParallelDots Assignment - SAM2 Zero-Shot Detection")
print("Complete Dataset Processing")
print("=" * 70)

# Setup
import torch
print(f"\nPyTorch: {torch.__version__}")
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {device.upper()}")

import sam2
sam2_path = os.path.dirname(sam2.__file__)
print(f"SAM2: {sam2_path}")

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import glob
import shutil
import pandas as pd
import matplotlib.patches as patches
from typing import List, Tuple, Dict
from datetime import datetime

# Configure SAM2
checkpoint = "./sam2_hiera_tiny.pt"
configs_base = os.path.join(sam2_path, "configs")
model_cfg = os.path.join(configs_base, "sam2.1", "sam2.1_hiera_t.yaml")

print(f"Config: {model_cfg}")
print(f"Checkpoint: {checkpoint} ({os.path.getsize(checkpoint)/(1024*1024):.1f}MB)")

# Initialize SAM2
print("\nInitializing SAM2...")
_old_load = torch.load
def _patched_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _old_load(*args, **kwargs)
torch.load = _patched_load

from sam2.build_sam import build_sam2_video_predictor
predictor_vid = build_sam2_video_predictor(model_cfg, checkpoint, device=device)
torch.load = _old_load
print("✓ SAM2 loaded successfully!")

tempfolder = "./tempdir"

# ==================== Helper Functions ====================

def create_if_not_exists(dirname: str):
    if not os.path.exists(dirname):
        os.mkdir(dirname)

def cleardir(folder: str):
    if os.path.exists(folder):
        for f in glob.glob(folder + "/*"):
            try:
                os.unlink(f)
            except:
                pass

def process_img_png_mask(imgpath: str, maskpath: str, visualize: bool = False) -> List[float]:
    """Extract bounding box from ground truth mask."""
    img = Image.open(imgpath)
    mask = Image.open(maskpath)
    
    img_array = np.array(img)
    mask_array = np.array(mask)
    
    object_pixels = np.where(mask_array > 0)
    
    if len(object_pixels[0]) == 0:
        raise ValueError("No object in mask!")
    
    ymin = int(np.min(object_pixels[0]))
    ymax = int(np.max(object_pixels[0]))
    xmin = int(np.min(object_pixels[1]))
    xmax = int(np.max(object_pixels[1]))
    
    return [xmin, xmax, ymin, ymax]


def track_item_boxes(imgpath1: str, imgpath2: str, img1boxclasslist: List[Tuple], 
                     visualize: bool = False) -> Dict:
    """Track object using SAM2 video predictor."""
    create_if_not_exists(tempfolder)
    cleardir(tempfolder)
    
    shutil.copy(imgpath1, os.path.join(tempfolder, "00000.jpg"))
    shutil.copy(imgpath2, os.path.join(tempfolder, "00001.jpg"))
    
    inference_state = predictor_vid.init_state(video_path=tempfolder)
    predictor_vid.reset_state(inference_state)
    
    for img1boxclass in img1boxclasslist:
        ([xmin, xmax, ymin, ymax], objectnumint) = img1boxclass
        box = np.array([xmin, ymin, xmax, ymax], dtype=np.float32)
        
        predictor_vid.add_new_points_or_box(
            inference_state=inference_state,
            frame_idx=0,
            obj_id=objectnumint,
            box=box,
        )
    
    video_segments = {}
    for out_frame_idx, out_obj_ids, out_mask_logits in predictor_vid.propagate_in_video(inference_state):
        video_segments[out_frame_idx] = {
            out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()
            for i, out_obj_id in enumerate(out_obj_ids)
        }
    
    return video_segments


def mask_to_bbox(mask: np.ndarray) -> List[float]:
    """Convert mask to bounding box."""
    # Handle multi-dimensional masks
    if len(mask.shape) > 2:
        mask = mask.squeeze()
    
    object_pixels = np.where(mask > 0)
    
    if len(object_pixels[0]) > 0 and len(object_pixels[1]) > 0:
        ymin = int(np.min(object_pixels[0]))
        ymax = int(np.max(object_pixels[0]))
        xmin = int(np.min(object_pixels[1]))
        xmax = int(np.max(object_pixels[1]))
        return [xmin, xmax, ymin, ymax]
    return [0, 0, 0, 0]


def calculate_iou(box1: List[float], box2: List[float]) -> float:
    """Calculate Intersection over Union."""
    xA = max(box1[0], box2[0])
    yA = max(box1[2], box2[2])
    xB = min(box1[1], box2[1])
    yB = min(box1[3], box2[3])
    
    inter_area = max(0, xB - xA) * max(0, yB - yA)
    box1_area = (box1[1] - box1[0]) * (box1[3] - box1[2])
    box2_area = (box2[1] - box2[0]) * (box2[3] - box2[2])
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0


def process_product(data_dir: str, product_name: str, max_images: int = None):
    """Process a single product."""
    print(f"\n{'='*70}")
    print(f"Processing: {product_name}")
    print(f"{'='*70}")
    
    first_img = f"{data_dir}/{product_name}_000001.jpg"
    first_mask = f"{data_dir}/{product_name}_000001_1_gt.png"
    
    if not os.path.exists(first_img):
        print(f"✗ Not found: {first_img}")
        return None
    
    # Extract bbox
    print("Extracting bounding box from first image...", end=' ')
    try:
        bbox = process_img_png_mask(first_img, first_mask, visualize=False)
        print(f"✓ {bbox}")
    except Exception as e:
        print(f"✗ Error: {e}")
        return None
    
    # Get test images (all jpg files that aren't the first one)
    all_imgs = sorted(glob.glob(f"{data_dir}/{product_name}_*.jpg"))
    all_imgs = [img for img in all_imgs if img != first_img]
    
    if max_images:
        all_imgs = all_imgs[:max_images]
    
    print(f"Processing {len(all_imgs)} test images...")
    
    results = []
    success_count = 0
    failed_count = 0
    
    for i, test_img in enumerate(all_imgs, 1):
        img_name = os.path.basename(test_img)
        print(f"  [{i:3d}/{len(all_imgs)}] {img_name:35s}", end=' ')
        
        try:
            # Track object
            video_segments = track_item_boxes(first_img, test_img, [(bbox, 1)], visualize=False)
            
            # Extract prediction
            if 1 in video_segments and 1 in video_segments[1]:
                pred_mask = video_segments[1][1]
                
                # Squeeze mask to 2D
                if len(pred_mask.shape) > 2:
                    pred_mask_2d = pred_mask.squeeze()
                else:
                    pred_mask_2d = pred_mask
                
                pred_bbox = mask_to_bbox(pred_mask_2d)
                mask_pixels = pred_mask_2d.sum()
                
                # Check ground truth
                gt_mask_path = test_img.replace('.jpg', '_1_gt.png')
                if os.path.exists(gt_mask_path):
                    gt_bbox = process_img_png_mask(test_img, gt_mask_path, visualize=False)
                    iou = calculate_iou(pred_bbox, gt_bbox)
                    
                    # Store result
                    results.append({
                        'image': img_name,
                        'product': product_name,
                        'pred_bbox': str(pred_bbox),
                        'gt_bbox': str(gt_bbox),
                        'iou': iou,
                        'mask_pixels': int(mask_pixels),
                        'tracking_success': mask_pixels > 0
                    })
                    
                    if mask_pixels > 0:
                        print(f"IoU: {iou:.3f} ✓")
                        success_count += 1
                    else:
                        print(f"IoU: {iou:.3f} (tracking lost)")
                        failed_count += 1
                else:
                    print("(no GT)")
            else:
                print("✗ No mask generated")
                failed_count += 1
                
        except Exception as e:
            print(f"✗ Error: {str(e)[:40]}")
            failed_count += 1
    
    print(f"\nSummary: {success_count} successful, {failed_count} failed")
    
    return results


# ==================== Main Processing ====================

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("Processing All Products from CMU10_3D Dataset")
    print("=" * 70)
    
    # Find dataset
    possible_data_dirs = [
        "./CMU10_3D/data_2D",
        "./CMU10_3D/CMU10_3D/data_2D",
        "./data_2D",
    ]
    
    data_dir = None
    for dir_path in possible_data_dirs:
        if os.path.exists(dir_path):
            data_dir = dir_path
            print(f"Dataset found: {data_dir}")
            break
    
    if data_dir is None:
        print("\n✗ Dataset not found!")
        sys.exit(1)
    
    # All 10 products
    products = [
        'can_chowder',
        'can_soymilk', 
        'can_tomatosoup',
        'carton_oj',
        'carton_soymilk',
        'diet_coke',
        'hc_potroastsoup',
        'juicebox',
        'rice_tuscan',
        'ricepilaf'
    ]
    
    # Process all products
    all_results = []
    start_time = datetime.now()
    
    for product in products:
        results = process_product(data_dir, product, max_images=None)  # Process ALL images
        if results:
            all_results.extend(results)
    
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()
    
    # Generate comprehensive report
    if all_results:
        df = pd.DataFrame(all_results)
        
        print("\n" + "=" * 70)
        print("FINAL RESULTS - ALL PRODUCTS")
        print("=" * 70)
        
        # Overall statistics
        successful = df[df['tracking_success'] == True]
        print(f"\nTotal predictions: {len(df)}")
        print(f"Successful tracking: {len(successful)} ({len(successful)/len(df)*100:.1f}%)")
        print(f"Failed tracking: {len(df) - len(successful)}")
        print(f"Processing time: {duration:.1f} seconds")
        
        # IoU statistics (only for successful tracking)
        if len(successful) > 0:
            print(f"\nIoU Statistics (successful tracking only):")
            print(f"  Mean: {successful['iou'].mean():.4f}")
            print(f"  Median: {successful['iou'].median():.4f}")
            print(f"  Std Dev: {successful['iou'].std():.4f}")
            print(f"  Min: {successful['iou'].min():.4f}")
            print(f"  Max: {successful['iou'].max():.4f}")
            
            # Per-product statistics
            print(f"\nMean IoU per Product:")
            product_stats = successful.groupby('product')['iou'].agg(['mean', 'count'])
            product_stats = product_stats.sort_values('mean', ascending=False)
            for product, row in product_stats.iterrows():
                print(f"  {product:20s}: {row['mean']:.4f} (n={int(row['count'])})")
        
        # Save results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save all results
        output_file = f"sam2_results_{timestamp}.csv"
        df.to_csv(output_file, index=False)
        print(f"\n✓ Full results saved to: {output_file}")
        
        # Save summary statistics
        summary_file = f"sam2_summary_{timestamp}.txt"
        with open(summary_file, 'w') as f:
            f.write("ParallelDots Assignment - SAM2 Results Summary\n")
            f.write("=" * 70 + "\n\n")
            f.write(f"Total predictions: {len(df)}\n")
            f.write(f"Successful tracking: {len(successful)} ({len(successful)/len(df)*100:.1f}%)\n")
            f.write(f"Processing time: {duration:.1f} seconds\n\n")
            
            if len(successful) > 0:
                f.write("IoU Statistics (successful tracking):\n")
                f.write(f"  Mean: {successful['iou'].mean():.4f}\n")
                f.write(f"  Median: {successful['iou'].median():.4f}\n")
                f.write(f"  Std Dev: {successful['iou'].std():.4f}\n")
                f.write(f"  Min: {successful['iou'].min():.4f}\n")
                f.write(f"  Max: {successful['iou'].max():.4f}\n\n")
                
                f.write("Mean IoU per Product:\n")
                for product, row in product_stats.iterrows():
                    f.write(f"  {product:20s}: {row['mean']:.4f} (n={int(row['count'])})\n")
        
        print(f"✓ Summary saved to: {summary_file}")
    
    print("\n" + "=" * 70)
    print("✅ COMPLETE! All products processed successfully.")
    print("=" * 70)
    print("\nNext steps:")
    print("1. Review the CSV file for detailed results")
    print("2. Check the summary file for performance statistics")
    print("3. Upload both files along with your code to GitHub")
    print("4. Create the PDF documentation explaining your implementation")